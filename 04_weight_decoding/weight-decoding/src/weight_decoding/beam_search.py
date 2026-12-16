"""Decode on probe boundaries and score frozen trajectories on separate data."""

from dataclasses import dataclass, replace
from time import perf_counter

import torch
from behavioral_algebra import DisjointSplitSpec, prefix_preservation_kl
from torch import Tensor

from .refiner import DualStateWeightRefiner
from .stability import soft_tikhonov_project_read_matrix
from .stream import (
    AnytimeResidualStream,
    _check_disjoint_inputs,
    normalize_stream_state,
)
from .types import BeamSearchConfig, RefinementBlock


@dataclass(frozen=True)
class SearchResult:
    blocks: tuple[RefinementBlock, ...]
    probe_losses: tuple[float, ...]
    objectives: tuple[float, ...]
    forward_blocks: int
    projection_flops: int
    seconds: float
    atom_updates: int


@dataclass(frozen=True)
class Evaluation:
    search: SearchResult
    heldout_losses: tuple[float, ...]
    generalization_gaps: tuple[float, ...]


@dataclass(frozen=True)
class BeamComparison:
    beam: Evaluation
    same_depth_greedy: Evaluation
    iso_flop_greedy: Evaluation

    @property
    def greedy(self) -> Evaluation:
        return self.iso_flop_greedy


@dataclass(frozen=True)
class _Path:
    weight_state: Tensor
    blocks: tuple[RefinementBlock, ...] = ()
    losses: tuple[float, ...] = ()
    objectives: tuple[float, ...] = ()


def _proposals(
    refiner: DualStateWeightRefiner,
    paths: list[_Path],
    target: Tensor,
    logits: Tensor,
    states: Tensor,
    config: BeamSearchConfig,
    generator: torch.Generator | None,
) -> RefinementBlock:
    anchors = normalize_stream_state(states)
    proposals = [
        refiner.propose_from_state(
            target,
            target - logits[i],
            p.weight_state,
            len(p.blocks),
            anchors[i],
            count=config.beam_width,
            generator=generator,
        )
        for i, p in enumerate(paths)
    ]
    reads = [
        soft_tikhonov_project_read_matrix(b.read, anchors[i], config.damping)
        if config.damping
        else b.read
        for i, b in enumerate(proposals)
    ]
    return RefinementBlock(
        torch.cat([b.write for b in proposals]),
        torch.cat(reads),
        torch.cat([b.alpha for b in proposals]),
    )


@torch.no_grad()
def candidate_block_beam_search(
    stream: AnytimeResidualStream,
    refiner: DualStateWeightRefiner,
    probes: Tensor,
    target: Tensor,
    config: BeamSearchConfig,
    *,
    generator: torch.Generator | None = None,
) -> SearchResult:
    """Rank candidates by current MSE plus weighted forward KL on the probe panel."""
    if probes.ndim != 2 or not len(probes):
        raise ValueError("Expected a nonempty probe matrix")
    if probes.is_cuda:
        torch.cuda.synchronize(probes.device)
    start = perf_counter()
    states = stream.initial_state(probes)[None]
    logits = stream.predict(states)
    if logits[0].shape != target.shape:
        raise ValueError("Expected a target matrix aligned to probe logits")
    paths = [_Path(refiner.initial_weight_state(target))]
    width = config.beam_width
    cost = 0
    atom_updates = 0
    for _ in range(config.depth):
        proposals = _proposals(
            refiner, paths, target, logits, states, config, generator
        )
        cost += len(paths) * width
        advanced = stream.forward_step_from_state(
            states.repeat_interleave(width, dim=0), proposals
        )
        predictions = stream.predict(advanced)
        losses = (predictions - target).square().mean((-2, -1))
        drift = prefix_preservation_kl(
            logits.repeat_interleave(width, dim=0), predictions
        ).mean(-1)
        objectives = losses + config.collateral_weight * drift
        if not objectives.isfinite().all():
            raise ValueError("Nonfinite candidate scores")
        best = objectives.argsort(stable=True)[: config.beam_keep]
        retained = []
        for index in best.tolist():
            parent = paths[index // width]
            block = proposals.select(index)
            atom_updates += 1
            retained.append(
                _Path(
                    refiner.advance_weight_state(parent.weight_state, block),
                    parent.blocks + (block,),
                    parent.losses + (float(losses[index]),),
                    parent.objectives + (float(objectives[index]),),
                )
            )
        paths = retained
        states, logits = advanced[best], predictions[best]
    if probes.is_cuda:
        torch.cuda.synchronize(probes.device)
    winner = paths[0]
    flops = 4 * len(probes) * refiner.config.stream_dim * refiner.config.rank * cost
    return SearchResult(
        winner.blocks,
        winner.losses,
        winner.objectives,
        cost,
        flops,
        perf_counter() - start,
        atom_updates,
    )


def _evaluate(
    stream: AnytimeResidualStream, result: SearchResult, test: Tensor, labels: Tensor
) -> Evaluation:
    predictions = stream.forward_prefixes(test, result.blocks)
    if predictions[1].shape != labels.shape or not labels.isfinite().all():
        raise ValueError("Invalid held-out target matrix")
    losses = tuple(
        float((value - labels).square().mean()) for value in predictions.values()
    )
    gaps = tuple(a - b for a, b in zip(losses, result.probe_losses, strict=True))
    return Evaluation(result, losses, gaps)


@torch.no_grad()
def compare_beam_vs_iso_flop_greedy(
    stream: AnytimeResidualStream,
    refiner: DualStateWeightRefiner,
    probes: Tensor,
    target: Tensor,
    test: Tensor,
    labels: Tensor,
    splits: DisjointSplitSpec,
    config: BeamSearchConfig,
    *,
    generator: torch.Generator | None = None,
) -> BeamComparison:
    """The B*K greedy comparator matches block FLOPs exactly when beam_keep is one."""
    if (
        len(splits.probe_ids) != len(probes)
        or len(splits.test_ids) != len(test)
        or test.ndim != 2
        or not len(test)
        or probes.ndim != 2
        or probes.size(1) != test.size(1)
    ):
        raise ValueError("Each probe and held-out row requires a distinct identity")
    _check_disjoint_inputs(probes, test)
    greedy_config = replace(config, beam_width=1, beam_keep=1)
    beam = candidate_block_beam_search(
        stream, refiner, probes, target, config, generator=generator
    )
    same_depth = candidate_block_beam_search(
        stream, refiner, probes, target, greedy_config
    )
    iso_flop = candidate_block_beam_search(
        stream,
        refiner,
        probes,
        target,
        replace(greedy_config, depth=config.depth * config.beam_width),
    )
    return BeamComparison(
        beam=_evaluate(stream, beam, test, labels),
        same_depth_greedy=_evaluate(stream, same_depth, test, labels),
        iso_flop_greedy=_evaluate(stream, iso_flop, test, labels),
    )
