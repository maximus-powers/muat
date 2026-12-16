"""Decode on probe boundaries and score frozen trajectories on separate data."""

from dataclasses import dataclass, replace
from time import perf_counter

import torch
from torch import Tensor

from .refiner import DualStateWeightRefiner
from .stability import prefix_preservation_kl, soft_tikhonov_project_read_matrix
from .stream import AnytimeResidualStream
from .types import BeamSearchConfig, DisjointSplitSpec, RefinementBlock


@dataclass(frozen=True)
class SearchResult:
    blocks: tuple[RefinementBlock, ...]
    probe_losses: tuple[float, ...]
    objectives: tuple[float, ...]
    forward_blocks: int
    projection_flops: int
    seconds: float


@dataclass(frozen=True)
class Evaluation:
    search: SearchResult
    heldout_losses: tuple[float, ...]
    generalization_gaps: tuple[float, ...]


@dataclass(frozen=True)
class BeamComparison:
    beam: Evaluation
    greedy: Evaluation


@dataclass(frozen=True)
class _Path:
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
    proposals = [
        refiner.propose(
            target,
            target - logits[i],
            p.blocks,
            states[i],
            count=config.beam_width,
            generator=generator,
        )
        for i, p in enumerate(paths)
    ]
    reads = [
        soft_tikhonov_project_read_matrix(b.read, states[i], config.damping)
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
    paths = [_Path()]
    width = config.beam_width
    cost = 0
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
            retained.append(
                _Path(
                    parent.blocks + (proposals.select(index),),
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
    _, rows = torch.unique(torch.cat((probes, test)), dim=0, return_inverse=True)
    if torch.isin(rows[len(probes) :], rows[: len(probes)]).any():
        raise ValueError("Held-out inputs overlap the probe panel")
    greedy_config = replace(
        config, depth=config.depth * config.beam_width, beam_width=1, beam_keep=1
    )
    beam = candidate_block_beam_search(
        stream, refiner, probes, target, config, generator=generator
    )
    greedy = candidate_block_beam_search(stream, refiner, probes, target, greedy_config)
    return BeamComparison(
        _evaluate(stream, beam, test, labels), _evaluate(stream, greedy, test, labels)
    )
