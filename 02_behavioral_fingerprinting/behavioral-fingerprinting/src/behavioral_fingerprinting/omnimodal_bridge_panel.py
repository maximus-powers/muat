"""Matched counterfactuals, response geometry and checkpoint ancestry."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from graphlib import TopologicalSorter
from hashlib import sha256
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .decontamination import OverlapReport, canary_gap, min_k_percent_prob

FAMILIES = (
    "causal_text_llm",
    "vision_language_vlm",
    "vision_encoder_diffusion",
    "audio_speech",
    "ssm_recurrent",
    "bidirectional_encoder",
)
SUITES = (
    "math_500",
    "aime_2024_2025",
    "minerva_math",
    "mmlu_pro",
    "ifeval",
    "leaderboard_bbh",
    "leaderboard_musr",
    "mbpp",
    "humaneval",
    "livecodebench",
    "bigcodebench",
    "mmmu",
    "mathvista",
    "chartqa",
    "docvqa",
)
Pair = tuple[str, str]
Matrix = NDArray[np.float64]


@dataclass(frozen=True)
class OmniModalProbeTuple:
    """The original and intervention have the same order in all four views."""

    rendered_image_or_chart: Pair
    ocr_latex_or_code_text: Pair
    spoken_audio: Pair
    deductive_reasoning_prompt: Pair

    def __post_init__(self) -> None:
        for pair in (
            self.rendered_image_or_chart,
            self.ocr_latex_or_code_text,
            self.spoken_audio,
            self.deductive_reasoning_prompt,
        ):
            if (
                not isinstance(pair, tuple)
                or len(pair) != 2
                or pair[0] == pair[1]
                or not all(isinstance(s, str) and s.strip() for s in pair)
            ):
                raise ValueError("Each view needs a distinct ordered pair")


def _matrix(data: ArrayLike) -> Matrix:
    x = np.asarray(data, dtype=np.float64)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty finite matrix")
    return x


class SuperpositionSpectrum(NamedTuple):
    singular_values: Matrix
    effective_rank: float
    load: float


@dataclass(frozen=True)
class OmniModalBridgePanel:
    family: str
    probes_per_chart: int = 256
    ridge: float = 1e-3

    def __post_init__(self) -> None:
        if (
            self.family not in FAMILIES
            or type(self.probes_per_chart) is not int
            or self.probes_per_chart < 1
            or not 0 < self.ridge < math.inf
        ):
            raise ValueError("Invalid chart, budget or regularization")

    def select_active_probes(
        self, probes: Sequence[OmniModalProbeTuple], fit_margins: ArrayLike
    ) -> tuple[OmniModalProbeTuple, ...]:
        """Greedy log determinant on probe-by-fit-checkpoint signed gaps.

        Center over checkpoints to isolate disagreement. Compute one column
        of the regularized Gram matrix per pivot. The auxiliary storage is
        probes times budget, independent of the number of checkpoints.
        """
        rows = _matrix(fit_margins)
        if (
            len(rows) != len(probes)
            or rows.shape[1] < 2
            or len(set(probes)) != len(probes)
        ):
            raise ValueError("Expected unique probes and at least two fit checkpoints")
        x = rows - rows.mean(axis=1, keepdims=True)
        budget = min(self.probes_per_chart, len(x))
        factors = np.empty((budget, len(x)))
        gain = np.einsum("ij,ij->i", x, x) / self.ridge
        selected = []
        for step in range(budget):
            idx = int(gain.argmax())
            selected.append(probes[idx])
            # The marginal log determinant is log(1 + conditional variance).
            column = (x @ x[idx]) / self.ridge
            column -= factors[:step].T @ factors[:step, idx]
            factors[step] = column / math.sqrt(1 + max(0.0, gain[idx]))
            gain -= factors[step] ** 2
            gain[idx] = -np.inf
        return tuple(selected)

    def extract_chart_coordinates(
        self, hidden: ArrayLike, log_likelihoods: ArrayLike
    ) -> Matrix:
        """Vectorize the centered cosine Gram and within-item likelihood contrasts.

        A common orthogonal transform preserves row norms and dot products.
        Score offsets cancel separately for each probe, even across different
        hidden widths. A zero row contributes zero cosine similarity.
        """
        x, scores = _matrix(hidden), _matrix(log_likelihoods)
        if len(x) != len(scores) or scores.shape[1] < 2 or len(x) < 2:
            raise ValueError("Require aligned probes with two or more alternatives")
        lengths = np.linalg.norm(x, axis=1, keepdims=True)
        unit = np.divide(x, lengths, out=np.zeros_like(x), where=lengths > 0)
        unit -= unit.mean(axis=0)
        gram = unit @ unit.T
        contrasts = scores - scores.mean(axis=1, keepdims=True)
        return np.concatenate((gram[np.triu_indices(len(x))], contrasts.ravel()))

    def compute_superposition_spectrum(
        self, jacobian: ArrayLike
    ) -> SuperpositionSpectrum:
        """Entropy rank of the singular spectrum and probe count per effective axis."""
        x = _matrix(jacobian)
        singular = np.linalg.svd(x, compute_uv=False)
        if not singular[0]:
            return SuperpositionSpectrum(singular, 0.0, 0.0)
        p = singular[singular > 0] / singular.sum()
        rank = math.exp(float(-p @ np.log(p)))
        return SuperpositionSpectrum(singular, rank, len(x) / rank)


@dataclass(frozen=True)
class CheckpointLineage:
    checkpoint: str
    family: str
    lfs_oid: str | None = None
    clone_alias_of: str | None = None
    base_model: str | None = None
    adapter_parents: tuple[str, ...] = ()
    merge_parents: tuple[str, ...] = ()

    @property
    def parents(self) -> tuple[str, ...]:
        return (
            (() if self.base_model is None else (self.base_model,))
            + self.adapter_parents
            + self.merge_parents
        )

    def __post_init__(self) -> None:
        if (
            self.family not in FAMILIES
            or not self.checkpoint.strip()
            or isinstance(self.adapter_parents, str)
            or isinstance(self.merge_parents, str)
            or any(
                s is not None and not s.strip()
                for s in (self.lfs_oid, self.clone_alias_of, *self.parents)
            )
        ):
            raise ValueError("Invalid checkpoint or lineage")


class _Components:
    def __init__(self, rows: Sequence[CheckpointLineage]) -> None:
        self.links: dict[str, str] = {}
        oids: dict[str, str] = {}
        if not rows or len({r.checkpoint for r in rows}) != len(rows):
            raise ValueError("Expected unique checkpoints")
        for row in rows:
            if row.lfs_oid:
                self.union(row.checkpoint, oids.setdefault(row.lfs_oid, row.checkpoint))
            if row.clone_alias_of:
                self.union(row.checkpoint, row.clone_alias_of)

    def find(self, key: str) -> str:
        self.links.setdefault(key, key)
        while self.links[key] != key:
            self.links[key] = self.links[self.links[key]]
            key = self.links[key]
        return key

    def union(self, a: str, b: str) -> None:
        left, right = sorted((self.find(a), self.find(b)))
        self.links[right] = left


@dataclass(frozen=True)
class LineageDisjointSplitBuilder:
    seed: int = 0
    fractions: tuple[float, float, float] = (0.7, 0.15, 0.15)

    def __post_init__(self) -> None:
        if (
            type(self.seed) is not int
            or len(self.fractions) != 3
            or any(not 0 < f < 1 for f in self.fractions)
            or not math.isclose(sum(self.fractions), 1)
        ):
            raise ValueError("Expected three positive split fractions summing to one")

    def build(self, rows: Sequence[CheckpointLineage]) -> dict[str, str]:
        """Balance family counts greedily, keeping entire components together.

        External parents still connect siblings. Exact proportions may be
        impossible when a single lineage dominates a family.
        """
        groups = _Components(rows)
        for row in rows:
            for parent in row.parents:
                groups.union(row.checkpoint, parent)
        blocks: dict[str, list[CheckpointLineage]] = defaultdict(list)
        for row in rows:
            blocks[groups.find(row.checkpoint)].append(row)
        totals = Counter(r.family for r in rows)
        used: list[Counter[str]] = [Counter() for _ in self.fractions]
        result = {}
        for key in sorted(
            blocks,
            key=lambda k: (
                -len(blocks[k]),
                sha256(f"{self.seed}/{k}".encode()).digest(),
            ),
        ):
            counts = Counter(r.family for r in blocks[key])

            def cost(i: int) -> float:
                # Change in squared error, normalized by the target count.
                return math.fsum(
                    n * (2 * used[i][f] + n) / (totals[f] * self.fractions[i])
                    for f, n in counts.items()
                )

            index = min(range(3), key=cost)
            used[index].update(counts)
            for row in blocks[key]:
                result[row.checkpoint] = ("fit", "val", "heldout")[index]
        return result


@dataclass(frozen=True)
class SuiteEvidence:
    mink_gap: float
    ast_clean: bool
    token_clean: bool
    provenance: str = "direct"

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.mink_gap)
            or type(self.ast_clean) is not bool
            or type(self.token_clean) is not bool
            or self.provenance not in ("direct", "nf4_parent_surrogate")
        ):
            raise ValueError("Invalid screening evidence")

    @classmethod
    def measure(
        cls,
        original: Sequence[float],
        twin: Sequence[float],
        overlap: OverlapReport,
        *,
        k: float = 20,
        provenance: str = "direct",
    ) -> SuiteEvidence:
        gap = canary_gap(min_k_percent_prob(original, k), min_k_percent_prob(twin, k))
        return cls(
            gap,
            overlap.ast_overlap_count == 0,
            overlap.exact_overlap_count
            == overlap.ngram_overlap_count
            == overlap.verbatim50_overlap_count
            == 0,
            provenance,
        )


class FifteenSuiteCleanEligibilityMatrix:
    """Propagate failure down the alias-quotiented DAG, never across siblings."""

    suites = SUITES

    def __init__(
        self,
        rows: Sequence[CheckpointLineage],
        evidence: Mapping[str, Mapping[str, SuiteEvidence]],
        *,
        threshold: float = 2.0,
    ):
        if (
            not 0 <= threshold < math.inf
            or set(evidence) - {r.checkpoint for r in rows}
            or any(set(v) - set(SUITES) for v in evidence.values())
        ):
            raise ValueError("Invalid cutoff, checkpoint or suite")
        aliases = _Components(rows)
        parents: dict[str, set[str]] = defaultdict(set)
        members: dict[str, list[str]] = defaultdict(list)
        for row in rows:
            key = aliases.find(row.checkpoint)
            members[key].append(row.checkpoint)
            parents[key].update(aliases.find(p) for p in row.parents)
            parents[key].discard(key)
        self.evidence = {name: dict(scores) for name, scores in evidence.items()}
        self.mask: dict[str, dict[str, bool]] = {}
        clean: dict[str, dict[str, bool]] = {}
        for key in TopologicalSorter(parents).static_order():
            passed = {}
            for suite in SUITES:
                reports = [
                    self.evidence.get(name, {}).get(suite) for name in members[key]
                ]
                passed[suite] = (
                    bool(reports)
                    and all(
                        e is not None
                        and e.ast_clean
                        and e.token_clean
                        and e.mink_gap <= threshold
                        for e in reports
                    )
                    and all(clean[parent][suite] for parent in parents[key])
                )
            clean[key] = passed
            for name in members[key]:
                self.mask[name] = passed.copy()
