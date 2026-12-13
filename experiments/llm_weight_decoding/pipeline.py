"""Dev selection, single-candidate freeze and one-shot test evaluation.

Order enforced in code:

1. Every candidate arm is merged, exported to disk, reloaded bit-exactly and
   scored on `dev` from the reloaded file.
2. Exactly one candidate is chosen on `dev` and frozen (its state digest is
   recorded). All dev scores, including arms that lose or fail a gate, are
   kept in the report.
3. Only then does the test split open. The frozen file and every comparator
   are scored on `test` once each, and the exact discordance IUT (with
   cluster-bootstrap intervals) is run against every listed comparator.

If no candidate passed its pre-benchmark gate, nothing is frozen, the test
split is never opened and the result says so instead of raising.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from .export import export_checkpoint, reload_and_verify
from .eval_benchmarks import aggregate_scores
from .stats import paired_discordance_iut

_TLS = threading.local()

Scorer = Callable[[Path, str], Mapping[str, float]]
SKIPPED = "skipped_no_candidate_passed_val_gate"
STOPPED = "stopped_before_test"


class EvalSplitAccessGuard:
    """While active, any access to a forbidden split raises."""

    def __init__(self, forbidden: Sequence[str] = ("test",)) -> None:
        self.forbidden = frozenset(forbidden)
        self._prev: frozenset[str] = frozenset()

    def __enter__(self) -> EvalSplitAccessGuard:
        self._prev = getattr(_TLS, "forbidden", frozenset())
        _TLS.forbidden = self._prev | self.forbidden
        return self

    def __exit__(self, *exc: object) -> None:
        _TLS.forbidden = self._prev


def assert_split_allowed(split: str) -> None:
    if split in getattr(_TLS, "forbidden", frozenset()):
        raise PermissionError(f"access to split '{split}' is forbidden before freeze")


class FreezeRegistry:
    """Records dev scores, one freeze, then at most one test score per arm."""

    def __init__(self) -> None:
        self.dev: dict[str, float] = {}
        self.frozen: dict[str, str] | None = None
        self.test_scored: set[str] = set()

    def record_dev(self, arm: str, mean_score: float) -> None:
        if self.frozen is not None:
            raise RuntimeError("dev scoring after freeze is not allowed")
        self.dev[arm] = mean_score

    def freeze(self, arm: str, state_sha256: str, path: str) -> None:
        if self.frozen is not None:
            raise RuntimeError("a candidate is already frozen")
        if arm not in self.dev:
            raise RuntimeError(f"{arm} was never scored on dev")
        self.frozen = {"arm": arm, "state_sha256": state_sha256, "path": path}

    def claim_test(self, arm: str) -> None:
        if self.frozen is None:
            raise RuntimeError("test split opened before a candidate was frozen")
        if arm in self.test_scored:
            raise RuntimeError(f"{arm} already scored on test")
        self.test_scored.add(arm)


def _mean(scores: Mapping[str, float]) -> float:
    if not scores:
        raise ValueError("empty score map")
    return sum(scores.values()) / len(scores)


def run_frozen_evaluation(
    *,
    candidates: Mapping[str, Callable[[], dict[str, torch.Tensor]]],
    comparators: Mapping[str, Path],
    iut_against: Sequence[str],
    score: Scorer,
    clusters: Mapping[str, str],
    work_dir: Path,
    anchor_dir: Path | None = None,
    eligible: Callable[[str], bool] = lambda arm: True,
    n_boot: int = 10_000,
    alpha: float = 0.01,
    seed: int = 0,
) -> dict[str, Any]:
    """Run the full select -> export -> reload -> freeze -> test sequence.

    `candidates` build merged BF16 states lazily (one in memory at a time).
    `eligible(arm)` lets a pre-benchmark gate exclude arms from selection
    while keeping their dev scores in the report.
    """
    missing = [c for c in iut_against if c not in comparators]
    if missing:
        raise KeyError(f"IUT comparators without checkpoints: {missing}")
    reg = FreezeRegistry()
    exports: dict[str, dict[str, Any]] = {}
    with EvalSplitAccessGuard(("test",)):
        for arm, build in candidates.items():
            arm_dir = work_dir / "candidates" / arm
            digests = export_checkpoint(build(), arm_dir, anchor_dir=anchor_dir)
            reload = reload_and_verify(arm_dir, digests["state_sha256"])
            assert_split_allowed("dev")
            reg.record_dev(arm, _mean(score(arm_dir, "dev")))
            exports[arm] = {**digests, "reload": reload, "dir": str(arm_dir)}
        pool = [a for a in reg.dev if eligible(a)]
        if not pool:
            return {
                "status": SKIPPED,
                "dev_scores": dict(reg.dev),
                "gate_eligible": {a: False for a in reg.dev},
                "frozen": None,
                "exports": exports,
                "iut": None,
            }
        chosen = max(pool, key=lambda a: (reg.dev[a], a))
        reg.freeze(chosen, exports[chosen]["state_sha256"], exports[chosen]["dir"])

    assert_split_allowed("test")
    frozen_dir = Path(exports[chosen]["dir"])
    reload_and_verify(frozen_dir, exports[chosen]["state_sha256"])
    reg.claim_test(chosen)
    cand_test = dict(score(frozen_dir, "test"))
    comp_test: dict[str, dict[str, float]] = {}
    for name, path in comparators.items():
        reg.claim_test(name)
        comp_test[name] = dict(score(path, "test"))
    iut = paired_discordance_iut(
        cand_test,
        {c: comp_test[c] for c in iut_against},
        clusters,
        n_boot=n_boot,
        alpha=alpha,
        seed=seed,
    )
    return {
        "status": "evaluated",
        "dev_scores": dict(reg.dev),
        "dev_selection_statistic": "ten_benchmark_item_mean",
        "gate_eligible": {a: bool(eligible(a)) for a in reg.dev},
        "frozen": reg.frozen,
        "exports": exports,
        "test_means": {
            "candidate": _mean(cand_test),
            **{k: _mean(v) for k, v in comp_test.items()},
        },
        "test_aggregates": {
            "candidate": aggregate_scores(cand_test),
            **{k: aggregate_scores(v) for k, v in comp_test.items()},
        },
        "iut": iut,
    }
