"""Multi-domain generalist merging, BF16 materialization, and IUT statistics.

Enforces four core invariants for the adapted static generalist experiments:
1. Single-rounding weight materialization: `(w0.float() + delta.float()).bfloat16()`
   and grading on the reloaded standalone BF16 checkpoint.
2. Freeze ONE standalone candidate on `dev` before opening `test`, rejecting
   fold-prefixed item/cluster pseudo-replication.
3. Pillar-weight-stratified calibration prompt sampling for `Sigma_d`; the
   confirmatory IUT itself lives in `generalist_stats`.
4. Independent `MT-LoRA` supervised token/step parity check (`<= 2%`) against
   the specialist bank plus total-compute-matched `MT-LoRA` step calculation.
"""

from __future__ import annotations

import math
import random
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .data import PILLARS

FOLD_PREFIX_RE = re.compile(r"^(?:fold|f)_?\d+[:/_-]", re.IGNORECASE)


def _require_torch() -> Any:
    import torch

    return torch


def materialize_bf16_weights(base_weight: Any, delta: Any) -> Any:
    """Compute `(w0.to(float32) + delta.to(float32)).to(bfloat16)` in one cast."""
    torch = _require_torch()
    w0 = base_weight.detach().to(torch.float32)
    dw = delta.detach().to(device=w0.device, dtype=torch.float32)
    return (w0 + dw).to(torch.bfloat16)


def export_and_verify_reloaded_bf16_checkpoint(
    base_state_dict: Mapping[str, Any],
    deltas: Mapping[str, Any],
    out_path: Path,
) -> dict[str, Any]:
    """Materialize edited weights in FP32->BF16, save to disk, and reload."""
    torch = _require_torch()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged: dict[str, Any] = {}
    for key, tensor in base_state_dict.items():
        if key in deltas:
            merged[key] = materialize_bf16_weights(tensor, deltas[key]).cpu()
        else:
            merged[key] = tensor.detach().to(torch.bfloat16).cpu()
    torch.save(merged, out_path)
    reloaded = torch.load(out_path, map_location="cpu", weights_only=True)
    if set(reloaded.keys()) != set(merged.keys()):
        raise RuntimeError("Reloaded BF16 checkpoint key mismatch.")
    max_abs_diff = 0.0
    for key in merged:
        if reloaded[key].dtype != torch.bfloat16:
            raise RuntimeError(f"Reloaded tensor {key!r} is not bfloat16.")
        diff = float((reloaded[key].float() - merged[key].float()).abs().max().item())
        max_abs_diff = max(max_abs_diff, diff)
    if max_abs_diff != 0.0:
        raise RuntimeError(f"Reloaded BF16 checkpoint differs by {max_abs_diff}.")
    return {
        "checkpoint_path": str(out_path),
        "n_tensors": len(reloaded),
        "dtype": "bfloat16",
        "max_reload_diff": max_abs_diff,
        "state_dict": reloaded,
    }


def build_static_hull_sum_delta(
    specialist_deltas: Sequence[Mapping[str, Any]],
    hull_weights: Sequence[float],
) -> dict[str, Any]:
    """Build exact convex-hull weighted sum comparator (`static_hull_sum`)."""
    torch = _require_torch()
    if len(specialist_deltas) != len(hull_weights) or not specialist_deltas:
        raise ValueError(
            "specialist_deltas and hull_weights must match and be non-empty."
        )
    if any(w < -1e-9 for w in hull_weights):
        raise ValueError("hull_weights must be non-negative.")
    weight_sum = math.fsum(float(w) for w in hull_weights)
    if weight_sum > 1.0 + 1e-6:
        raise ValueError(f"hull_weights sum {weight_sum} exceeds 1.0.")

    keys = sorted(specialist_deltas[0].keys())
    combined: dict[str, Any] = {}
    for key in keys:
        acc = torch.zeros_like(specialist_deltas[0][key], dtype=torch.float32)
        for delta, w in zip(specialist_deltas, hull_weights, strict=True):
            acc = acc + float(w) * delta[key].detach().to(torch.float32)
        combined[key] = acc
    return combined


def sample_stratified_calibration_prompts(
    prompts_by_pillar: Mapping[str, Sequence[str]],
    pillar_weights: Sequence[float],
    *,
    total_prompts: int = 32,
    seed: int = 0,
) -> dict[str, Any]:
    """Sample `Sigma_d` calibration prompts proportionally across pillars.

    Never concatenates by pillar and takes a prefix slice; uses largest-remainder
    allocation proportional to `pillar_weights` so multi-pillar states always
    calibrate every active pillar.
    """
    if len(pillar_weights) != len(PILLARS):
        raise ValueError(f"Expected {len(PILLARS)} pillar weights.")
    if total_prompts <= 0:
        raise ValueError("total_prompts must be positive.")
    w_sum = math.fsum(float(w) for w in pillar_weights)
    if w_sum <= 0.0:
        raise ValueError("pillar_weights must have positive sum.")

    norm_w = [float(w) / w_sum for w in pillar_weights]
    raw_counts = [w * total_prompts for w in norm_w]
    counts = [int(math.floor(c)) for c in raw_counts]
    remainder = total_prompts - sum(counts)
    order = sorted(
        range(len(PILLARS)),
        key=lambda i: (raw_counts[i] - counts[i], norm_w[i], -i),
        reverse=True,
    )
    for idx in order[:remainder]:
        counts[idx] += 1

    # Keep >= 1 prompt per positive-weight pillar whenever total_prompts allows.
    active = [i for i, w in enumerate(norm_w) if w > 0.0]
    if total_prompts >= len(active):
        for i in active:
            if counts[i] == 0:
                donor = max(active, key=lambda j: counts[j])
                counts[donor] -= 1
                counts[i] += 1

    rng = random.Random(seed)
    selected: list[tuple[str, str]] = []
    actual_counts: dict[str, int] = {}
    for pillar, k in zip(PILLARS, counts, strict=True):
        pool = list(prompts_by_pillar.get(pillar, ()))
        if k > len(pool):
            raise ValueError(
                f"Pillar {pillar!r} has only {len(pool)} prompts, need {k}."
            )
        rng.shuffle(pool)
        actual_counts[pillar] = k
        selected.extend((pillar, p) for p in pool[:k])

    return {
        "prompts": [p for _, p in selected],
        "pillar_tags": [p for p, _ in selected],
        "counts_by_pillar": actual_counts,
        "total_prompts": len(selected),
    }


def assert_no_fold_prefixed_items(item_ids: Sequence[str]) -> None:
    """Reject fold-prefixed item/cluster IDs that pseudo-replicate test units."""
    bad = [iid for iid in item_ids if FOLD_PREFIX_RE.match(str(iid))]
    if bad:
        raise ValueError(
            f"Fold-prefixed pseudo-replicated IDs forbidden: {bad[:5]}"
        )
    if len(set(item_ids)) != len(item_ids):
        raise ValueError("Duplicate item IDs detected in evaluation panel.")


def select_single_candidate_on_dev(
    dev_scores_by_candidate: Mapping[str, Sequence[float]],
    *,
    test_opened: bool = False,
) -> dict[str, Any]:
    """Freeze ONE standalone candidate strictly on `dev` before opening `test`."""
    if test_opened:
        raise RuntimeError(
            "Candidate selection must complete on dev before test is opened."
        )
    if not dev_scores_by_candidate:
        raise ValueError("dev_scores_by_candidate must be non-empty.")
    summary = {
        name: math.fsum(float(x) for x in vals) / len(vals)
        for name, vals in sorted(dev_scores_by_candidate.items())
        if vals
    }
    if not summary:
        raise ValueError("No non-empty dev score lists supplied.")
    frozen_candidate = max(sorted(summary), key=lambda k: summary[k])
    return {
        "frozen_candidate": frozen_candidate,
        "dev_means": summary,
        "test_opened_during_selection": False,
    }


def verify_independent_mt_lora_exposure(
    mt_lora_ledger: Mapping[str, Any],
    specialist_bank_ledger: Mapping[str, Any],
    *,
    rel_tol: float = 0.02,
    extra_search_steps: int = 0,
) -> dict[str, Any]:
    """Compare independently metered MT-LoRA vs specialist-bank exposure.

    Rejects comparing a ledger against itself (identical object or run_id),
    enforces `<= rel_tol` (default 2%) supervised token & step parity, and
    returns the total-compute-matched MT-LoRA step count when extra search
    compute is present.
    """
    if mt_lora_ledger is specialist_bank_ledger:
        raise ValueError("Cannot compare MT-LoRA exposure ledger to itself.")
    mt_run = str(mt_lora_ledger.get("run_id") or "")
    bank_run = str(specialist_bank_ledger.get("run_id") or "")
    if not mt_run or not bank_run or mt_run == bank_run:
        raise ValueError(
            "MT-LoRA and specialist bank ledgers must carry distinct run_id values."
        )

    mt_tokens = int(mt_lora_ledger["supervised_tokens"])
    bank_tokens = int(specialist_bank_ledger["supervised_tokens"])
    mt_steps = int(mt_lora_ledger["optimizer_steps"])
    bank_steps = int(specialist_bank_ledger["optimizer_steps"])
    if mt_tokens <= 0 or bank_tokens <= 0 or mt_steps <= 0 or bank_steps <= 0:
        raise ValueError("Supervised tokens and optimizer steps must be positive.")

    token_rel_diff = abs(mt_tokens - bank_tokens) / float(bank_tokens)
    step_rel_diff = abs(mt_steps - bank_steps) / float(bank_steps)
    if token_rel_diff > rel_tol or step_rel_diff > rel_tol:
        raise ValueError(
            f"MT-LoRA exposure parity failed (tol={rel_tol:.2%}): "
            f"token_rel_diff={token_rel_diff:.4f}, step_rel_diff={step_rel_diff:.4f}"
        )

    compute_matched_steps = bank_steps + max(0, int(extra_search_steps))
    return {
        "mt_lora_run_id": mt_run,
        "specialist_bank_run_id": bank_run,
        "token_rel_diff": token_rel_diff,
        "step_rel_diff": step_rel_diff,
        "data_matched_parity": True,
        "compute_matched_mt_lora_steps": compute_matched_steps,
    }
