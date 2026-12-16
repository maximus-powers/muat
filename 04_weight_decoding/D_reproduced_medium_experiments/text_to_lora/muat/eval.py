"""Evaluation helpers, answer-only masking, and the pre-benchmark dev gate."""

from __future__ import annotations

import math
import random
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

BENCHMARK_ORDER: tuple[str, ...] = (
    "arc_challenge",
    "arc_easy",
    "boolq",
    "gsm8k",
    "hellaswag",
    "openbookqa",
    "piqa",
    "winogrande",
    "humaneval",
    "mbpp",
)

BENCHMARK_LABELS: dict[str, str] = {
    "arc_challenge": "ArcC",
    "arc_easy": "ArcE",
    "boolq": "BoolQ",
    "gsm8k": "GSM8K",
    "hellaswag": "HS",
    "openbookqa": "OQA",
    "piqa": "PIQA",
    "winogrande": "WG",
    "humaneval": "HE",
    "mbpp": "MBPP",
}

_LORA_QKV_RE = re.compile(
    r"layers\.(\d+)\.self_attn\.([qkv])_proj\.lora_([AB])(?:\.[A-Za-z0-9_]+)?\.weight$"
)


def assert_full_eval_sealed(config: Mapping[str, Any]) -> None:
    """Reject training configs that enable downstream benchmark eval during training."""
    for flag in ("full_eval", "eval_on_benchmarks", "benchmark_eval_during_training"):
        if bool(config.get(flag, False)):
            raise ValueError(
                f"Downstream benchmark evaluation flag {flag!r} must stay sealed "
                "during training."
            )


def assert_qkv_modules_preserved(
    adapter_keys: Iterable[str],
    *,
    n_layers: int,
) -> dict[str, Any]:
    """Verify every layer carries `q_proj`, `k_proj`, and `v_proj` LoRA A/B weights."""
    seen: set[tuple[int, str, str]] = set()
    for key in adapter_keys:
        match = _LORA_QKV_RE.search(key)
        if match:
            seen.add((int(match.group(1)), match.group(2), match.group(3)))
    missing = [
        f"layer{layer}.{mod}_proj.lora_{fac}"
        for layer in range(n_layers)
        for mod in ("q", "k", "v")
        for fac in ("A", "B")
        if (layer, mod, fac) not in seen
    ]
    if missing:
        k_dropped = any(".k_proj." in item for item in missing)
        reason = "k_proj_dropped" if k_dropped else "missing_qkv_factor"
        raise ValueError(f"{reason}: {missing[:6]} (total_missing={len(missing)})")
    return {"n_layers": n_layers, "n_factors": len(seen), "modules": ["k", "q", "v"]}


def verify_trainable_param_parity(
    param_counts_by_medium: Mapping[str, int],
) -> dict[str, Any]:
    """Verify bit-identical trainable parameter counts across all trained media."""
    if not param_counts_by_medium:
        raise ValueError("param_counts_by_medium must be non-empty.")
    distinct = set(int(v) for v in param_counts_by_medium.values())
    if len(distinct) != 1:
        raise ValueError(
            f"Trainable parameter count mismatch across media: {param_counts_by_medium}"
        )
    return {
        "trainable_params": next(iter(distinct)),
        "media": sorted(param_counts_by_medium),
    }


def build_answer_only_example(
    prompt_ids: Sequence[int],
    response_ids: Sequence[int],
    *,
    max_seq_len: int = 512,
    min_response_tokens: int = 16,
    ignore_index: int = -100,
) -> dict[str, Any]:
    """Build `(input_ids, labels)` capping prompt BEFORE concat to keep answers.

    Caps `prompt_ids` to `max_seq_len - max(len(response_ids), min_response_tokens)`
    (left-truncating prompt context when needed) so response tokens are never
    erased on long prompts, and asserts `n_valid_response_tokens > 0`.
    """
    resp = list(response_ids)
    if not resp:
        raise ValueError("Response token sequence must be non-empty.")
    if max_seq_len < 2:
        raise ValueError("max_seq_len must be at least 2.")

    prompt = list(prompt_ids)
    reserve = max(len(resp), int(min_response_tokens))
    prompt_cap = max(0, int(max_seq_len) - reserve)
    if prompt and prompt_cap == 0 and len(resp) >= max_seq_len:
        resp = resp[: max_seq_len - 1]
        prompt_cap = 1
    if len(prompt) > prompt_cap:
        prompt = prompt[-prompt_cap:] if prompt_cap > 0 else []

    room_for_resp = max_seq_len - len(prompt)
    if len(resp) > room_for_resp:
        resp = resp[:room_for_resp]

    input_ids = prompt + resp
    labels = [ignore_index] * len(prompt) + resp
    n_valid = sum(1 for tok in labels if tok != ignore_index)
    if n_valid <= 0:
        raise ValueError("Empty supervised response mask after truncation.")
    return {
        "input_ids": input_ids,
        "labels": labels,
        "n_prompt_tokens": len(prompt),
        "n_valid_response_tokens": n_valid,
    }


def encode_pair_preserving_response(
    prompt: str,
    response: str,
    tokenizer: Any,
    *,
    max_seq_len: int = 384,
    min_response_tokens: int = 16,
    ignore_index: int = -100,
) -> dict[str, Any]:
    """Tokenize prompt and response separately so response labels never vanish."""
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
    response_ids = tokenizer.encode(response, add_special_tokens=False)
    eos = getattr(tokenizer, "eos_token_id", None)
    if eos is not None and (not response_ids or response_ids[-1] != eos):
        response_ids = [*response_ids, int(eos)]
    return build_answer_only_example(
        prompt_ids,
        response_ids,
        max_seq_len=max_seq_len,
        min_response_tokens=min_response_tokens,
        ignore_index=ignore_index,
    )


def compute_answer_only_kl_and_nll(
    student_logits: Any,
    teacher_logits: Any,
    labels: Any,
    *,
    ignore_index: int = -100,
) -> dict[str, Any]:
    """Compute teacher-student KL and NLL strictly on `labels != ignore_index`.

    Fails closed if any example in the batch has zero valid response tokens.
    """
    import torch.nn.functional as F

    # Standard causal LM shift: logits[..., :-1, :] predict labels[..., 1:].
    shift_student = student_logits[..., :-1, :].float()
    shift_teacher = teacher_logits[..., :-1, :].float()
    shift_labels = labels[..., 1:].long()

    valid_mask = shift_labels != ignore_index
    per_example_counts = valid_mask.sum(dim=-1)
    if bool((per_example_counts <= 0).any().item()):
        raise ValueError(
            "Batch contains an example with 0 valid supervised response tokens."
        )

    n_valid = int(valid_mask.sum().item())
    s_logp = F.log_softmax(shift_student, dim=-1)
    t_logp = F.log_softmax(shift_teacher, dim=-1)
    t_prob = t_logp.exp()

    token_kl = (t_prob * (t_logp - s_logp)).sum(dim=-1)
    kl_mean = float(token_kl[valid_mask].mean().item())

    safe_targets = shift_labels.clamp_min(0)
    token_nll = -s_logp.gather(dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1)
    nll_mean = float(token_nll[valid_mask].mean().item())
    return {
        "kl": kl_mean,
        "nll": nll_mean,
        "n_supervised_tokens": n_valid,
        "per_example_tokens": [int(x) for x in per_example_counts.tolist()],
    }


def assignment_permutation_pvalue(
    cross_cosine_matrix: Sequence[Sequence[float]],
    *,
    source_groups: Sequence[str] | None = None,
    n_permutations: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Whole-assignment / source-group permutation test on `mean_i M_{i, pi(i)}`.

    Permutes whole task assignments (or whole `source_group` blocks when
    `source_groups` is provided, keeping tasks within the same source group
    grouped together) rather than applying independent sign flips to cycle edges.
    Uses exact enumeration when the number of distinct groups is `<= 7`, and
    seeded Monte Carlo (`>= 2,000` draws) otherwise.
    """
    import itertools

    n = len(cross_cosine_matrix)
    if n < 2 or any(len(row) != n for row in cross_cosine_matrix):
        raise ValueError("cross_cosine_matrix must be square with size >= 2.")
    if source_groups is not None and len(source_groups) != n:
        raise ValueError("source_groups length must match cross_cosine_matrix size.")

    groups = (
        list(source_groups) if source_groups is not None else [str(i) for i in range(n)]
    )
    group_order: list[str] = []
    members_by_group: dict[str, list[int]] = {}
    for idx, grp in enumerate(groups):
        if grp not in members_by_group:
            group_order.append(grp)
            members_by_group[grp] = []
        members_by_group[grp].append(idx)

    n_groups = len(group_order)
    if n_groups < 2:
        raise ValueError("Need at least 2 distinct source groups for permutation test.")

    # Group-level score matrix G[a][b] = sum_{i in g_a} mean_{j in g_b} M[i][j].
    g_mat: list[list[float]] = []
    for ga in group_order:
        rows_a = members_by_group[ga]
        g_row: list[float] = []
        for gb in group_order:
            cols_b = members_by_group[gb]
            val = math.fsum(
                math.fsum(float(cross_cosine_matrix[i][j]) for j in cols_b)
                / float(len(cols_b))
                for i in rows_a
            )
            g_row.append(val)
        g_mat.append(g_row)

    observed = math.fsum(g_mat[a][a] for a in range(n_groups)) / float(n)
    tol = 1e-12 * max(1.0, abs(observed))

    if n_groups <= 7:
        hits = 0
        total = 0
        for perm in itertools.permutations(range(n_groups)):
            total += 1
            stat = math.fsum(g_mat[a][perm[a]] for a in range(n_groups)) / float(n)
            if stat >= observed - tol:
                hits += 1
        p_val = hits / float(total)
        method = "exact_group_assignment_permutation"
        n_perm_used = total
    else:
        if n_permutations < 2000:
            raise ValueError(
                "Monte Carlo assignment permutation requires >= 2000 draws."
            )
        rng = random.Random(seed)
        indices = list(range(n_groups))
        hits = 0
        for _ in range(n_permutations):
            perm = list(indices)
            rng.shuffle(perm)
            stat = math.fsum(g_mat[a][perm[a]] for a in range(n_groups)) / float(n)
            if stat >= observed - tol:
                hits += 1
        p_val = (1.0 + hits) / (1.0 + n_permutations)
        method = "monte_carlo_group_assignment_permutation"
        n_perm_used = n_permutations

    return {
        "observed_stat": observed,
        "method": method,
        "permutation_family": "full_group_bijections_S_G_with_fixed_points",
        "n_tasks": n,
        "n_groups": n_groups,
        "n_permutations": n_perm_used,
        "p_one_sided": p_val,
    }


def verify_complete_matched_roster(
    results_by_medium: Mapping[str, Any],
    *,
    required_media: Sequence[str] = ("gte", "passive_backbone", "muat_probes"),
) -> dict[str, Any]:
    """Ensure the complete matched conditioning roster is retained transparently."""
    missing = [m for m in required_media if m not in results_by_medium]
    if missing:
        raise ValueError(
            f"Incomplete matched roster (never drop a failing arm): missing {missing}"
        )
    return {"complete": True, "media": list(required_media)}


def _adapter_inner_product(
    left: Mapping[str, tuple[Any, Any, float]],
    right: Mapping[str, tuple[Any, Any, float]],
    sigmas: Mapping[str, Any] | None = None,
) -> float:
    """Compute `<dW_left, dW_right>_Sigma` across all LoRA modules."""
    import torch

    total = 0.0
    for mod in sorted(left):
        la, lb, lscale = left[mod]
        ra, rb, rscale = right[mod]
        la_f = la.detach().float()
        lb_f = lb.detach().float()
        ra_f = ra.detach().float()
        rb_f = rb.detach().float()
        gb = lb_f.T @ rb_f
        if sigmas is not None and mod in sigmas:
            sig = sigmas[mod].to(device=la_f.device, dtype=torch.float32)
            ga = la_f @ sig @ ra_f.T
        else:
            ga = la_f @ ra_f.T
        total += float(lscale) * float(rscale) * float((gb * ga).sum().item())
    return total


def compute_cross_cosine_matrix(
    pred_adapters: Sequence[Mapping[str, tuple[Any, Any, float]]],
    target_adapters: Sequence[Mapping[str, tuple[Any, Any, float]]],
    *,
    sigmas: Mapping[str, Any] | None = None,
    eps: float = 1e-12,
) -> list[list[float]]:
    """Compute `M_ij = cos_Sigma(dW_hat(c_i), dW_j)` across `N` tasks."""
    n = len(pred_adapters)
    if n != len(target_adapters) or n < 2:
        raise ValueError("pred_adapters and target_adapters must share length >= 2.")
    pred_norms = [
        math.sqrt(max(0.0, _adapter_inner_product(p, p, sigmas))) for p in pred_adapters
    ]
    tgt_norms = [
        math.sqrt(max(0.0, _adapter_inner_product(t, t, sigmas)))
        for t in target_adapters
    ]
    matrix: list[list[float]] = []
    for i in range(n):
        row: list[float] = []
        for j in range(n):
            denom = pred_norms[i] * tgt_norms[j]
            if denom <= eps:
                row.append(0.0)
            else:
                val = _adapter_inner_product(
                    pred_adapters[i], target_adapters[j], sigmas
                )
                row.append(max(-1.0, min(1.0, val / denom)))
        matrix.append(row)
    return matrix


def cosine_matrix_from_vectors(
    left: Sequence[Sequence[float]], right: Sequence[Sequence[float]]
) -> list[list[float]]:
    """Plain cosine matrix between two lists of flat vectors (stdlib)."""

    def _norm(v: Sequence[float]) -> float:
        return math.sqrt(math.fsum(float(x) * float(x) for x in v))

    out: list[list[float]] = []
    for u in left:
        nu = _norm(u)
        row = []
        for v in right:
            den = nu * _norm(v)
            dot = math.fsum(float(a) * float(b) for a, b in zip(u, v, strict=True))
            row.append(0.0 if den <= 0.0 else max(-1.0, min(1.0, dot / den)))
        out.append(row)
    return out


def _mean_offdiag(matrix: Sequence[Sequence[float]]) -> float:
    n = len(matrix)
    vals = [float(matrix[i][j]) for i in range(n) for j in range(n) if i != j]
    return math.fsum(vals) / len(vals)


def evaluate_anti_collapse_gate(
    cross_cosine_matrix: Sequence[Sequence[float]],
    *,
    output_cosine_matrix: Sequence[Sequence[float]] | None = None,
    action_error_mean: Mapping[str, float] | None = None,
    source_groups: Sequence[str] | None = None,
    alpha: float = 0.01,
    min_effect: float = 0.02,
    min_output_diversity: float = 0.02,
    collapse_offdiag_threshold: float = 0.95,
    min_diag_cosine: float = 0.05,
    n_permutations: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Pre-benchmark dev gate on `M_ij = cos(dW_hat(c_i), dW_j)`.

    Passes only when all of these hold (missing inputs fail closed):
    (a) full-bijection `S_G` group permutation `p_one_sided < alpha`,
    (b) matched-vs-swapped effect `mean_diag - mean_offdiag >= min_effect`,
    (c) decoded outputs are not collapsed:
        `1 - mean_offdiag(cos(dW_hat_i, dW_hat_j)) >= min_output_diversity`,
    (d) the prediction's mean normalized action error is strictly below both
        the no-op update (`origin`) and the train-mean update,
    plus the floor checks `mean_diag > min_diag_cosine` and
    `mean_offdiag < collapse_offdiag_threshold`.
    """
    n = len(cross_cosine_matrix)
    if n < 2 or any(len(row) != n for row in cross_cosine_matrix):
        raise ValueError("cross_cosine_matrix must be square with size >= 2.")

    diags: list[float] = []
    offdiag_means: list[float] = []
    all_offdiags: list[float] = []
    for i in range(n):
        diags.append(float(cross_cosine_matrix[i][i]))
        offs = [float(cross_cosine_matrix[i][j]) for j in range(n) if j != i]
        offdiag_means.append(math.fsum(offs) / len(offs))
        all_offdiags.extend(offs)

    margins = [d - o for d, o in zip(diags, offdiag_means, strict=True)]
    mean_margin = math.fsum(margins) / n
    perm = assignment_permutation_pvalue(
        cross_cosine_matrix,
        source_groups=source_groups,
        n_permutations=n_permutations,
        seed=seed,
    )
    mean_diag = math.fsum(diags) / n
    mean_offdiag = math.fsum(all_offdiags) / len(all_offdiags)
    max_offdiag = max(all_offdiags)
    effect = mean_diag - mean_offdiag

    diversity = None
    if output_cosine_matrix is not None:
        if len(output_cosine_matrix) != n:
            raise ValueError("output_cosine_matrix must match the task count.")
        diversity = 1.0 - _mean_offdiag(output_cosine_matrix)
    err = dict(action_error_mean or {})
    ratios: dict[str, float | None] = {}
    if {"pred", "origin", "train_mean"} <= set(err):
        ratios = {
            name: err["pred"] / err[ref] if err[ref] > 0 else None
            for name, ref in (("vs_origin", "origin"), ("vs_train_mean", "train_mean"))
        }

    def _below_one(key: str) -> bool:
        val = ratios.get(key)
        return val is not None and val < 1.0

    checks = {
        "diag_above_floor": mean_diag > min_diag_cosine,
        "offdiag_not_collapsed": mean_offdiag < collapse_offdiag_threshold,
        "margin_positive": mean_margin > 0.0,
        "significant_specificity": perm["p_one_sided"] < alpha,
        "matched_effect": effect >= min_effect,
        "output_diversity": diversity is not None and diversity >= min_output_diversity,
        "beats_origin_action": _below_one("vs_origin"),
        "beats_train_mean_action": _below_one("vs_train_mean"),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "n_tasks": n,
        "n_groups": perm["n_groups"],
        "mean_diag": mean_diag,
        "mean_offdiag": mean_offdiag,
        "max_offdiag": max_offdiag,
        "matched_effect": effect,
        "output_diversity": diversity,
        "normalized_action_error_ratios": ratios,
        "mean_specificity_margin": mean_margin,
        "p_one_sided": perm["p_one_sided"],
        "permutation_method": perm["method"],
        "permutation_family": perm["permutation_family"],
        "n_permutations": perm["n_permutations"],
    }
