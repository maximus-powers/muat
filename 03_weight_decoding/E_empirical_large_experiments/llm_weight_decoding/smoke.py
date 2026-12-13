"""Fast CPU smoke checks used by the preflight (synthetic tensors only)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from .baselines import regmean_linear, ties_merge
from .decoder import GramBank, anti_collapse_gate, fit_ridge_decoder
from .export import export_checkpoint, merge_fp32_to_bf16, reload_and_verify
from .operators import gram_block, protected_operator
from .probes import build_example, collate
from .stats import exact_paired_discordance_pvalue, group_permutation_test
from .tokens import normalize_token_ids


def synthetic_bank(
    n: int = 24, p: int = 6, n_tensors: int = 3, shape=(12, 8), *, signal: bool = True,
    seed: int = 0,
) -> tuple[GramBank, torch.Tensor, list[str]]:
    """Targets generated linearly from behavior (or from noise if no signal)."""
    g = torch.Generator().manual_seed(seed)
    b = torch.randn(n, p, generator=g, dtype=torch.float64)
    maps = [
        torch.randn(p, *shape, generator=g, dtype=torch.float64)
        for _ in range(n_tensors)
    ]
    src = b if signal else torch.randn(n, p, generator=g, dtype=torch.float64)
    targets = [
        [torch.einsum("p,pij->ij", src[i], m) for i in range(n)] for m in maps
    ]
    train = list(range(n // 2))
    sig = torch.eye(shape[1], dtype=torch.float64)
    bank = GramBank(
        names=[f"t{k}" for k in range(n_tensors)],
        G=torch.stack([gram_block([t[i] for i in train], [t[i] for i in train], sig)
                       for t in targets]),
        H=torch.stack([gram_block([t[i] for i in train], t, sig) for t in targets]),
        T=torch.stack([gram_block(t, t, sig) for t in targets]),
    )
    groups = [f"g{i}" for i in range(n)]
    return bank, b, groups


def gate_smoke() -> dict[str, bool]:
    out = {}
    for signal in (True, False):
        bank, b, groups = synthetic_bank(signal=signal)
        n = b.shape[0]
        train, held = list(range(n // 2)), list(range(n // 2, n))
        dec = fit_ridge_decoder(bank, b[train], train, lam=1e-3)
        rep = anti_collapse_gate(bank, dec, b, train_idx=train, heldout_idx=held,
                                 groups=groups)
        out["signal" if signal else "noise"] = bool(rep["passed"])
    return {
        "passes_with_signal": out["signal"],
        "fails_without_signal": not out["noise"],
    }


def protected_smoke() -> bool:
    g = torch.Generator().manual_seed(1)
    d = torch.randn(5, 7, generator=g, dtype=torch.float64)
    x1 = torch.randn(50, 7, generator=g, dtype=torch.float64)
    x2 = torch.randn(50, 7, generator=g, dtype=torch.float64)
    s1, s2 = x1.T @ x1 / 50, x2.T @ x2 / 50
    got = protected_operator(d, s1, s2, tau=0.7, lam_rel=1e-3)
    lam = 1e-3 * float(torch.trace(s1)) / 7
    eye = torch.eye(7, dtype=torch.float64)
    want = d @ s1 @ torch.linalg.inv(s1 + 0.7 * s2 + lam * eye)
    return bool(torch.allclose(got, want, atol=1e-10))


def regmean_smoke() -> bool:
    g = torch.Generator().manual_seed(2)
    ws = [torch.randn(4, 6, generator=g, dtype=torch.float64) for _ in range(3)]
    xs = [torch.randn(40, 6, generator=g, dtype=torch.float64) for _ in range(3)]
    grams = [x.T @ x for x in xs]
    got = regmean_linear(ws, grams, alpha=1.0, jitter_rel=0.0)
    # Closed form minimises sum_k ||X_k W^T - X_k W_k^T||^2.
    lhs = sum(grams)
    rhs = sum(w @ gm for w, gm in zip(ws, grams, strict=True))
    want = rhs @ torch.linalg.inv(lhs)
    return bool(torch.allclose(got, want, atol=1e-8))


def ties_smoke() -> bool:
    a = torch.tensor([1.0, -2.0, 0.1, 3.0])
    b = torch.tensor([1.0, 2.0, -0.1, -1.0])
    out = ties_merge([a, b], density=1.0, lam=1.0)
    return bool(torch.allclose(out, torch.tensor([1.0, 0.0, 0.0, 3.0])))


def export_smoke() -> bool:
    w0 = torch.randn(8, 4).to(torch.bfloat16)
    delta = torch.randn(8, 4) * 1e-3
    state = {"model.layers.0.mlp.up_proj.weight": merge_fp32_to_bf16(w0, delta)}
    with tempfile.TemporaryDirectory() as tmp:
        dig = export_checkpoint(state, Path(tmp))
        rep = reload_and_verify(Path(tmp), dig["state_sha256"])
    return rep["dtypes"] == ["torch.bfloat16"]


def token_ids_smoke() -> bool:
    """A `BatchEncoding`-style mapping is unwrapped before collation."""
    enc = {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1]}
    ex = build_example(enc, [7, 8], max_len=8)
    batch = collate([ex], pad_id=0)
    return normalize_token_ids([[4, 5]]) == [4, 5] and batch["input_ids"].tolist() == [
        [1, 2, 3, 7, 8]
    ]


def calibration_smoke() -> bool:
    """Exact witnesses: `p = 1/6` over `S_6` and `p = 1/32` for 5-0 discordance."""
    types = ["x"] + ["y"] * 5
    m = [[1.0 if a == b else 0.0 for b in types] for a in types]
    perm = group_permutation_test(m, [f"g{i}" for i in range(6)])
    sign = exact_paired_discordance_pvalue([1.0] * 5 + [0.0] * 635, [0.0] * 640)
    return abs(perm["p_value"] - 120 / 720) < 1e-12 and sign["p_one_sided"] == 0.03125


def run_all() -> dict[str, object]:
    gate = gate_smoke()
    res = {
        "gate": gate,
        "protected_operator_matches_inverse": protected_smoke(),
        "regmean_matches_closed_form": regmean_smoke(),
        "ties_sign_election": ties_smoke(),
        "export_reload_bit_exact": export_smoke(),
        "token_ids_normalized": token_ids_smoke(),
        "exact_null_calibration": calibration_smoke(),
    }
    res["all_ok"] = all(gate.values()) and all(
        v for k, v in res.items() if k != "gate" and isinstance(v, bool)
    )
    return res
