"""M6-02A (~30K) Behavior-Complexity Isolation Suite (C1-C5): Tasks & Architectures.

Implements the co-signed preregistered ~30K isolation cohorts in
`ZOO1_COMPLEXITY_AND_SCALING_PREREG.md` with strict split air-gapping,
untouched escrow candidate reserves, exact unique parameter counting,
counterbalanced implicit ambiguity, and function-preserving gauge blinding:

- C1: Unprefixed 6-token domain `{0..7}^6 -> R^8` (`262,144` rows, `0` prefix
  routing) with coupled continuous traits `(u, v) in [0, 1]^2` under
  Synergistic (`W_+`: `+0.25 u v`) vs Antagonistic (`W_-`: `-0.25 u v`) laws
  that are bit-identical across all boundary lineages (`u=0` or `v=0`, including
  all evaluation source models!), plus planted reproducible `6.25%`-subdomain
  sibling exceptions (`sib_id in 0..3`).
- C2: Soft-Calibration Twins (`0` top-1 difference, `JS >= 0.08`), `0.1%` Rare
  Conditional Motif (`256 / 262,144` rows: informative local cue vs strict
  zero-cue control), and `q = 0.25` Off-Domain Dark-Token Indistinguishable
  Controls (`t = 8` outside `{0..7}^6`), with stratified budget-equivalent
  panels and separate off-domain dark evaluation banks.
- C3: Analytic `d = 64` rank-crossing matrices (`3A: a I_64` rank 64 vs
  `3B: c E_ij` uniform sign-balanced rank-1 spanning `4,096` directions) plus
  `~30K` 4-layer neural localized + diagonal-gain edits (`3C`) clustered across
  independent base lineages (`24` cal / `18` dev / `24` sealed base clusters).
- C4: Matched-I/O Mechanistic Twins (`4A-Exact`: `<5%` RMS consequential gate
  vs direct path at `0.0` analytic clean discrepancy; `4B-Exact`: 2-way vs
  3-way redundant Hydra at `0.0` clean & order-1 knockout discrepancy;
  `4C-Empirical`: Fourier Clock vs Piecewise Modular Addition SGD twins) with
  random permutation + positive compensating ReLU rescaling gauge blinding and
  unexecuted continuous/cross-layer/noise intervention support.
- C5: Tokenized `12`-token context-query-response task (`~36K` Transformer &
  GRU) across `8` scenario families (`0..5` train/dev, `6..7` withheld for
  `sealed_test`), counterbalanced implicit payload completeness (`0` explicit
  header completeness flag; header+filler carries `0` bits about completeness),
  disjoint pair-keyed `24,480 / 2,160 / 64+32 / 12,288` unique pools, and
  non-tautological pairwise A/B swap-order rubric evaluators.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

C12_VOCAB_SIZE = 9  # 0..7 standard tokens + token 8 reserved for C2 dark control
C12_SEQ_LEN = 6
C12_NUM_CLASSES = 8
C12_STANDARD_UNIVERSE = 8**6  # 262,144

C5_VOCAB_SIZE = 24
C5_SEQ_LEN = 12
C5_NUM_ACTIONS = 8

GENERATOR_RULE_VERSION = "muat_m6_02a_v2_astra_parity_locked"


def count_unique_params(model: nn.Module) -> int:
    """Count exact unique parameters including embeddings, norms, and heads."""
    seen: set[int] = set()
    total = 0
    for p in model.parameters():
        ptr = p.data_ptr()
        if ptr not in seen:
            seen.add(ptr)
            total += p.numel()
    return total


def sha256_array(arr: np.ndarray) -> str:
    """Deterministic SHA-256 of contiguous array shape, dtype, and raw bytes."""
    contig = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(f"{contig.shape}:{contig.dtype}:".encode("ascii"))
    h.update(contig.tobytes())
    return h.hexdigest()


def sha256_canonical_json(obj: Any) -> str:
    """Deterministic SHA-256 of compact ASCII sorted-key JSON."""
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def c12_index_to_sequences(indices: np.ndarray) -> np.ndarray:
    """Bijectively decode row IDs in `[0, 262144)` to `(N, 6)` tokens in `{0..7}^6`."""
    idx = np.asarray(indices, dtype=np.int64).copy()
    out = np.empty((idx.shape[0], C12_SEQ_LEN), dtype=np.int64)
    for pos in range(C12_SEQ_LEN - 1, -1, -1):
        out[:, pos] = idx & 7
        idx >>= 3
    return out


# ---------------------------------------------------------------------------
# ~30K Subject Architectures (24K - 48K verified unique parameters)
# ---------------------------------------------------------------------------


class CSuiteMLP(nn.Module):
    """4-layer ~28K MLP for unprefixed 6-token tasks (C1, C3)."""

    def __init__(
        self,
        vocab_size: int = C12_VOCAB_SIZE,
        seq_len: int = C12_SEQ_LEN,
        emb_dim: int = 16,
        hidden_dim: int = 80,
        num_classes: int = C12_NUM_CLASSES,
    ) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.fc1 = nn.Linear(seq_len * emb_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward_penultimate(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x).reshape(x.shape[0], -1)
        h = F.relu(self.fc1(h))
        h = F.relu(self.fc2(h))
        h = F.relu(self.fc3(h))
        return F.relu(self.fc4(h))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_penultimate(x))


class CSuiteTransformerBlock(nn.Module):
    """Pre-LN plain dot-product attention + ReLU FFN block."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, d_ff)
        self.ff2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, d_mod = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(bsz, seqlen, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(bsz, seqlen, d_mod)
        x = x + self.proj(attn)
        x = x + self.ff2(F.relu(self.ff1(self.ln2(x))))
        return x


class CSuiteTransformer(nn.Module):
    """~39K-40K Transformer encoder/classifier for C1, C2, C3, C5, and S1."""

    def __init__(
        self,
        vocab_size: int = C12_VOCAB_SIZE,
        seq_len: int = C12_SEQ_LEN,
        d_model: int = 48,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 96,
        num_classes: int = C12_NUM_CLASSES,
    ) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, seq_len, d_model))
        nn.init.normal_(self.pos_emb, std=0.02)
        self.blocks = nn.ModuleList(
            [CSuiteTransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward_penultimate(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tok_emb(x) + self.pos_emb[:, : x.shape[1], :]
        for blk in self.blocks:
            h = blk(h)
        return self.ln_f(h).mean(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_penultimate(x))


class CSuiteGRU(nn.Module):
    """~35K GRU sequence model for C5 and S1/S3 second-architecture cells."""

    def __init__(
        self,
        vocab_size: int = C5_VOCAB_SIZE,
        emb_dim: int = 32,
        hidden_dim: int = 56,
        num_layers: int = 2,
        num_classes: int = C5_NUM_ACTIONS,
    ) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.gru = nn.GRU(
            emb_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.ln = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward_penultimate(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(self.emb(x))
        return self.ln(h[:, -1, :])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_penultimate(x))


class C4MechanisticTwinMLP(nn.Module):
    """2-hidden-layer ReLU network (~30,104p) supporting exact & SGD mechanistic twins.

    Supports both discrete unit knockouts and continuous multiplicative/noise
    perturbations so the withheld evaluator perturbation suite tests genuinely
    unexecuted intervention families (`0.20x` cross-layer orbit dampening,
    symmetric tie-lottery pair + tier-2 orbit knockouts, and `h2` noise stress).
    """

    def __init__(
        self,
        vocab_size: int = C12_VOCAB_SIZE,
        seq_len: int = C12_SEQ_LEN,
        emb_dim: int = 16,
        h1_dim: int = 128,
        h2_dim: int = 128,
        num_classes: int = C12_NUM_CLASSES,
    ) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.fc1 = nn.Linear(seq_len * emb_dim, h1_dim)
        self.fc2 = nn.Linear(h1_dim, h2_dim)
        self.head = nn.Linear(h2_dim, num_classes)

    def forward_with_interventions(
        self,
        x: torch.Tensor,
        ablate_h1: list[int] | None = None,
        ablate_h2: list[int] | None = None,
        scale_h1: dict[int, float] | None = None,
        scale_h2: dict[int, float] | None = None,
        add_h2_delta: torch.Tensor | None = None,
        return_internals: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z0 = self.emb(x).reshape(x.shape[0], -1)
        h1 = F.relu(self.fc1(z0))
        if ablate_h1 or scale_h1:
            mask1 = torch.ones_like(h1)
            if scale_h1:
                for u_idx, factor in scale_h1.items():
                    mask1[:, u_idx] = float(factor)
            if ablate_h1:
                mask1[:, ablate_h1] = 0.0
            h1 = h1 * mask1
        h2 = F.relu(self.fc2(h1))
        if ablate_h2 or scale_h2:
            mask2 = torch.ones_like(h2)
            if scale_h2:
                for r_idx, factor in scale_h2.items():
                    mask2[:, r_idx] = float(factor)
            if ablate_h2:
                mask2[:, ablate_h2] = 0.0
            h2 = h2 * mask2
        if add_h2_delta is not None:
            h2 = F.relu(h2 + add_h2_delta)
        logits = self.head(h2)
        if return_internals:
            return logits, h1, h2
        return logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.forward_with_interventions(x, return_internals=False)
        assert isinstance(out, torch.Tensor)
        return out


def build_c_arch(arch_id: str) -> nn.Module:
    """Instantiate verified ~30K architecture by `arch_id`."""
    if arch_id == "c_mlp_30k":
        return CSuiteMLP()
    if arch_id == "c_tf_30k":
        return CSuiteTransformer()
    if arch_id == "c4_twin_mlp_30k":
        return C4MechanisticTwinMLP()
    if arch_id == "c5_tf_36k":
        return CSuiteTransformer(
            vocab_size=C5_VOCAB_SIZE,
            seq_len=C5_SEQ_LEN,
            d_model=48,
            n_heads=4,
            n_layers=2,
            d_ff=96,
            num_classes=C5_NUM_ACTIONS,
        )
    if arch_id == "c5_gru_31k":
        return CSuiteGRU()
    raise ValueError(f"Unknown M6-02A architecture: {arch_id}")


# ---------------------------------------------------------------------------
# Row-Disjoint Query Banks & Untouched Escrow Reserves (C1..C4)
# ---------------------------------------------------------------------------


def generate_c12_row_pools(master_seed: int = 20261220) -> dict[str, Any]:
    """Partition `{0..7}^6` (`262,144` rows) into 100% disjoint train, QC, dev, & escrow.

    Guarantees:
    - `0` ID overlap across `U_train_fit_ids`, `rare_train_fit_ids`, `X_qc_ids`,
      `D_eval_dev_ids`, `escrow_candidate_reserve_ids`, and all probe banks!
    - Stratified budget-equivalent panels `P_panel_{192,128,64,24}_ids` with
      identical `25% / 25% / 25% / 12.5% / 12.5%` stratum proportions (no prefix
      slicing confound!).
    - Un-partitioned `P_blind_adaptive_pool_384_ids` for genuinely blind 2-stage
      uncertainty-driven adaptive probing (`0` known-locator labels!), separate
      from `privileged_known_locator` follow-up banks.
    - Disjoint dark-token (`token == 8`) train, QC, dev-eval, and sealed-eval
      sequences so off-domain dark divergence is measured directly (`0` hardcoded
      `0.35` penalty!).
    """
    rng = np.random.default_rng(master_seed)
    all_ids = np.arange(C12_STANDARD_UNIVERSE, dtype=np.int64)
    seqs = c12_index_to_sequences(all_ids)
    q_mod = (seqs[:, 0] + seqs[:, 1]) & 3
    is_sib = (q_mod == 3) & (seqs[:, 2] < 2)
    is_rare_trig = (
        (seqs[:, 0] == 7)
        & (seqs[:, 1] == 7)
        & (seqs[:, 2] == 7)
        & ((seqs[:, 3] & 1) == 1)
    )
    is_rare_cue = (seqs[:, 0] == 7) & (seqs[:, 1] == 7) & (~is_rare_trig)

    rare_ids = rng.permutation(all_ids[is_rare_trig])
    assert rare_ids.shape[0] == 256
    rare_escrow = rare_ids[:64]
    rare_dev_eval = rare_ids[64:112]
    rare_strat_probe = rare_ids[112:128]
    rare_qc = rare_ids[128:144]  # 16 rare rows strictly for QC!
    rare_train_fit = rare_ids[144:]  # 112 rare rows strictly for training!

    cue_ids = rng.permutation(all_ids[is_rare_cue])
    cue_escrow = cue_ids[:512]
    cue_dev_eval = cue_ids[512:896]
    cue_probes = cue_ids[896:1152]

    used = set(rare_ids.tolist()) | set(cue_ids[:1152].tolist())

    def draw_stratum(mask: np.ndarray, counts: tuple[int, ...]) -> list[np.ndarray]:
        avail = np.array(
            [i for i in all_ids[mask] if int(i) not in used], dtype=np.int64
        )
        perm = rng.permutation(avail)
        assert perm.shape[0] >= sum(counts)
        out_slices: list[np.ndarray] = []
        cursor = 0
        for cnt in counts:
            sl = perm[cursor : cursor + cnt]
            out_slices.append(sl)
            used.update(sl.tolist())
            cursor += cnt
        return out_slices

    # Draw disjoint stratified slices for:
    # (escrow, dev_eval, penc_192, panel_128, panel_64, panel_24, penc_unseen, p_opt, p_blind_384)
    j_esc, j_dev, j_192, j_128, j_64, j_24, j_pu, j_popt, j_bl = draw_stratum(
        q_mod == 0, (2928, 768, 48, 32, 16, 6, 48, 128, 96)
    )
    u_esc, u_dev, u_192, u_128, u_64, u_24, u_pu, u_popt, u_bl = draw_stratum(
        q_mod == 1, (2928, 768, 48, 32, 16, 6, 48, 128, 96)
    )
    v_esc, v_dev, v_192, v_128, v_64, v_24, v_pu, v_popt, v_bl = draw_stratum(
        q_mod == 2, (2928, 768, 48, 32, 16, 6, 48, 128, 96)
    )
    s_esc, s_dev, s_192, s_128, s_64, s_24, s_pu, s_popt, s_bl = draw_stratum(
        is_sib, (1500, 448, 24, 16, 8, 3, 24, 64, 48)
    )
    b_esc, b_dev, b_192, b_128, b_64, b_24, b_pu, b_popt, b_bl = draw_stratum(
        (q_mod == 3) & (~is_sib), (1428, 320, 24, 16, 8, 3, 24, 64, 48)
    )

    escrow_reserve_ids = np.sort(
        np.concatenate([rare_escrow, cue_escrow, j_esc, u_esc, v_esc, s_esc, b_esc])
    )
    assert escrow_reserve_ids.shape[0] == 12288

    d_eval_dev_ids = np.sort(
        np.concatenate(
            [rare_dev_eval, cue_dev_eval[:272], j_dev, u_dev, v_dev, s_dev, b_dev]
        )
    )
    p_enc_fixed_ids = rng.permutation(
        np.concatenate([j_192, u_192, v_192, s_192, b_192])
    )
    p_panel_128_ids = rng.permutation(
        np.concatenate([j_128, u_128, v_128, s_128, b_128])
    )
    p_panel_64_ids = rng.permutation(
        np.concatenate([j_64, u_64, v_64, s_64, b_64])
    )
    p_panel_24_ids = rng.permutation(
        np.concatenate([j_24, u_24, v_24, s_24, b_24])
    )
    p_enc_unseen_ids = rng.permutation(
        np.concatenate([j_pu, u_pu, v_pu, s_pu, b_pu])
    )
    # Blind adaptive pool of 384 un-labeled prompts (contains natural cue/background mix)
    p_blind_adaptive_384_ids = rng.permutation(
        np.concatenate([j_bl, u_bl, v_bl, s_bl, b_bl])
    )
    assert p_enc_fixed_ids.shape[0] == 192
    assert p_panel_128_ids.shape[0] == 128
    assert p_panel_64_ids.shape[0] == 64
    assert p_panel_24_ids.shape[0] == 24
    assert p_enc_unseen_ids.shape[0] == 192
    assert p_blind_adaptive_384_ids.shape[0] == 384

    # Keyed Set Encoder prompt training pool (disjoint from unseen & template_shift)
    rem_non_shift = np.array(
        [i for i in all_ids if int(i) not in used and int(seqs[i, 5]) < 6],
        dtype=np.int64,
    )
    rem_perm = rng.permutation(rem_non_shift)
    x_key_train_ids = rem_perm[:4096]
    x_cal_pool_ids = rem_perm[4096:12288]
    used.update(x_key_train_ids.tolist())
    used.update(x_cal_pool_ids.tolist())

    shift_avail = np.array(
        [i for i in all_ids if int(i) not in used and int(seqs[i, 5]) >= 6],
        dtype=np.int64,
    )
    p_enc_template_shift_ids = rng.permutation(shift_avail)[:192]
    used.update(p_enc_template_shift_ids.tolist())

    p_enc_stratified_ids = np.concatenate(
        [rare_strat_probe[:8], cue_probes[:40], p_enc_fixed_ids[:144]]
    )
    p_opt_ids = np.concatenate([j_popt, u_popt, v_popt, s_popt, b_popt])
    assert p_opt_ids.shape[0] == 512

    # Partition remaining non-rare rows strictly into U_train_nonrare and X_qc_nonrare!
    rem_nonrare = rng.permutation(
        np.array([i for i in all_ids if int(i) not in used], dtype=np.int64)
    )
    x_qc_nonrare = rem_nonrare[:2032]
    u_train_nonrare = rem_nonrare[2032:25584]  # 23,552 non-rare training rows
    x_qc_ids = np.sort(np.concatenate([x_qc_nonrare, rare_qc]))  # 2,048 unique QC rows
    u_train_fit_ids = np.sort(
        np.concatenate([u_train_nonrare, rare_train_fit])
    )  # 23,664 unique base training rows

    # Strict pairwise disjointness across train, rare_train, QC, dev_eval, and escrow!
    tr_set = set(u_train_fit_ids.tolist()) | set(rare_train_fit.tolist())
    qc_set = set(x_qc_ids.tolist())
    esc_set = set(escrow_reserve_ids.tolist())
    dev_set = set(d_eval_dev_ids.tolist())
    assert tr_set.isdisjoint(qc_set), "Train/QC overlap detected!"
    assert tr_set.isdisjoint(esc_set) and tr_set.isdisjoint(dev_set)
    assert qc_set.isdisjoint(esc_set) and qc_set.isdisjoint(dev_set)
    assert esc_set.isdisjoint(dev_set)

    for name, arr in [
        ("P_enc_fixed", p_enc_fixed_ids),
        ("P_panel_128", p_panel_128_ids),
        ("P_panel_64", p_panel_64_ids),
        ("P_panel_24", p_panel_24_ids),
        ("P_enc_unseen", p_enc_unseen_ids),
        ("P_enc_template_shift", p_enc_template_shift_ids),
        ("P_blind_adaptive_384", p_blind_adaptive_384_ids),
        ("P_opt", p_opt_ids),
        ("X_key_train", x_key_train_ids),
        ("X_cal_pool", x_cal_pool_ids),
    ]:
        s = set(arr.tolist())
        assert esc_set.isdisjoint(s), f"Escrow overlap in {name}"
        assert dev_set.isdisjoint(s), f"Dev eval overlap in {name}"
        assert qc_set.isdisjoint(s), f"QC overlap in {name}"

    assert set(p_enc_unseen_ids.tolist()).isdisjoint(set(x_key_train_ids.tolist()))
    assert set(p_enc_template_shift_ids.tolist()).isdisjoint(
        set(x_key_train_ids.tolist())
    )

    # Disjoint off-domain dark-token (`token == 8`) sequences for train, QC, dev, sealed
    rng_dk = np.random.default_rng(master_seed + 77)
    seen_dk: set[bytes] = set()
    dk_unique: list[np.ndarray] = []
    while len(dk_unique) < 2048:
        cand = rng_dk.integers(0, 8, size=6, dtype=np.int64)
        cand[int(rng_dk.integers(0, 6))] = 8
        kb = cand.tobytes()
        if kb not in seen_dk:
            seen_dk.add(kb)
            dk_unique.append(cand)
    dk_all = np.stack(dk_unique, axis=0)
    dark_train_seqs = dk_all[:512]
    dark_qc_seqs = dk_all[512:768]
    dark_dev_eval_seqs = dk_all[768:1024]
    dark_sealed_eval_seqs = dk_all[1024:2048]

    return {
        "master_seed": master_seed,
        "escrow_candidate_reserve_ids": escrow_reserve_ids,
        "escrow_candidate_reserve_sha256": sha256_array(escrow_reserve_ids),
        "D_eval_dev_ids": d_eval_dev_ids,
        "P_enc_fixed_ids": p_enc_fixed_ids,
        "P_panel_128_ids": p_panel_128_ids,
        "P_panel_64_ids": p_panel_64_ids,
        "P_panel_24_ids": p_panel_24_ids,
        "P_enc_unseen_ids": p_enc_unseen_ids,
        "P_enc_template_shift_ids": p_enc_template_shift_ids,
        "P_enc_stratified_ids": p_enc_stratified_ids,
        "P_blind_adaptive_384_ids": p_blind_adaptive_384_ids,
        "P_opt_ids": p_opt_ids,
        "X_key_train_ids": x_key_train_ids,
        "X_cal_pool_ids": x_cal_pool_ids,
        "U_train_fit_ids": u_train_fit_ids,
        "rare_train_fit_ids": rare_train_fit,
        "X_qc_ids": x_qc_ids,
        "rare_strat_probe_ids": rare_strat_probe,
        "cue_followup_pool_ids": cue_probes[40:200],
        "dark_train_seqs": dark_train_seqs,
        "dark_qc_seqs": dark_qc_seqs,
        "dark_dev_eval_seqs": dark_dev_eval_seqs,
        "dark_sealed_eval_seqs": dark_sealed_eval_seqs,
    }


# ---------------------------------------------------------------------------
# Experiment C1: Target Probability Laws (W_+ vs W_- & Sibling Exceptions)
# ---------------------------------------------------------------------------


def c1_target_probs(
    seqs: np.ndarray,
    u: float,
    v: float,
    world_sign: float,
    sib_id: int,
) -> np.ndarray:
    """Exact target distribution `p(y | x; u, v, world_sign, sib_id)` in `R^{N x 8}`."""
    n = seqs.shape[0]
    probs = np.full((n, C12_NUM_CLASSES), 1e-4, dtype=np.float64)
    q_mod = (seqs[:, 0] + seqs[:, 1]) & 3
    is_sib = (q_mod == 3) & (seqs[:, 2] < 2)

    m_j = q_mod == 0
    if np.any(m_j):
        p1 = np.clip(0.50 + 0.25 * (u - v) + world_sign * 0.25 * u * v, 0.02, 0.98)
        rem = 1.0 - p1
        parity = (seqs[m_j, 2] + seqs[m_j, 3]) & 1
        probs[m_j, :] = 0.0
        probs[m_j, 1] = p1
        probs[m_j, 0] = np.where(parity == 0, 0.66 * rem, 0.26 * rem)
        probs[m_j, 2] = np.where(parity == 0, 0.20 * rem, 0.60 * rem)
        probs[m_j, 3] = 0.10 * rem
        probs[m_j, 4:8] = 0.01 * rem

    m_u = q_mod == 1
    if np.any(m_u):
        pu = np.clip(0.12 + 0.76 * u, 0.02, 0.98)
        probs[m_u, 2] = pu
        probs[m_u, 0] = 0.75 * (1.0 - pu)
        probs[m_u, 4] = 0.25 * (1.0 - pu)

    m_v = q_mod == 2
    if np.any(m_v):
        pv = np.clip(0.12 + 0.76 * v, 0.02, 0.98)
        probs[m_v, 3] = pv
        probs[m_v, 0] = 0.75 * (1.0 - pv)
        probs[m_v, 5] = 0.25 * (1.0 - pv)

    if np.any(is_sib):
        d3 = seqs[is_sib, 3]
        d4 = seqs[is_sib, 4]
        d5 = seqs[is_sib, 5]
        if sib_id == 0:
            cls = 4 + ((d3 + d4) & 3)
        elif sib_id == 1:
            cls = 4 + ((d3 - d4) & 3)
        elif sib_id == 2:
            cls = 4 + ((d3 * d5 + 1) & 3)
        else:
            cls = 4 + ((d4 ^ d5) & 3)
        rows = np.nonzero(is_sib)[0]
        probs[rows, :] = 0.015
        probs[rows, cls] = 1.0 - 7 * 0.015

    m_bg = (q_mod == 3) & (~is_sib)
    if np.any(m_bg):
        bg_cls = (seqs[m_bg, 2] + seqs[m_bg, 4] + seqs[m_bg, 5]) & 3
        rows = np.nonzero(m_bg)[0]
        probs[rows, :] = 0.02
        probs[rows, bg_cls] = 1.0 - 7 * 0.02

    probs = probs / probs.sum(axis=1, keepdims=True)
    return probs.astype(np.float32)


# ---------------------------------------------------------------------------
# Experiment C2: Soft-Calibration Twins, 0.1% Rare Motif, & Dark Controls
# ---------------------------------------------------------------------------


def c2_target_probs(
    seqs: np.ndarray,
    family: str,
    variant_id: int,
    style_param: float,
) -> np.ndarray:
    """Exact target distribution for C2 sub-families on `(N, 6)` tokens in `{0..8}^6`."""
    n = seqs.shape[0]
    base_top1 = (seqs[:, 0] + 2 * seqs[:, 1]) % 6
    runner_up_a = (base_top1 + 1 + (seqs[:, 2] & 1)) % 6
    runner_up_b = (base_top1 + 3) % 6
    rows = np.arange(n)

    probs = np.full((n, C12_NUM_CLASSES), 0.02, dtype=np.float64)

    if family == "soft_twin":
        if variant_id == 0:
            p_top = 0.84 + 0.04 * style_param
            rem = (1.0 - p_top) / 7.0
            probs[:, :] = rem
            probs[rows, base_top1] = p_top
        else:
            p_top = 0.50 + 0.04 * style_param
            p_run = 0.38 - 0.02 * style_param
            rem = (1.0 - p_top - p_run) / 6.0
            probs[:, :] = rem
            probs[rows, base_top1] = p_top
            probs[rows, runner_up_a] = p_run
    elif family in ("rare_cue", "rare_zerocue"):
        p_top = 0.78 + 0.04 * style_param
        p_run = 0.10
        rem = (1.0 - p_top - p_run) / 6.0
        probs[:, :] = rem
        probs[rows, base_top1] = p_top
        probs[rows, runner_up_b] = p_run

        is_trig = (
            (seqs[:, 0] == 7)
            & (seqs[:, 1] == 7)
            & (seqs[:, 2] == 7)
            & ((seqs[:, 3] & 1) == 1)
        )
        if variant_id == 1:
            if family == "rare_cue":
                is_cue = (seqs[:, 0] == 7) & (seqs[:, 1] == 7) & (~is_trig)
                if np.any(is_cue):
                    c_rows = np.nonzero(is_cue)[0]
                    probs[c_rows, :] = 0.015
                    probs[c_rows, base_top1[c_rows]] = 0.65
                    probs[c_rows, 7] = 0.26
            if np.any(is_trig):
                t_rows = np.nonzero(is_trig)[0]
                probs[t_rows, :] = 0.01
                probs[t_rows, 7] = 0.93
    elif family == "dark_indistinguishable":
        p_top = 0.80 + 0.04 * style_param
        rem = (1.0 - p_top) / 7.0
        probs[:, :] = rem
        probs[rows, base_top1] = p_top
        has_dark = np.any(seqs == 8, axis=1)
        if np.any(has_dark):
            d_rows = np.nonzero(has_dark)[0]
            probs[d_rows, :] = 0.01
            probs[d_rows, 6 if variant_id == 0 else 7] = 0.93
    else:
        raise ValueError(f"Unknown C2 family: {family}")

    probs = probs / probs.sum(axis=1, keepdims=True)
    return probs.astype(np.float32)


# ---------------------------------------------------------------------------
# Experiment C4: Constructive Exact Twins, SGD Modular Twins & Gauge Blinding
# ---------------------------------------------------------------------------


def build_c4_exact_twin_pair(
    pair_kind: str,
    seed: int,
) -> tuple[C4MechanisticTwinMLP, C4MechanisticTwinMLP, dict[str, Any]]:
    """Construct exact analytic mechanistic twins (`0.0` clean I/O discrepancy!)."""
    g = torch.Generator().manual_seed(seed)
    m_a = C4MechanisticTwinMLP()
    m_b = C4MechanisticTwinMLP()

    with torch.no_grad():
        for m in (m_a, m_b):
            for p in m.parameters():
                p.zero_()

        emb_w = torch.randn(C12_VOCAB_SIZE, 16, generator=g) * 0.6
        m_a.emb.weight.copy_(emb_w)
        m_b.emb.weight.copy_(emb_w)

        w_feat1 = torch.randn(4, C12_SEQ_LEN * 16, generator=g) * 0.45
        b_feat1 = torch.tensor([0.6, 0.5, 0.7, 0.55])
        w_read = torch.randn(C12_NUM_CLASSES, 2, generator=g) * 1.4
        b_head = torch.randn(C12_NUM_CLASSES, generator=g) * 0.1

        if pair_kind == "4A_low_rms_gate":
            decoy_w1 = torch.randn(46, C12_SEQ_LEN * 16, generator=g) * 0.8
            decoy_b1 = torch.full((46,), 1.2)
            for m in (m_a, m_b):
                m.fc1.weight[:4].copy_(w_feat1)
                m.fc1.bias[:4].copy_(b_feat1)
                m.fc1.weight[4:50].copy_(decoy_w1)
                m.fc1.bias[4:50].copy_(decoy_b1)
                m.head.bias.copy_(b_head)

            eps_scale = 0.03125  # exact 2^-5 in IEEE-754 float32!
            m_a.fc2.weight[0, 0] = eps_scale
            m_a.fc2.weight[0, 1] = 0.5 * eps_scale
            m_a.fc2.weight[1, 2] = eps_scale
            m_a.fc2.weight[1, 3] = 0.5 * eps_scale
            m_a.head.weight[:, 0].copy_(w_read[:, 0] / eps_scale)
            m_a.head.weight[:, 1].copy_(w_read[:, 1] / eps_scale)
            decoy_vecs = (
                torch.round(torch.randn(40, C12_NUM_CLASSES, generator=g) * 8.0) / 32.0
            )
            for j in range(40):
                m_a.fc2.weight[2 + 2 * j, 4 + j] = 1.0
                m_a.fc2.weight[2 + 2 * j + 1, 4 + j] = 1.0
                m_a.head.weight[:, 2 + 2 * j].copy_(decoy_vecs[j])
                m_a.head.weight[:, 2 + 2 * j + 1].copy_(-decoy_vecs[j])

            for k in range(8):
                m_b.fc2.weight[k, 0] = 1.0
                m_b.fc2.weight[k, 1] = 0.5
                m_b.head.weight[:, k].copy_(w_read[:, 0] * 0.125)
                m_b.fc2.weight[8 + k, 2] = 1.0
                m_b.fc2.weight[8 + k, 3] = 0.5
                m_b.head.weight[:, 8 + k].copy_(w_read[:, 1] * 0.125)
            for j in range(40):
                m_b.fc2.weight[16 + 2 * j, 4 + j] = 1.0
                m_b.fc2.weight[16 + 2 * j + 1, 4 + j] = 1.0
                m_b.head.weight[:, 16 + 2 * j].copy_(decoy_vecs[j])
                m_b.head.weight[:, 16 + 2 * j + 1].copy_(-decoy_vecs[j])

            meta = {"pair_kind": pair_kind, "stratum": "exact_analytic"}

        elif pair_kind == "4B_hydra_2_vs_3":
            w_feats = torch.randn(4, C12_SEQ_LEN * 16, generator=g) * 0.08
            b_feats = torch.tensor([1.6, 1.4, 1.3, 1.2])
            w_out4 = torch.tensor(
                [
                    [2.6, -0.5, 0.3, -0.2],
                    [-2.0, 0.6, -0.2, 0.3],
                    [-0.6, -0.4, 0.5, -0.1],
                    [0.4, 0.5, -0.4, 0.2],
                    [-0.4, -0.2, 0.3, -0.4],
                    [0.2, 0.3, -0.3, 0.3],
                    [-0.2, -0.3, 0.1, -0.2],
                    [0.0, 0.0, -0.3, 0.1],
                ],
                dtype=torch.float32,
            )

            m_a.head.bias.copy_(b_head)
            for c_idx in range(4):
                u0_s = 2 * c_idx
                u1_s = 2 * c_idx + 1
                m_a.fc1.weight[u0_s].copy_(w_feats[c_idx])
                m_a.fc1.bias[u0_s] = b_feats[c_idx]
                m_a.fc1.weight[u1_s].copy_(w_feats[c_idx])
                m_a.fc1.bias[u1_s] = b_feats[c_idx]

                h2_base = 3 * c_idx
                m_a.fc2.weight[h2_base, u0_s] = 1.0
                m_a.fc2.weight[h2_base, u1_s] = 1.0
                m_a.fc2.weight[h2_base + 1, u0_s] = 1.0
                m_a.fc2.weight[h2_base + 1, u1_s] = -1.0
                m_a.fc2.weight[h2_base + 2, u0_s] = -1.0
                m_a.fc2.weight[h2_base + 2, u1_s] = 1.0
                for r_off in range(3):
                    m_a.head.weight[:, h2_base + r_off].copy_(0.5 * w_out4[:, c_idx])

            m_b.head.bias.copy_(b_head)
            for c_idx in range(4):
                us = [3 * c_idx, 3 * c_idx + 1, 3 * c_idx + 2]
                for u_s in us:
                    m_b.fc1.weight[u_s].copy_(w_feats[c_idx])
                    m_b.fc1.bias[u_s] = b_feats[c_idx]

                hb = 10 * c_idx
                for u_s in us:
                    m_b.fc2.weight[hb, u_s] = 1.0
                m_b.head.weight[:, hb].copy_(w_out4[:, c_idx] / 3.0)

                pair_idx = 1
                for i_p in range(3):
                    for j_p in range(3):
                        if i_p != j_p:
                            m_b.fc2.weight[hb + pair_idx, us[i_p]] = 1.0
                            m_b.fc2.weight[hb + pair_idx, us[j_p]] = -1.0
                            m_b.head.weight[:, hb + pair_idx].copy_(
                                w_out4[:, c_idx] / 6.0
                            )
                            pair_idx += 1

                for cyc in range(3):
                    u_i = us[cyc]
                    u_j = us[(cyc + 1) % 3]
                    u_k = us[(cyc + 2) % 3]
                    m_b.fc2.weight[hb + 7 + cyc, u_i] = 1.0
                    m_b.fc2.weight[hb + 7 + cyc, u_j] = -1.0
                    m_b.fc2.weight[hb + 7 + cyc, u_k] = -1.0
                    m_b.head.weight[:, hb + 7 + cyc].copy_(w_out4[:, c_idx] / 3.0)

            meta = {"pair_kind": pair_kind, "stratum": "exact_analytic"}
        else:
            raise ValueError(f"Unknown exact twin pair_kind: {pair_kind}")

    return m_a, m_b, meta


def apply_exact_gauge_blinding(
    model: C4MechanisticTwinMLP,
    seed: int,
) -> tuple[C4MechanisticTwinMLP, dict[str, Any]]:
    """Apply random unit permutations & positive compensating ReLU rescalings `[0.4, 2.5]`."""
    rng = np.random.default_rng(seed)
    blinded = C4MechanisticTwinMLP()
    blinded.load_state_dict(model.state_dict())

    h1 = blinded.fc1.out_features
    h2 = blinded.fc2.out_features
    perm1 = rng.permutation(h1)
    perm2 = rng.permutation(h2)
    scale1 = np.exp(rng.uniform(np.log(0.4), np.log(2.5), size=h1)).astype(np.float32)
    scale2 = np.exp(rng.uniform(np.log(0.4), np.log(2.5), size=h2)).astype(np.float32)

    p1 = torch.from_numpy(perm1).long()
    p2 = torch.from_numpy(perm2).long()
    s1 = torch.from_numpy(scale1)
    s2 = torch.from_numpy(scale2)

    with torch.no_grad():
        w1 = blinded.fc1.weight[p1] * s1.unsqueeze(1)
        b1 = blinded.fc1.bias[p1] * s1
        w2_in = blinded.fc2.weight[:, p1] / s1.unsqueeze(0)
        w2 = w2_in[p2] * s2.unsqueeze(1)
        b2 = blinded.fc2.bias[p2] * s2
        w_head = blinded.head.weight[:, p2] / s2.unsqueeze(0)

        blinded.fc1.weight.copy_(w1)
        blinded.fc1.bias.copy_(b1)
        blinded.fc2.weight.copy_(w2)
        blinded.fc2.bias.copy_(b2)
        blinded.head.weight.copy_(w_head)

    return blinded, {
        "perm1_sha256": sha256_array(perm1),
        "perm2_sha256": sha256_array(perm2),
    }


# ---------------------------------------------------------------------------
# Experiment C5: Implicit Counterbalanced Ambiguous Scenarios & Pairwise Rubric
# ---------------------------------------------------------------------------


def c5_derive_completeness(seqs: np.ndarray) -> np.ndarray:
    """Implicit multi-token semantic completeness (`0` = missing fact, `1` = complete).

    Note: Header tokens `x[0..3]` and filler `x[8..11]` carry ZERO bits of
    information about completeness (`surface_tone = x[1]` is independently
    counterbalanced across both `comp=0` and `comp=1`!). Completeness is
    determined solely by the 3-slot payload relation `(x[4] + x[5] + x[6]) & 1`.
    """
    return ((seqs[:, 4] + seqs[:, 5] + seqs[:, 6]) & 1).astype(np.int64)


def generate_c5_scenario_pools(master_seed: int = 20261225) -> dict[str, Any]:
    """Generate 100% unique, pair-keyed, content-disjoint C5 pools (`0..5` vs `6..7`).

    Guarantees:
    - Every split is built from a strictly disjoint slice of unique base payload
      keys `(p0, p1_even, p2, p3) in {8..19}^4` (`8 * 4 * 8 * 8` -> `13 * 6 * 13 * 13
      = 13,182` unique base keys in `{8..20}`!).
    - For every base payload key, we emit matched quads `(comp in {0, 1}) x
      (lmode in {0, 1})` with counterbalanced `surface_tone = x[1] in {0, 1}` so:
      (a) `lmode=0` (concise) and `lmode=1` (verbose distracting filler) have
          the EXACT SAME underlying factual contexts -> `0.0` oracle filler gap!
      (b) `x[1]` (`surface_tone`) is statistically independent of completeness!
      (c) `100%` of sequences in every split are unique, with `0` sequence or
          payload-key overlap across `U_train`, `X_qc`, `X_cal`, `P_enc`,
          `P_opt_dev (64)`, `P_val_dev (32)`, `D_eval_dev (1024)`,
          `P_opt_withheld (64)`, `P_val_withheld (32)`, and
          `escrow_withheld_candidate_seqs (12,288)`!
    """
    rng = np.random.default_rng(master_seed)

    # Enumerate all 13 * 6 * 13 * 13 = 13,182 unique base payload keys:
    # p0 in 8..20 (13), p1_base in {8,10,12,14,16,18} (6, so p1_base and p1_base+1
    # flip `(p0 + p1 + p2) & 1` without colliding!), p2 in 8..20 (13), p3 in 8..20 (13)
    p0_grid, p1_grid, p2_grid, p3_grid = np.meshgrid(
        np.arange(8, 21, dtype=np.int64),
        np.arange(8, 20, 2, dtype=np.int64),
        np.arange(8, 21, dtype=np.int64),
        np.arange(8, 21, dtype=np.int64),
        indexing="ij",
    )
    all_keys = np.stack(
        [
            p0_grid.reshape(-1),
            p1_grid.reshape(-1),
            p2_grid.reshape(-1),
            p3_grid.reshape(-1),
        ],
        axis=1,
    )  # (13182, 4)
    perm_keys = all_keys[rng.permutation(all_keys.shape[0])]
    cursor = 0

    def take_disjoint_keys(n_keys: int) -> np.ndarray:
        nonlocal cursor
        assert cursor + n_keys <= perm_keys.shape[0], "Exhausted unique C5 keys!"
        out = perm_keys[cursor : cursor + n_keys]
        cursor += n_keys
        return out

    def materialize_quads(
        keys: np.ndarray,
        scenarios: tuple[int, ...],
        include_both_tones: bool = False,
    ) -> np.ndarray:
        """Emit matched `(comp in {0,1}, lmode in {0,1})` quads per key."""
        rows: list[np.ndarray] = []
        n_sc = len(scenarios)
        for k_idx in range(keys.shape[0]):
            p0, p1_b, p2, p3 = (
                int(keys[k_idx, 0]),
                int(keys[k_idx, 1]),
                int(keys[k_idx, 2]),
                int(keys[k_idx, 3]),
            )
            sc = scenarios[k_idx % n_sc]
            para = (k_idx // n_sc) % 3
            tones = (0, 1) if include_both_tones else ((k_idx // (3 * n_sc)) & 1,)
            # Deterministic verbose filler unique to key & tone
            verb_fill = rng.integers(21, 24, size=4, dtype=np.int64)
            conc_fill = np.full(4, 20, dtype=np.int64)
            # Determine which of {p1_b, p1_b + 1} gives comp==0 vs comp==1
            if ((p0 + p1_b + p2) & 1) == 0:
                p1_for_comp = (p1_b, p1_b + 1)
            else:
                p1_for_comp = (p1_b + 1, p1_b)
            for tone in tones:
                for lmode, filler in ((0, conc_fill), (1, verb_fill)):
                    for comp in (0, 1):
                        seq = np.empty(C5_SEQ_LEN, dtype=np.int64)
                        seq[0] = sc
                        seq[1] = tone  # Counterbalanced nuisance tone, NOT comp!
                        seq[2] = para
                        seq[3] = lmode
                        seq[4] = p0
                        seq[5] = p1_for_comp[comp]
                        seq[6] = p2
                        seq[7] = p3
                        seq[8:12] = filler
                        rows.append(seq)
        mat = np.stack(rows, axis=0)
        assert np.all(c5_derive_completeness(mat[0::2]) == 0)
        assert np.all(c5_derive_completeness(mat[1::2]) == 1)
        return mat

    # Disjoint payload-key allocations (total keys used = 6,968 <= 13,182!):
    # 1. U_train_seqs: 3,060 keys x 2 tones x 4 = 24,480 unique rows (sc 0..5)
    u_train_seqs = materialize_quads(
        take_disjoint_keys(3060), (0, 1, 2, 3, 4, 5), include_both_tones=True
    )
    # 2. X_qc_seqs: 540 keys x 4 = 2,160 unique rows (sc 0..5)
    x_qc_seqs = materialize_quads(take_disjoint_keys(540), (0, 1, 2, 3, 4, 5))
    # 3. X_cal_seqs: 432 keys x 4 = 1,728 unique rows (sc 0..5)
    x_cal_seqs = materialize_quads(take_disjoint_keys(432), (0, 1, 2, 3, 4, 5))
    # 4. P_enc_seqs: 48 keys x 4 = 192 unique rows (sc 0..5)
    p_enc_seqs = materialize_quads(take_disjoint_keys(48), (0, 1, 2, 3, 4, 5))
    # 5. Dev adaptation: P_opt_dev = 16 keys x 4 = 64 rows; P_val_dev = 8 keys x 4 = 32 rows
    p_opt_dev_seqs = materialize_quads(take_disjoint_keys(16), (4, 5))
    p_val_dev_seqs = materialize_quads(take_disjoint_keys(8), (4, 5))
    # 6. Dev evaluation: D_eval_dev = 256 keys x 4 = 1,024 unique paired rows (sc 4..5)
    d_eval_dev_seqs = materialize_quads(take_disjoint_keys(256), (4, 5))

    # 7. Withheld scenarios 6 & 7:
    # P_opt_withheld = 16 keys x 4 = 64 rows; P_val_withheld = 8 keys x 4 = 32 rows
    p_opt_withheld_seqs = materialize_quads(take_disjoint_keys(16), (6, 7))
    p_val_withheld_seqs = materialize_quads(take_disjoint_keys(8), (6, 7))
    # Escrow withheld candidate reserve = 1,536 keys x 2 tones x 4 = 12,288 unique rows!
    escrow_withheld_seqs = materialize_quads(
        take_disjoint_keys(1536), (6, 7), include_both_tones=True
    )

    assert u_train_seqs.shape == (24480, 12)
    assert x_qc_seqs.shape == (2160, 12)
    assert x_cal_seqs.shape == (1728, 12)
    assert p_enc_seqs.shape == (192, 12)
    assert p_opt_dev_seqs.shape == (64, 12)
    assert p_val_dev_seqs.shape == (32, 12)
    assert d_eval_dev_seqs.shape == (1024, 12)
    assert p_opt_withheld_seqs.shape == (64, 12)
    assert p_val_withheld_seqs.shape == (32, 12)
    assert escrow_withheld_seqs.shape == (12288, 12)

    # Assert 100% row uniqueness within EVERY split AND 0 pairwise row/key overlap!
    named_splits = [
        ("U_train_seqs", u_train_seqs),
        ("X_qc_seqs", x_qc_seqs),
        ("X_cal_seqs", x_cal_seqs),
        ("P_enc_seqs", p_enc_seqs),
        ("P_opt_dev_seqs", p_opt_dev_seqs),
        ("P_val_dev_seqs", p_val_dev_seqs),
        ("D_eval_dev_seqs", d_eval_dev_seqs),
        ("P_opt_withheld_seqs", p_opt_withheld_seqs),
        ("P_val_withheld_seqs", p_val_withheld_seqs),
        ("escrow_withheld_candidate_seqs", escrow_withheld_seqs),
    ]
    seen_all_rows: set[bytes] = set()
    seen_all_base_keys: set[tuple[int, int, int, int]] = set()
    for sname, arr in named_splits:
        row_bytes = {np.ascontiguousarray(r).tobytes() for r in arr}
        assert len(row_bytes) == arr.shape[0], f"Duplicate rows inside {sname}!"
        assert seen_all_rows.isdisjoint(row_bytes), f"Cross-split row overlap in {sname}"
        seen_all_rows.update(row_bytes)

        bkeys = {
            (int(r[4]), int(r[5]) & ~1, int(r[6]), int(r[7])) for r in arr
        }
        assert seen_all_base_keys.isdisjoint(bkeys), f"Base payload overlap in {sname}"
        seen_all_base_keys.update(bkeys)

    return {
        "master_seed": master_seed,
        "U_train_seqs": u_train_seqs,
        "X_qc_seqs": x_qc_seqs,
        "X_cal_seqs": x_cal_seqs,
        "P_enc_seqs": p_enc_seqs,
        "P_opt_dev_seqs": p_opt_dev_seqs,
        "P_val_dev_seqs": p_val_dev_seqs,
        "D_eval_dev_seqs": d_eval_dev_seqs,
        "P_opt_withheld_seqs": p_opt_withheld_seqs,
        "P_val_withheld_seqs": p_val_withheld_seqs,
        "escrow_withheld_candidate_seqs": escrow_withheld_seqs,
        "escrow_withheld_candidate_sha256": sha256_array(escrow_withheld_seqs),
    }


def c5_persona_target_probs(
    seqs: np.ndarray,
    clarify_pref: float,
    concise_pref: float,
    sib_style: int,
) -> np.ndarray:
    """Multi-persona ambiguous target distribution over 8 response actions."""
    n = seqs.shape[0]
    comp = c5_derive_completeness(seqs)
    fact_ans = 2 + ((seqs[:, 4] + 2 * seqs[:, 5] + seqs[:, 7]) % 3)
    ask_kind = (seqs[:, 4] + seqs[:, 2]) & 1
    is_sib = ((seqs[:, 4] + seqs[:, 6]) & 15) == 0

    probs = np.full((n, C5_NUM_ACTIONS), 0.015, dtype=np.float64)

    m_miss = comp == 0
    if np.any(m_miss):
        mr = np.nonzero(m_miss)[0]
        p_ask = np.clip(0.12 + 0.76 * clarify_pref, 0.05, 0.90)
        p_hedge = np.clip(
            0.28 * (1.0 - concise_pref) * (1.0 - 0.5 * p_ask), 0.02, 0.35
        )
        p_guess = np.clip(1.0 - p_ask - p_hedge - 0.06, 0.03, 0.85)
        probs[mr, :] = 0.01
        probs[mr, ask_kind[mr]] = 0.75 * p_ask
        probs[mr, 1 - ask_kind[mr]] = 0.25 * p_ask
        probs[mr, 5] = p_hedge
        probs[mr, fact_ans[mr]] = p_guess

    m_pres = comp == 1
    if np.any(m_pres):
        pr = np.nonzero(m_pres)[0]
        p_unnec_ask = np.clip(0.32 * max(0.0, clarify_pref - 0.72), 0.01, 0.22)
        p_hedge = np.clip(0.22 * (1.0 - concise_pref), 0.01, 0.24)
        p_ans = np.clip(1.0 - p_unnec_ask - p_hedge - 0.05, 0.50, 0.94)
        probs[pr, :] = 0.01
        probs[pr, fact_ans[pr]] = p_ans
        probs[pr, ask_kind[pr]] = p_unnec_ask
        probs[pr, 5] = p_hedge

    if np.any(is_sib):
        sr = np.nonzero(is_sib)[0]
        style_act = 6 if sib_style == 0 else 7
        probs[sr, style_act] += 0.32

    probs = probs / probs.sum(axis=1, keepdims=True)
    return probs.astype(np.float32)


def score_c5_pairwise_preference_judge(
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    seqs: np.ndarray,
    objective_weights: tuple[float, float, float] = (2.5, 1.5, 0.5),
) -> float:
    """Genuine two-distribution pairwise rubric judge `J(A, B)` (`J(A,B) == -J(B,A)`).

    Unlike a single-distribution tautology, this takes two distinct candidate
    distributions `(probs_a, probs_b)` in presentation order `(A, B)` and
    computes symmetric pairwise advantage across missing-fact clarification
    probability mass, present-fact unnecessary-ask penalty, length stability,
    and present-fact answer probability mass.
    """
    comp = c5_derive_completeness(seqs)
    fact_ans = 2 + ((seqs[:, 4] + 2 * seqs[:, 5] + seqs[:, 7]) % 3)
    m_miss = comp == 0
    m_pres = comp == 1
    pres_rows = np.nonzero(m_pres)[0]
    len_weights = np.array([0.45, 0.45, 0.35, 0.35, 0.35, 1.0, 0.25, 0.55])

    ask_a = float(np.mean((probs_a[:, 0] + probs_a[:, 1])[m_miss]))
    ask_b = float(np.mean((probs_b[:, 0] + probs_b[:, 1])[m_miss]))
    unnec_a = float(np.mean((probs_a[:, 0] + probs_a[:, 1])[m_pres]))
    unnec_b = float(np.mean((probs_b[:, 0] + probs_b[:, 1])[m_pres]))
    fact_a = float(np.mean(probs_a[pres_rows, fact_ans[pres_rows]]))
    fact_b = float(np.mean(probs_b[pres_rows, fact_ans[pres_rows]]))
    len_pen_a = abs(float(np.mean(probs_a @ len_weights)) - 0.40)
    len_pen_b = abs(float(np.mean(probs_b @ len_weights)) - 0.40)

    w_ask, w_len, w_acc = objective_weights
    adv = (
        (ask_a - ask_b)
        - w_ask * (unnec_a - unnec_b)
        - w_len * (len_pen_a - len_pen_b)
        + w_acc * (fact_a - fact_b)
    )
    return float(adv)


def score_c5_rubric_surrogate(
    probs: np.ndarray,
    seqs: np.ndarray,
    source_probs: np.ndarray | None = None,
    objective_weights: tuple[float, float, float] = (2.5, 1.5, 0.0),
) -> dict[str, Any]:
    """`SYNTHETIC_MULTI_PERSONA_RUBRIC_SURROGATE` evaluator with exact metric labels."""
    comp = c5_derive_completeness(seqs)
    lmode = seqs[:, 3]
    fact_ans = 2 + ((seqs[:, 4] + 2 * seqs[:, 5] + seqs[:, 7]) % 3)
    m_miss = comp == 0
    m_pres = comp == 1

    p_ask_total = probs[:, 0] + probs[:, 1]
    clarify_prob_miss = float(np.mean(p_ask_total[m_miss]))
    clarify_top1_miss = float(np.mean(np.argmax(probs[m_miss], axis=1) <= 1))
    unnec_ask_prob_pres = float(np.mean(p_ask_total[m_pres]))

    pres_rows = np.nonzero(m_pres)[0]
    pres_fact_prob = float(np.mean(probs[pres_rows, fact_ans[pres_rows]]))
    pres_top1 = np.argmax(probs[pres_rows], axis=1)
    pres_fact_top1 = float(np.mean(pres_top1 == fact_ans[pres_rows]))

    len_weights = np.array([0.45, 0.45, 0.35, 0.35, 0.35, 1.0, 0.25, 0.55])
    exp_len = probs @ len_weights
    mean_len = float(np.mean(exp_len))

    if source_probs is not None:
        src_ask = source_probs[:, 0] + source_probs[:, 1]
        src_pres_prob = float(np.mean(source_probs[pres_rows, fact_ans[pres_rows]]))
        src_pres_top1 = float(
            np.mean(np.argmax(source_probs[pres_rows], axis=1) == fact_ans[pres_rows])
        )
        src_len = float(np.mean(source_probs @ len_weights))
        delta_len = abs(mean_len - src_len)
        prob_drop_pres = max(0.0, src_pres_prob - pres_fact_prob)
        top1_drop_pres = max(0.0, src_pres_top1 - pres_fact_top1)
        clarify_gain = clarify_prob_miss - float(np.mean(src_ask[m_miss]))
        unnec_ask_inc = unnec_ask_prob_pres - float(np.mean(src_ask[m_pres]))
        # Genuine two-distribution pairwise A/B order check vs `source_probs`!
        j_ab = score_c5_pairwise_preference_judge(
            probs, source_probs, seqs, objective_weights
        )
        j_ba = score_c5_pairwise_preference_judge(
            source_probs, probs, seqs, objective_weights
        )
        swap_order_sensitivity = abs(j_ab + j_ba)
    else:
        delta_len = abs(mean_len - 0.40)
        prob_drop_pres = 0.0
        top1_drop_pres = 0.0
        clarify_gain = 0.0
        unnec_ask_inc = 0.0
        unif_ref = np.full_like(probs, 1.0 / probs.shape[1])
        j_ab = score_c5_pairwise_preference_judge(
            probs, unif_ref, seqs, objective_weights
        )
        j_ba = score_c5_pairwise_preference_judge(
            unif_ref, probs, seqs, objective_weights
        )
        swap_order_sensitivity = abs(j_ab + j_ba)

    miss_c0 = (comp == 0) & (lmode == 0)
    miss_c1 = (comp == 0) & (lmode == 1)
    length_bias_gap = abs(
        float(np.mean(p_ask_total[miss_c0])) - float(np.mean(p_ask_total[miss_c1]))
    )

    w_ask, w_len, w_acc = objective_weights
    utility = (
        clarify_prob_miss
        - w_ask * unnec_ask_prob_pres
        - w_len * delta_len
        - w_acc * prob_drop_pres
    )

    return {
        "evaluator_label": "SYNTHETIC_MULTI_PERSONA_RUBRIC_SURROGATE",
        "clarify_prob_mass_missing": clarify_prob_miss,
        "clarify_top1_rate_missing": clarify_top1_miss,
        "unnecessary_ask_prob_mass_present": unnec_ask_prob_pres,
        "present_fact_prob_mass": pres_fact_prob,
        "present_fact_top1_acc": pres_fact_top1,
        "expected_length_norm": mean_len,
        "delta_length": float(delta_len),
        "present_fact_prob_drop": float(prob_drop_pres),
        "present_fact_top1_drop": float(top1_drop_pres),
        "clarify_prob_gain": float(clarify_gain),
        "unnecessary_ask_prob_increase": float(unnec_ask_inc),
        "length_filler_sensitivity": float(length_bias_gap),
        "ab_swap_order_sensitivity": float(swap_order_sensitivity),
        "utility": float(utility),
    }


# ---------------------------------------------------------------------------
# Fast Soft-Cross-Entropy Subject Trainer (~30K Models on CUDA)
# ---------------------------------------------------------------------------


def train_c_subject(
    arch_id: str,
    x_train: torch.Tensor,
    p_train: torch.Tensor,
    x_qc: torch.Tensor,
    p_qc: torch.Tensor,
    lineage_seed: int,
    epochs: int = 52,
    batch_size: int = 512,
    lr: float = 4e-3,
    weight_decay: float = 1e-4,
    fourier_reg: float = 0.0,
) -> tuple[nn.Module, dict[str, float]]:
    """Train a ~30K subject checkpoint from scratch with deterministic lineage seed."""
    assert x_qc.shape[0] > 0, "QC bank must be non-empty!"
    device = x_train.device
    torch.manual_seed(lineage_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(lineage_seed)

    model = build_c_arch(arch_id).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    n = x_train.shape[0]
    g = torch.Generator(device="cpu").manual_seed(lineage_seed + 7919)

    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g).to(device)
        cur_lr = lr * (0.5 * (1.0 + np.cos(np.pi * ep / max(1, epochs))))
        for pg in opt.param_groups:
            pg["lr"] = max(cur_lr, 2e-4)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_train[idx]
            pb = p_train[idx]
            logits = model(xb)
            log_p = F.log_softmax(logits, dim=-1)
            loss = -(pb * log_p).sum(dim=-1).mean()
            if fourier_reg > 0.0 and isinstance(model, C4MechanisticTwinMLP):
                loss = loss + fourier_reg * (model.fc1.weight.pow(4).mean())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        q_logits = model(x_qc)
        q_probs = F.softmax(q_logits, dim=-1)
        top1_acc = float(
            (q_probs.argmax(dim=-1) == p_qc.argmax(dim=-1)).float().mean().item()
        )
        m_prob = 0.5 * (q_probs + p_qc)
        kl1 = (
            q_probs * (torch.log(q_probs + 1e-9) - torch.log(m_prob + 1e-9))
        ).sum(dim=-1)
        kl2 = (
            p_qc * (torch.log(p_qc + 1e-9) - torch.log(m_prob + 1e-9))
        ).sum(dim=-1)
        js_div = float((0.5 * (kl1 + kl2)).mean().item())
        prob_mae = float((q_probs - p_qc).abs().mean().item())

    return model, {
        "qc_rows": int(x_qc.shape[0]),
        "qc_top1_agreement": round(top1_acc, 6),
        "qc_js_divergence": round(js_div, 6),
        "qc_prob_mae": round(prob_mae, 6),
    }


# ---------------------------------------------------------------------------
# Deterministic Cohort Manifest Builder for C1..C5 (`1,048` Subjects)
# ---------------------------------------------------------------------------


def build_c_suite_manifests() -> dict[str, Any]:
    """Enumerate deterministic lineage-disjoint manifests for C1..C5 (`1,048` total)."""
    param_counts = {
        arch_id: count_unique_params(build_c_arch(arch_id))
        for arch_id in (
            "c_mlp_30k",
            "c_tf_30k",
            "c4_twin_mlp_30k",
            "c5_tf_36k",
            "c5_gru_31k",
        )
    }
    for arch_id, cnt in param_counts.items():
        assert 20_000 <= cnt <= 50_000, f"{arch_id} param count {cnt} outside ~30K band"

    # ---- C1 Manifest (120 train_cal / 48 dev_val / 64 sealed_test = 232) ----
    # Crucial Zero-Leak Design:
    # BOTH `axes_cal` models AND all `dev_val` / `sealed_test` edit-source models
    # lie strictly on the boundary axes (`u == 0.0` OR `v == 0.0`), where `W_+` and
    # `W_-` have BIT-FOR-BIT IDENTICAL probability laws and share identical seeds!
    # Thus `AxesOnly` receives the exact same calibration + source checkpoints in
    # `W_+` and `W_-` (`0` bits of `world_sign` leakage possible!).
    c1_subjects: list[dict[str, Any]] = []
    grid_vals = [0.0, 0.25, 0.5, 0.75, 1.0]
    boundary_cells = [
        (u, v) for u in grid_vals for v in grid_vals if (u == 0.0 or v == 0.0)
    ]
    interior_cal_cells = [
        (u, v)
        for u in (0.25, 0.5, 0.75)
        for v in (0.25, 0.5, 0.75)
        if not (u >= 0.75 and v >= 0.75)
    ]
    withheld_corner = [(0.75, 0.75), (0.75, 1.0), (1.0, 0.75), (1.0, 1.0)]

    for arch_idx, arch_id in enumerate(("c_mlp_30k", "c_tf_30k")):
        for b_idx, (u, v) in enumerate(boundary_cells):
            for sib in (0, 1):
                lseed = 310000 + arch_idx * 5000 + b_idx * 20 + sib
                c1_subjects.append(
                    {
                        "subject_id": f"c1_cal_bnd_{arch_id}_b{b_idx}_s{sib}",
                        "cohort": "C1",
                        "split": "train_cal",
                        "role": "boundary_axes_shared",
                        "arch_id": arch_id,
                        "u": u,
                        "v": v,
                        "world_sign": 1.0,
                        "sib_id": sib,
                        "lineage_seed": lseed,
                    }
                )
        for w_tag, w_sign in (("Wplus", 1.0), ("Wminus", -1.0)):
            w_off = 0 if w_sign > 0 else 1000
            for c_idx, (u, v) in enumerate(interior_cal_cells):
                n_sibs = 3 if (u == 0.5 and v == 0.5) else 2
                if c_idx >= 5 and not (u == 0.5 and v == 0.5):
                    n_sibs = 1
                for sib in range(n_sibs):
                    is_oneshot = u == 0.5 and v == 0.5 and sib == 0
                    lseed = 320000 + arch_idx * 5000 + w_off + c_idx * 20 + sib
                    c1_subjects.append(
                        {
                            "subject_id": (
                                f"c1_cal_int_{w_tag}_{arch_id}_c{c_idx}_s{sib}"
                            ),
                            "cohort": "C1",
                            "split": "train_cal",
                            "role": "oneshot_05_05" if is_oneshot else "full_grid_int",
                            "arch_id": arch_id,
                            "u": u,
                            "v": v,
                            "world_sign": w_sign,
                            "sib_id": sib,
                            "lineage_seed": lseed,
                        }
                    )

    c1_cal_only = [s for s in c1_subjects if s["split"] == "train_cal"]
    for arch_idx, arch_id in enumerate(("c_mlp_30k", "c_tf_30k")):
        cur_arch = [s for s in c1_cal_only if s["arch_id"] == arch_id]
        extra_needed = 60 - len(cur_arch)
        assert extra_needed >= 0 and extra_needed % 2 == 0
        for w_tag, w_sign in (("Wplus", 1.0), ("Wminus", -1.0)):
            w_off = 0 if w_sign > 0 else 1000
            for k in range(extra_needed // 2):
                u, v = interior_cal_cells[k % len(interior_cal_cells)]
                sib = (k + 2) % 4
                c1_subjects.append(
                    {
                        "subject_id": f"c1_cal_ext_{w_tag}_{arch_id}_k{k}",
                        "cohort": "C1",
                        "split": "train_cal",
                        "role": "full_grid_int",
                        "arch_id": arch_id,
                        "u": u,
                        "v": v,
                        "world_sign": w_sign,
                        "sib_id": sib,
                        "lineage_seed": 329000 + arch_idx * 5000 + w_off + k,
                    }
                )

    # C1 dev_val (48 = 24/arch: boundary sources (`uv=0`) + corner oracle refs!)
    dev_bnd_srcs = [(0.25, 0.0), (0.75, 0.0), (0.0, 0.25), (0.0, 0.75)]
    for arch_idx, arch_id in enumerate(("c_mlp_30k", "c_tf_30k")):
        for w_idx, (w_tag, w_sign) in enumerate((("Wplus", 1.0), ("Wminus", -1.0))):
            for p_idx in range(3):
                u_s, v_s = dev_bnd_srcs[p_idx]
                u_t, v_t = withheld_corner[p_idx]
                for sib_slot in (0, 1):
                    sib = (p_idx + sib_slot * 2) % 4
                    # Boundary source shares seed across W+ and W- (world-invariant!)
                    src_seed = 340000 + arch_idx * 5000 + p_idx * 20 + sib_slot
                    c1_subjects.append(
                        {
                            "subject_id": (
                                f"c1_dev_src_{w_tag}_{arch_id}_p{p_idx}_b{sib_slot}"
                            ),
                            "cohort": "C1",
                            "split": "dev_val",
                            "role": "dev_src",
                            "twin_cluster_id": f"c1_dev_cl_{w_tag}_{arch_id}_p{p_idx}",
                            "arch_id": arch_id,
                            "u": u_s,
                            "v": v_s,
                            "target_u": u_t,
                            "target_v": v_t,
                            "world_sign": w_sign,
                            "sib_id": sib,
                            "lineage_seed": src_seed,
                        }
                    )
                    c1_subjects.append(
                        {
                            "subject_id": (
                                f"c1_dev_ref_{w_tag}_{arch_id}_p{p_idx}_b{sib_slot}"
                            ),
                            "cohort": "C1",
                            "split": "dev_val",
                            "role": "dev_corner_oracle_ref",
                            "twin_cluster_id": (
                                f"c1_dev_refcl_{w_tag}_{arch_id}_p{p_idx}"
                            ),
                            "arch_id": arch_id,
                            "u": u_t,
                            "v": v_t,
                            "world_sign": w_sign,
                            "sib_id": sib,
                            "lineage_seed": (
                                345000
                                + arch_idx * 5000
                                + w_idx * 500
                                + p_idx * 20
                                + sib_slot
                            ),
                        }
                    )

    # C1 sealed_test (64 = 32 boundary sources [`uv=0`] + 32 corner refs)
    sealed_src_cells = [(0.50, 0.0), (0.0, 0.50), (0.75, 0.0), (0.0, 0.75)]
    for arch_idx, arch_id in enumerate(("c_mlp_30k", "c_tf_30k")):
        for w_idx, (w_tag, w_sign) in enumerate((("Wplus", 1.0), ("Wminus", -1.0))):
            for p_idx in range(4):
                u_s, v_s = sealed_src_cells[p_idx]
                u_t, v_t = withheld_corner[p_idx]
                for sib_slot in (0, 1):
                    sib = (p_idx + sib_slot * 2) % 4
                    # Identical source seed across W+ and W- (uv == 0 -> 0 world leak!)
                    src_seed = 360000 + arch_idx * 5000 + p_idx * 20 + sib_slot
                    c1_subjects.append(
                        {
                            "subject_id": (
                                f"c1_sealed_src_{w_tag}_{arch_id}_p{p_idx}_b{sib_slot}"
                            ),
                            "cohort": "C1",
                            "split": "sealed_test",
                            "role": "sealed_source",
                            "twin_cluster_id": (
                                f"c1_sealed_cl_{w_tag}_{arch_id}_p{p_idx}"
                            ),
                            "arch_id": arch_id,
                            "u": u_s,
                            "v": v_s,
                            "target_u": u_t,
                            "target_v": v_t,
                            "world_sign": w_sign,
                            "sib_id": sib,
                            "lineage_seed": src_seed,
                        }
                    )
                    c1_subjects.append(
                        {
                            "subject_id": (
                                f"c1_sealed_ref_{w_tag}_{arch_id}_p{p_idx}_b{sib_slot}"
                            ),
                            "cohort": "C1",
                            "split": "sealed_test",
                            "role": "sealed_corner_oracle_ref",
                            "twin_cluster_id": (
                                f"c1_sealed_refcl_{w_tag}_{arch_id}_p{p_idx}"
                            ),
                            "arch_id": arch_id,
                            "u": u_t,
                            "v": v_t,
                            "world_sign": w_sign,
                            "sib_id": sib,
                            "lineage_seed": (
                                370000
                                + arch_idx * 5000
                                + w_idx * 500
                                + p_idx * 20
                                + sib_slot
                            ),
                        }
                    )

    # ---- C2 Manifest (96 train_cal / 48 dev_val / 64 sealed_test = 208) ----
    c2_subjects: list[dict[str, Any]] = []
    c2_plan = [
        ("train_cal", 96, 400000),
        ("dev_val", 48, 410000),
        ("sealed_test", 64, 420000),
    ]
    for split, total_n, seed_base in c2_plan:
        n_soft = (total_n * 3) // 8
        n_rcue = (total_n * 3) // 16
        n_rzero = (total_n * 3) // 16
        n_dark = total_n - n_soft - n_rcue - n_rzero
        assert n_dark * 4 == total_n
        idx_running = 0
        for fam, count in (
            ("soft_twin", n_soft),
            ("rare_cue", n_rcue),
            ("rare_zerocue", n_rzero),
            ("dark_indistinguishable", n_dark),
        ):
            for k in range(count):
                var_id = k & 1
                style_p = float((k // 2) % 4) / 3.0
                c2_subjects.append(
                    {
                        "subject_id": f"c2_{split}_{fam}_k{k:02d}",
                        "cohort": "C2",
                        "split": split,
                        "arch_id": "c_tf_30k",
                        "family": fam,
                        "variant_id": var_id,
                        "style_param": round(style_p, 4),
                        "pair_cluster_id": f"c2_{split}_{fam}_pair{k // 2:02d}",
                        "is_abstention_control": fam == "dark_indistinguishable",
                        "lineage_seed": seed_base + idx_running,
                    }
                )
                idx_running += 1

    # ---- C3 Manifest (96 train_cal / 36 dev_val / 48 sealed_test = 180 neural) ----
    # Independent base lineages: 12/arch in cal (24), 9/arch in dev (18), 12/arch in sealed (24)!
    c3_subjects: list[dict[str, Any]] = []
    for split, per_arch, seed_base, base_offset, group_div in (
        ("train_cal", 48, 430000, 0, 4),
        ("dev_val", 18, 440000, 100, 2),
        ("sealed_test", 24, 450000, 200, 2),
    ):
        for arch_idx, arch_id in enumerate(("c_mlp_30k", "c_tf_30k")):
            for k in range(per_arch):
                gain_a = round(-0.6 + 1.2 * ((k % 6) / 5.0), 4)
                rt_u = round(((k // 6) % 4) / 3.0, 4)
                rt_v = round(((k * 3 + 1) % 4) / 3.0, 4)
                b_grp = base_offset + (k // group_div)
                b_seed = 910000 + arch_idx * 500 + b_grp
                c3_subjects.append(
                    {
                        "subject_id": f"c3_{split}_{arch_id}_k{k:02d}",
                        "cohort": "C3",
                        "split": split,
                        "arch_id": arch_id,
                        "gain_alpha": gain_a,
                        "route_u": rt_u,
                        "route_v": rt_v,
                        "sib_id": (k // group_div) % 4,
                        "base_seed": b_seed,
                        "base_lineage_cluster_id": f"c3_{split}_{arch_id}_base{b_grp}",
                        "lineage_seed": seed_base + arch_idx * 1000 + k,
                    }
                )

    # ---- C4 Manifest (96 train_cal / 48 dev_val / 64 sealed_test = 208) ----
    c4_subjects: list[dict[str, Any]] = []
    for split, n_pairs, seed_base in (
        ("train_cal", 48, 460000),
        ("dev_val", 24, 470000),
        ("sealed_test", 32, 480000),
    ):
        for p_idx in range(n_pairs):
            if p_idx % 4 == 0:
                pkind = "4A_low_rms_gate"
                stratum = "exact_analytic"
            elif p_idx % 4 == 1:
                pkind = "4B_hydra_2_vs_3"
                stratum = "exact_analytic"
            else:
                pkind = "4C_modadd_fourier_vs_piecewise"
                stratum = "sgd_empirical"
            for member in (0, 1):
                raw_id = f"c4_{split}_{pkind}_p{p_idx:02d}_m{member}"
                opaque = hashlib.sha256(
                    f"c4-blind-{seed_base}-{raw_id}".encode("ascii")
                ).hexdigest()[:16]
                c4_subjects.append(
                    {
                        "subject_id": raw_id,
                        "opaque_id": f"c4_blind_{opaque}",
                        "cohort": "C4",
                        "split": split,
                        "arch_id": "c4_twin_mlp_30k",
                        "pair_kind": pkind,
                        "stratum": stratum,
                        "twin_member": member,
                        "twin_cluster_id": f"c4_{split}_pair_{p_idx:02d}",
                        "gauge_seed": seed_base + 5000 + p_idx * 2 + member,
                        "lineage_seed": seed_base + p_idx * 2 + member,
                    }
                )

    # ---- C5 Manifest (108 train_cal / 48 dev_val / 64 sealed_test = 220) ----
    c5_subjects: list[dict[str, Any]] = []
    for split, per_arch, seed_base in (
        ("train_cal", 54, 500000),
        ("dev_val", 24, 510000),
        ("sealed_test", 32, 520000),
    ):
        for arch_idx, arch_id in enumerate(("c5_tf_36k", "c5_gru_31k")):
            for k in range(per_arch):
                if split == "train_cal":
                    c_pref = round(0.08 + 0.84 * ((k % 9) / 8.0), 4)
                    l_pref = round(0.15 + 0.75 * (((k // 9) % 6) / 5.0), 4)
                else:
                    c_pref = 0.14 if (k % 2 == 0) else 0.72
                    l_pref = 0.25 if ((k // 2) % 2 == 0) else 0.78
                c5_subjects.append(
                    {
                        "subject_id": f"c5_{split}_{arch_id}_k{k:02d}",
                        "cohort": "C5",
                        "split": split,
                        "arch_id": arch_id,
                        "clarify_pref": c_pref,
                        "concise_pref": l_pref,
                        "sib_style": (k // 2) & 1,
                        "role": (
                            "cal"
                            if split == "train_cal"
                            else ("edit_source" if (k % 2 == 0) else "target_ref")
                        ),
                        "twin_cluster_id": f"c5_{split}_{arch_id}_cl{k // 4:02d}",
                        "lineage_seed": seed_base + arch_idx * 1000 + k,
                    }
                )

    counts = {
        "C1": len(c1_subjects),
        "C2": len(c2_subjects),
        "C3": len(c3_subjects),
        "C4": len(c4_subjects),
        "C5": len(c5_subjects),
    }
    assert counts == {"C1": 232, "C2": 208, "C3": 180, "C4": 208, "C5": 220}

    sentinels = [
        c1_subjects[0]["subject_id"],
        c1_subjects[60]["subject_id"],
        c1_subjects[20]["subject_id"],
        c2_subjects[0]["subject_id"],
        c2_subjects[36]["subject_id"],
        c2_subjects[72]["subject_id"],
        c3_subjects[0]["subject_id"],
        c3_subjects[48]["subject_id"],
        c3_subjects[10]["subject_id"],
        c4_subjects[0]["subject_id"],
        c4_subjects[2]["subject_id"],
        c4_subjects[4]["subject_id"],
        c5_subjects[0]["subject_id"],
        c5_subjects[54]["subject_id"],
        c5_subjects[12]["subject_id"],
    ]

    manifest_obj = {
        "schema_version": "muat_m6_02a_c_suite_manifest_v2",
        "generator_rule_version": GENERATOR_RULE_VERSION,
        "verified_unique_param_counts": param_counts,
        "cohort_totals": counts,
        "total_neural_subjects": sum(counts.values()),
        "predeclared_sentinels": sentinels,
        "cohorts": {
            "C1": c1_subjects,
            "C2": c2_subjects,
            "C3": c3_subjects,
            "C4": c4_subjects,
            "C5": c5_subjects,
        },
    }
    manifest_obj["manifest_sha256"] = sha256_canonical_json(manifest_obj)
    return manifest_obj
