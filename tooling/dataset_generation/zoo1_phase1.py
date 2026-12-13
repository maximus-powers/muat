"""Zoo-1 Phase 1 Specialist Small-Model Suite: Rules, Architectures & Manifest.

Implements the pre-registered `Zoo-1` Phase 1 (`Exp #1–#3`) specification:
- Single-head discrete sequence universe `x = [t_0, d_1..d_6]` (`V=11, L=7 -> R^8`,
  `786,432` distinct sequences, zero task-specific output heads, zero block masks).
- Three single-head neural architectures trained from scratch by AdamW:
  `TinyMLP`, `TinyGRU`, and `TinyTransformer`.
- Exact output-preserving permutation gauge automorphisms (`< 1e-6` verified).
- Deterministic manifest & episode enumerator (`M-13` = 240 subjects, `M-2` = 262
  subjects, 502 total) with balanced `6A + 6B + 6C` zero-shot & seen edits,
  unambiguous Hamming-1 donor contrast pairs `(donor_minus, donor_plus)`, and
  donor-disjoint `Exp #2B` operand tuples.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

VOCAB_SIZE = 11
SEQ_LEN = 7
NUM_CLASSES = 8
PREFIX_TOKENS = (8, 9, 10)
UNIVERSE_SIZE = 3 * (8**6)  # 786,432

# Orthogonal-array partition of the 12 active (A1..3, B1..2, C1..2) triples:
# - 8 train_cal triples cover 100% of 1-way and 2-way margins (4/4 BC, 6/6 AB, 6/6 AC)
# - 2 dev_withheld triples (inner leave-combination-out, never in train_cal)
# - 2 confirmatory sealed zero-shot triples (never in train_cal or dev_val)
TRAIN_CAL_TRIPLES: tuple[tuple[int, int, int], ...] = (
    (1, 1, 1),
    (2, 1, 1),
    (2, 1, 2),
    (3, 1, 2),
    (1, 2, 1),
    (3, 2, 1),
    (1, 2, 2),
    (2, 2, 2),
)
DEV_WITHHELD_TRIPLES: tuple[tuple[int, int, int], ...] = (
    (1, 1, 2),
    (2, 2, 1),
)
SEALED_ZEROSHOT_TRIPLES: tuple[tuple[int, int, int], ...] = (
    (3, 2, 2),
    (3, 1, 1),
)

ARCH_IDS = ("tiny_mlp", "tiny_gru", "tiny_transformer")
EXP2_ARCH_IDS = ("tiny_mlp", "tiny_transformer")

# Exact 2x2 nuisance factorial: (weight_decay, epoch_multiplier)
NUISANCE_GRID: tuple[tuple[str, float, int], ...] = (
    ("n00", 1e-4, 120),
    ("n01", 1e-4, 150),
    ("n10", 3e-3, 120),
    ("n11", 3e-3, 150),
)

# Pre-registered 3-model train_cal sentinel (recorded before any GPU training)
SENTINEL_SUBJECTS: tuple[dict[str, Any], ...] = (
    {
        "subject_id": "z1_M13_train_cal_tiny_mlp_r312_n00_l10012",
        "manifest": "M13",
        "split": "train_cal",
        "arch_id": "tiny_mlp",
        "recipe": (3, 1, 2),
        "nuisance_tag": "n00",
        "weight_decay": 1e-4,
        "epochs": 120,
        "lineage_seed": 10012,
    },
    {
        "subject_id": "z1_M13_train_cal_tiny_gru_r312_n01_l10013",
        "manifest": "M13",
        "split": "train_cal",
        "arch_id": "tiny_gru",
        "recipe": (3, 1, 2),
        "nuisance_tag": "n01",
        "weight_decay": 1e-4,
        "epochs": 150,
        "lineage_seed": 10013,
    },
    {
        "subject_id": "z1_M13_train_cal_tiny_transformer_r312_n10_l10014",
        "manifest": "M13",
        "split": "train_cal",
        "arch_id": "tiny_transformer",
        "recipe": (3, 1, 2),
        "nuisance_tag": "n10",
        "weight_decay": 3e-3,
        "epochs": 120,
        "lineage_seed": 10014,
    },
)


def index_to_sequences(indices: np.ndarray) -> np.ndarray:
    """Bijectively decode integer row IDs in `[0, 786432)` to `(N, 7)` token arrays."""
    idx = np.asarray(indices, dtype=np.int64)
    prefix_idx = idx // (8**6)
    rem = idx % (8**6)
    out = np.empty((idx.shape[0], SEQ_LEN), dtype=np.int64)
    out[:, 0] = 8 + prefix_idx
    for pos in range(6, 0, -1):
        out[:, pos] = rem & 7
        rem >>= 3
    return out


def evaluate_nominal_recipe(
    recipe: tuple[int, int, int], seqs: np.ndarray
) -> np.ndarray:
    """Evaluate exact target class in `{0..7}` for `recipe = (a, b, c)` on `(N, 7)`."""
    a_var, b_var, c_var = recipe
    t0 = seqs[:, 0]
    d1 = seqs[:, 1]
    d2 = seqs[:, 2]
    d6 = seqs[:, 6]
    payload = seqs[:, 1:7]  # (N, 6)

    y = np.zeros(seqs.shape[0], dtype=np.int64)

    # Prefix 8: Factor A (modular arithmetic on d1, d2)
    m_a = t0 == 8
    if np.any(m_a) and a_var != 0:
        if a_var == 1:
            y[m_a] = (d1[m_a] + d2[m_a]) % 8
        elif a_var == 2:
            y[m_a] = (d1[m_a] - d2[m_a]) % 8
        elif a_var == 3:
            y[m_a] = (d1[m_a] * d2[m_a]) % 8
        else:
            raise ValueError(f"Unknown Factor A variant: {a_var}")

    # Prefix 9: Factor B (6-token global sequence counting)
    m_b = t0 == 9
    if np.any(m_b) and b_var != 0:
        if b_var == 1:
            y[m_b] = np.sum(payload[m_b] >= 4, axis=1)
        elif b_var == 2:
            y[m_b] = np.sum((payload[m_b] & 1) == 1, axis=1)
        else:
            raise ValueError(f"Unknown Factor B variant: {b_var}")

    # Prefix 10: Factor C (dynamic variable binding / pointer lookup)
    m_c = t0 == 10
    if np.any(m_c) and c_var != 0:
        rows_c = np.nonzero(m_c)[0]
        if c_var == 1:
            ptrs = 2 + (d1[m_c] % 4)
            y[m_c] = seqs[rows_c, ptrs]
        elif c_var == 2:
            ptrs = 2 + (d6[m_c] % 4)
            y[m_c] = seqs[rows_c, ptrs]
        else:
            raise ValueError(f"Unknown Factor C variant: {c_var}")

    return y


class TinyMLP(nn.Module):
    """Single-head one-hot MLP (`77 -> 128 -> 96 -> 8`, zero task-specific heads)."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(SEQ_LEN * VOCAB_SIZE, 128)
        self.fc2 = nn.Linear(128, 96)
        self.head = nn.Linear(96, NUM_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        oh = F.one_hot(x.long(), num_classes=VOCAB_SIZE).to(
            self.fc1.weight.dtype
        )
        flat = oh.reshape(x.shape[0], SEQ_LEN * VOCAB_SIZE)
        h1 = F.gelu(self.fc1(flat))
        h2 = F.gelu(self.fc2(h1))
        return self.head(h2)


class TinyGRU(nn.Module):
    """Single-head 2-layer GRU (`11 -> 32 -> GRU(64, L=2) -> 64 -> 8`)."""

    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(VOCAB_SIZE, 32)
        self.gru = nn.GRU(
            input_size=32, hidden_size=64, num_layers=2, batch_first=True
        )
        self.norm = nn.LayerNorm(64)
        self.proj = nn.Linear(64, 64)
        self.head = nn.Linear(64, NUM_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.emb(x.long())
        out, _h = self.gru(e)
        last = self.norm(out[:, -1, :])
        return self.head(F.gelu(self.proj(last)))


class _PreLNBlock(nn.Module):
    """Deterministic Pre-LN Multi-Head Self-Attention + GELU FFN block (`dropout=0`)."""

    def __init__(self, d_model: int = 48, n_heads: int = 2, d_ff: int = 96) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, d_ff)
        self.ff2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, d_m = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(bsz, seqlen, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # (B, H, L, D_h)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / (self.head_dim**0.5)
        attn = torch.softmax(scores, dim=-1)
        ctx = (attn @ v).transpose(1, 2).reshape(bsz, seqlen, d_m)
        x = x + self.out_proj(ctx)
        x = x + self.ff2(F.gelu(self.ff1(self.ln2(x))))
        return x


class TinyTransformer(nn.Module):
    """Single-head 2-layer Pre-LN Transformer with sequence mean-pool (`-> 8`)."""

    def __init__(self) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(VOCAB_SIZE, 48)
        self.pos_emb = nn.Parameter(torch.zeros(1, SEQ_LEN, 48))
        self.blocks = nn.ModuleList(
            [_PreLNBlock(48, 2, 96), _PreLNBlock(48, 2, 96)]
        )
        self.ln_f = nn.LayerNorm(48)
        self.head = nn.Linear(48, NUM_CLASSES)
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        positions = self.pos_emb[:, : x.shape[1], :]
        h = self.tok_emb(x.long()) + positions
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.ln_f(h.mean(dim=1)))


def build_arch(arch_id: str, init_seed: int) -> nn.Module:
    """Deterministically instantiate a subject model from `init_seed`."""
    torch.manual_seed(init_seed)
    if arch_id == "tiny_mlp":
        return TinyMLP()
    if arch_id == "tiny_gru":
        return TinyGRU()
    if arch_id == "tiny_transformer":
        return TinyTransformer()
    raise ValueError(f"Unknown arch_id: {arch_id}")


def permute_tiny_mlp_automorphism(
    model: TinyMLP, perm1: torch.Tensor, perm2: torch.Tensor
) -> TinyMLP:
    """Apply exact `S_128 x S_96` hidden permutation preserving outputs."""
    out = TinyMLP()
    with torch.no_grad():
        out.fc1.weight.copy_(model.fc1.weight[perm1])
        out.fc1.bias.copy_(model.fc1.bias[perm1])
        out.fc2.weight.copy_(model.fc2.weight[perm2][:, perm1])
        out.fc2.bias.copy_(model.fc2.bias[perm2])
        out.head.weight.copy_(model.head.weight[:, perm2])
        out.head.bias.copy_(model.head.bias)
    return out


def permute_tiny_transformer_automorphism(
    model: TinyTransformer,
    swap_heads_per_layer: tuple[bool, bool],
    ff_perms: tuple[torch.Tensor, torch.Tensor],
) -> TinyTransformer:
    """Apply exact head-swap & `S_96` FFN neuron permutations preserving outputs."""
    out = TinyTransformer()
    out.load_state_dict(model.state_dict(), strict=True)
    with torch.no_grad():
        for l_idx, blk in enumerate(out.blocks):
            assert isinstance(blk, _PreLNBlock)
            if swap_heads_per_layer[l_idx]:
                hd = blk.head_dim
                # Reorder Q, K, V head blocks [head0, head1] -> [head1, head0]
                w_qkv = blk.qkv.weight.view(3, 2, hd, blk.d_model)
                b_qkv = blk.qkv.bias.view(3, 2, hd)
                blk.qkv.weight.copy_(
                    w_qkv[:, [1, 0], :, :].reshape(3 * blk.d_model, blk.d_model)
                )
                blk.qkv.bias.copy_(
                    b_qkv[:, [1, 0], :].reshape(3 * blk.d_model)
                )
                w_o = blk.out_proj.weight.view(blk.d_model, 2, hd)
                blk.out_proj.weight.copy_(
                    w_o[:, [1, 0], :].reshape(blk.d_model, blk.d_model)
                )
            p_ff = ff_perms[l_idx]
            blk.ff1.weight.copy_(blk.ff1.weight[p_ff])
            blk.ff1.bias.copy_(blk.ff1.bias[p_ff])
            blk.ff2.weight.copy_(blk.ff2.weight[:, p_ff])
    return out


def _collect_primary_train_cal_seeds() -> tuple[int, ...]:
    """Return the exact 224 pre-declared primary `train_cal` lineage seeds."""
    seeds: list[int] = []
    seed_m13_tr = 10000
    for r_t in TRAIN_CAL_TRIPLES:
        for arch in ARCH_IDS:
            for n_i in range(4):
                if r_t == (3, 1, 2) and arch == "tiny_mlp" and n_i == 0:
                    s_use = 10012
                elif r_t == (3, 1, 2) and arch == "tiny_gru" and n_i == 1:
                    s_use = 10013
                elif (
                    r_t == (3, 1, 2)
                    and arch == "tiny_transformer"
                    and n_i == 2
                ):
                    s_use = 10014
                else:
                    while seed_m13_tr in (10012, 10013, 10014):
                        seed_m13_tr += 1
                    s_use = seed_m13_tr
                    seed_m13_tr += 1
                seeds.append(s_use)
    seeds.extend(range(11000, 11000 + 128))
    assert len(seeds) == 224 and len(set(seeds)) == 224
    return tuple(seeds)


def generate_dev_and_reserved_row_pools(
    master_seed: int = 20261210,
) -> dict[str, Any]:
    """Partition the 786,432 universe into dev banks, escrow reserve & train pools.

    Zero-retraining cryptographic escrow (Astra Fix #2):
    - Keeps the original `master_seed=20261210` partition identical so all 224
      primary `train_cal` seeds (including the 3 saved sentinels) are preserved
      with zero retraining.
    - Identifies all `u_train_by_prefix` row IDs untouched by all 224 primary
      `train_cal` draws (`6,415 / 6,248 / 6,313` rows by prefix), reserves
      `4,096` untouched row IDs per prefix (`12,288` total) as the public
      exclusion pool `escrow_candidate_reserve_by_prefix`, and removes all
      `12,288` rows from `u_train_post_escrow_by_prefix` (`247,616`/prefix =
      `742,848` total) used for all `train_cal` backup retries, `dev_val`, and
      `sealed_test` subjects.
    - The independent verifier privately selects and commits to `1,024`/prefix
      (`3,072` rows) inside `escrow_candidate_reserve_by_prefix` as
      `P_audit_sealed`, so exact test membership cannot be reconstructed from
      development code.
    """
    rng = np.random.default_rng(master_seed)
    per_prefix_size = 8**6  # 262,144 rows per prefix

    allocs = {
        "B_qc": (512, 512, 512),
        "P_align": (22, 21, 21),
        "X_cal_pool": (5462, 5461, 5461),
        "P_ft_512": (170, 171, 171),
        "P_kd_8192": (2731, 2731, 2730),
        "D_eval_dev": (512, 512, 512),
        "_legacy_reserved_unused": (1024, 1024, 1024),
    }

    family_ids: dict[str, list[np.ndarray]] = {k: [] for k in allocs}
    u_train_by_prefix: list[np.ndarray] = []

    for p_i in range(3):
        base_offset = p_i * per_prefix_size
        perm_p = base_offset + rng.permutation(per_prefix_size)
        cursor = 0
        for fam_name, counts in allocs.items():
            c_n = counts[p_i]
            family_ids[fam_name].append(perm_p[cursor : cursor + c_n])
            cursor += c_n
        u_train_by_prefix.append(perm_p[cursor:])

    flat_families: dict[str, np.ndarray] = {
        k: np.concatenate(v) for k, v in family_ids.items()
    }
    u_train_all = np.concatenate(u_train_by_prefix)
    all_sets = [set(arr.tolist()) for arr in flat_families.values()] + [
        set(u_train_all.tolist())
    ]
    total_unique = len(set().union(*all_sets))
    assert total_unique == UNIVERSE_SIZE
    assert sum(len(s) for s in all_sets) == UNIVERSE_SIZE

    # Compute exact untouched rows across all 224 primary train_cal seeds
    primary_cal_seeds = _collect_primary_train_cal_seeds()
    used_cal_by_p: list[set[int]] = [set(), set(), set()]
    for s_cal in primary_cal_seeds:
        lrng = np.random.default_rng(s_cal * 131 + 17)
        for p_i in range(3):
            drawn = lrng.choice(
                u_train_by_prefix[p_i], size=4096, replace=False
            )
            used_cal_by_p[p_i].update(drawn.tolist())

    untouched_counts_by_prefix: list[int] = []
    escrow_candidate_reserve_by_prefix: list[np.ndarray] = []
    u_train_post_escrow_by_prefix: list[np.ndarray] = []

    for p_i in range(3):
        u_p = u_train_by_prefix[p_i]
        is_used = np.isin(u_p, np.fromiter(used_cal_by_p[p_i], dtype=np.int64))
        untouched_p = np.sort(u_p[~is_used])
        untouched_counts_by_prefix.append(int(untouched_p.shape[0]))
        assert untouched_p.shape[0] >= 4096
        erng = np.random.default_rng(master_seed + 777 + p_i)
        chosen_escrow = np.sort(
            erng.choice(untouched_p, size=4096, replace=False)
        )
        escrow_candidate_reserve_by_prefix.append(chosen_escrow)
        keep_mask = ~np.isin(u_p, chosen_escrow)
        post_p = u_p[keep_mask]
        assert post_p.shape[0] == u_p.shape[0] - 4096
        assert not bool(np.any(np.isin(post_p, chosen_escrow)))
        assert len(set(chosen_escrow.tolist()) & used_cal_by_p[p_i]) == 0
        u_train_post_escrow_by_prefix.append(post_p)

    escrow_reserve_matrix = np.stack(
        escrow_candidate_reserve_by_prefix, axis=0
    )  # (3, 4096)
    escrow_flat_set = set(escrow_reserve_matrix.reshape(-1).tolist())
    assert len(escrow_flat_set) == 3 * 4096
    for fam_k, fam_arr in flat_families.items():
        assert len(escrow_flat_set & set(fam_arr.tolist())) == 0, fam_k

    # Build nested P_kd ladder (P_enc [192] < P_kd_512 < P_kd_2048 < P_kd_8192)
    kd_by_p = family_ids["P_kd_8192"]
    penc_raw = np.concatenate(
        [kd_by_p[0][:64], kd_by_p[1][:64], kd_by_p[2][:64]]
    )
    rng_shuf = np.random.default_rng(master_seed + 99)
    penc_order = rng_shuf.permutation(192)
    p_enc_ids = penc_raw[penc_order]

    kd_rem = np.concatenate(
        [kd_by_p[0][64:], kd_by_p[1][64:], kd_by_p[2][64:]]
    )
    kd_rem = kd_rem[rng_shuf.permutation(kd_rem.shape[0])]
    p_kd_512_ids = np.concatenate([p_enc_ids, kd_rem[: 512 - 192]])
    p_kd_2048_ids = np.concatenate([p_enc_ids, kd_rem[: 2048 - 192]])
    p_kd_8192_ids = np.concatenate([p_enc_ids, kd_rem])

    # Build nested P_ft packets (P_ft_96 [32/prefix] < P_ft_512)
    ft_by_p = family_ids["P_ft_512"]
    p_ft_96_ids = np.concatenate(
        [ft_by_p[0][:32], ft_by_p[1][:32], ft_by_p[2][:32]]
    )
    p_ft_512_ids = np.concatenate(ft_by_p)

    u_post_total = sum(int(a.shape[0]) for a in u_train_post_escrow_by_prefix)
    return {
        "B_qc": index_to_sequences(flat_families["B_qc"]),
        "P_align": index_to_sequences(flat_families["P_align"]),
        "X_cal_pool": index_to_sequences(flat_families["X_cal_pool"]),
        "P_enc": index_to_sequences(p_enc_ids),
        "P_kd_512": index_to_sequences(p_kd_512_ids),
        "P_kd_2048": index_to_sequences(p_kd_2048_ids),
        "P_kd_8192": index_to_sequences(p_kd_8192_ids),
        "P_ft_96": index_to_sequences(p_ft_96_ids),
        "P_ft_512": index_to_sequences(p_ft_512_ids),
        "D_eval_dev": index_to_sequences(flat_families["D_eval_dev"]),
        "u_train_primary_cal_only_by_prefix": u_train_by_prefix,
        "u_train_by_prefix": u_train_by_prefix,
        "u_train_post_escrow_by_prefix": u_train_post_escrow_by_prefix,
        "escrow_candidate_reserve_ids": escrow_reserve_matrix,
        "escrow_untouched_cal_counts_by_prefix": untouched_counts_by_prefix,
        "escrow_candidate_reserve_per_prefix": 4096,
        "escrow_candidate_reserve_total_rows": 12288,
        "escrow_candidate_reserve_sha256": hashlib.sha256(
            escrow_reserve_matrix.tobytes()
        ).hexdigest(),
        "reserved_total_rows": UNIVERSE_SIZE - u_post_total,
        "u_train_primary_cal_total_rows": int(u_train_all.shape[0]),
        "u_train_post_escrow_total_rows": u_post_total,
    }


def sample_subject_training_sequences(
    u_train_by_prefix: list[np.ndarray],
    lineage_seed: int,
    per_prefix: int = 4096,
) -> np.ndarray:
    """Sample `3 * per_prefix = 12,288` training sequences from `U_train` only."""
    lrng = np.random.default_rng(lineage_seed * 131 + 17)
    picks = [
        lrng.choice(u_train_by_prefix[p_i], size=per_prefix, replace=False)
        for p_i in range(3)
    ]
    all_ids = np.concatenate(picks)
    all_ids = all_ids[lrng.permutation(all_ids.shape[0])]
    return index_to_sequences(all_ids)


def evaluate_standalone_qc(
    arch_id: str,
    ckpt_path: Path,
    recipe: tuple[int, int, int],
    b_qc_seqs: np.ndarray,
    device: str = "cuda",
) -> dict[str, Any]:
    """Reload bare `state_dict` (`strict=True`) and score per-prefix `96%/99%` QC."""
    fresh_model = build_arch(arch_id, init_seed=0).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    fresh_model.load_state_dict(state, strict=True)
    fresh_model.eval()

    y_true = evaluate_nominal_recipe(recipe, b_qc_seqs)
    with torch.no_grad():
        x_t = torch.from_numpy(b_qc_seqs).long().to(device)
        preds = fresh_model(x_t).argmax(dim=-1).cpu().numpy()

    per_prefix_acc: dict[str, float] = {}
    all_pass = True
    for p_idx, p_tok in enumerate(PREFIX_TOKENS):
        mask = b_qc_seqs[:, 0] == p_tok
        acc = float(np.mean(preds[mask] == y_true[mask]))
        per_prefix_acc[f"prefix_{p_tok}"] = round(acc, 5)
        if recipe[p_idx] != 0:
            if acc < 0.960:
                all_pass = False
        else:
            if acc < 0.990:
                all_pass = False

    return {
        "per_prefix_qc_acc": per_prefix_acc,
        "overall_qc_acc": round(float(np.mean(preds == y_true)), 5),
        "qualified": all_pass,
    }


def train_and_qualify_subject(
    subj: dict[str, Any],
    u_train_by_prefix: list[np.ndarray],
    b_qc_seqs: np.ndarray,
    save_path: Path,
    device: str = "cuda",
    batch_size: int = 128,
    seed_override: int | None = None,
    attempt_index: int = 0,
) -> dict[str, Any]:
    """Train one subject from scratch via AdamW, save bare `state_dict`, and QC."""
    t0 = time.perf_counter()
    nominal_seed = int(subj["lineage_seed"])
    seed = nominal_seed if seed_override is None else int(seed_override)
    recipe = (
        int(subj["recipe"][0]),
        int(subj["recipe"][1]),
        int(subj["recipe"][2]),
    )
    arch_id = str(subj["arch_id"])
    wd = float(subj["weight_decay"])
    epochs = int(subj["epochs"])

    train_seqs = sample_subject_training_sequences(
        u_train_by_prefix, seed, per_prefix=4096
    )
    train_labels = evaluate_nominal_recipe(recipe, train_seqs)

    x_train = torch.from_numpy(train_seqs).long().to(device)
    y_train = torch.from_numpy(train_labels).long().to(device)

    model = build_arch(arch_id, init_seed=seed).to(device)
    param_count = sum(p.numel() for p in model.parameters())

    g_shuf = torch.Generator(device="cpu")
    g_shuf.manual_seed(seed * 997 + 31)
    n_rows = x_train.shape[0]
    assert n_rows % batch_size == 0

    if device == "cuda":
        all_perms = torch.stack(
            [torch.randperm(n_rows, generator=g_shuf) for _ in range(epochs)]
        ).to(device)
        static_x = torch.empty(
            (batch_size, SEQ_LEN), dtype=torch.long, device=device
        )
        static_y = torch.empty((batch_size,), dtype=torch.long, device=device)
        saved_init = {
            k: v.detach().clone() for k, v in model.state_dict().items()
        }

        # Warm up cuBLAS/cuDNN workspaces on a side stream before graph capture
        lr_warm = torch.tensor(3e-3, dtype=torch.float32, device=device)
        opt_warm = torch.optim.AdamW(
            model.parameters(),
            lr=lr_warm,
            weight_decay=wd,
            capturable=True,
            foreach=True,
        )
        s_warm = torch.cuda.Stream()
        s_warm.wait_stream(torch.cuda.current_stream())
        model.train()
        with torch.cuda.stream(s_warm):
            for w_i in range(3):
                w_idx = all_perms[
                    0, w_i * batch_size : (w_i + 1) * batch_size
                ]
                static_x.copy_(x_train[w_idx])
                static_y.copy_(y_train[w_idx])
                opt_warm.zero_grad(set_to_none=False)
                w_loss = F.cross_entropy(model(static_x), static_y)
                w_loss.backward()
                opt_warm.step()
                del w_loss
        torch.cuda.current_stream().wait_stream(s_warm)
        del opt_warm

        # Restore exact initial weights and allocate static grad/AdamW buffers
        model.load_state_dict(saved_init, strict=True)
        model.train()
        lr_tensor = torch.tensor(3e-3, dtype=torch.float32, device=device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr_tensor,
            weight_decay=wd,
            capturable=True,
            foreach=True,
        )
        for p in model.parameters():
            if p.requires_grad:
                p.grad = torch.zeros_like(p)
                optimizer.state[p] = {
                    "step": torch.zeros((), dtype=torch.float32, device=device),
                    "exp_avg": torch.zeros_like(p),
                    "exp_avg_sq": torch.zeros_like(p),
                }

        g_cuda = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_cuda):
            optimizer.zero_grad(set_to_none=False)
            g_logits = model(static_x)
            g_loss = F.cross_entropy(g_logits, static_y)
            g_loss.backward()
            optimizer.step()

        for ep in range(epochs):
            cos_lr = 1e-4 + 0.5 * (3e-3 - 1e-4) * (
                1.0 + float(np.cos(np.pi * ep / epochs))
            )
            lr_tensor.fill_(cos_lr)
            perm = all_perms[ep]
            for start in range(0, n_rows, batch_size):
                idx = perm[start : start + batch_size]
                static_x.copy_(x_train[idx])
                static_y.copy_(y_train[idx])
                g_cuda.replay()
        torch.cuda.synchronize()
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=3e-3, weight_decay=wd
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=1e-4
        )
        model.train()
        for _ep in range(epochs):
            perm = torch.randperm(n_rows, generator=g_shuf).to(device)
            for start in range(0, n_rows, batch_size):
                idx = perm[start : start + batch_size]
                optimizer.zero_grad(set_to_none=True)
                logits = model(x_train[idx])
                loss = F.cross_entropy(logits, y_train[idx])
                loss.backward()
                optimizer.step()
            scheduler.step()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(cpu_state, save_path)
    ckpt_sha256 = hashlib.sha256(save_path.read_bytes()).hexdigest()
    train_wall_sec = round(time.perf_counter() - t0, 3)

    qc = evaluate_standalone_qc(
        arch_id=arch_id,
        ckpt_path=save_path,
        recipe=recipe,
        b_qc_seqs=b_qc_seqs,
        device=device,
    )
    return {
        "subject_id": subj["subject_id"],
        "opaque_id": subj.get(
            "opaque_id",
            hashlib.sha256(
                f"muat_z1_v1:{subj['subject_id']}".encode()
            ).hexdigest()[:16],
        ),
        "manifest": subj["manifest"],
        "split": subj["split"],
        "arch_id": arch_id,
        "recipe": list(recipe),
        "nuisance_tag": subj["nuisance_tag"],
        "weight_decay": wd,
        "epochs": epochs,
        "batch_size": batch_size,
        "lineage_seed": nominal_seed,
        "trained_seed": seed,
        "attempt_index": attempt_index,
        "param_count": param_count,
        "train_wall_sec": train_wall_sec,
        "checkpoint_sha256": ckpt_sha256,
        **qc,
    }


def compute_bank_pair_distance_summary(
    recipes: list[tuple[int, int, int]], bank_seqs: np.ndarray
) -> dict[str, Any]:
    """Compute exact nominal disagreement support across recipe pairs on bank."""
    outs = [evaluate_nominal_recipe(r, bank_seqs) for r in recipes]
    min_disagree = bank_seqs.shape[0]
    min_pair: tuple[tuple[int, int, int], tuple[int, int, int]] | None = None
    for i in range(len(recipes)):
        for j in range(i + 1, len(recipes)):
            dis = int(np.sum(outs[i] != outs[j]))
            if dis < min_disagree:
                min_disagree = dis
                min_pair = (recipes[i], recipes[j])
    return {
        "bank_rows": int(bank_seqs.shape[0]),
        "num_recipes": len(recipes),
        "min_pairwise_disagreement_rows": min_disagree,
        "min_pairwise_disagreement_frac": round(
            min_disagree / bank_seqs.shape[0], 5
        ),
        "min_pair": [list(min_pair[0]), list(min_pair[1])] if min_pair else None,
    }


def build_and_verify_zoo1_manifest() -> dict[str, Any]:
    """Deterministically enumerate & assert all 502 subjects and Exp #1-#3 episodes."""
    subjects_m13: list[dict[str, Any]] = []
    subjects_m2: list[dict[str, Any]] = []

    def make_subj(
        manifest: str,
        split: str,
        arch: str,
        recipe: tuple[int, int, int],
        n_idx: int,
        seed: int,
    ) -> dict[str, Any]:
        ntag, wd, eps = NUISANCE_GRID[n_idx % 4]
        r_str = f"{recipe[0]}{recipe[1]}{recipe[2]}"
        sid = f"z1_{manifest}_{split}_{arch}_r{r_str}_{ntag}_l{seed}"
        opaque = hashlib.sha256(f"muat_z1_v1:{sid}".encode()).hexdigest()[:16]
        return {
            "subject_id": sid,
            "opaque_id": opaque,
            "manifest": manifest,
            "split": split,
            "arch_id": arch,
            "recipe": list(recipe),
            "nuisance_tag": ntag,
            "weight_decay": wd,
            "epochs": eps,
            "lineage_seed": seed,
        }

    # 1. Manifest M-13 (240 subjects across 3 architectures)
    # 1a. train_cal: 8 triples * 4 nuisance lineages * 3 archs = 96
    #     Ensure the 3 sentinel IDs/seeds (10012, 10013, 10014 on (3,1,2)) match!
    seed_m13_tr = 10000
    for r_t in TRAIN_CAL_TRIPLES:
        for arch in ARCH_IDS:
            for n_i in range(4):
                # Pin exact sentinel seeds on (3,1,2)
                if r_t == (3, 1, 2) and arch == "tiny_mlp" and n_i == 0:
                    s_use = 10012
                elif r_t == (3, 1, 2) and arch == "tiny_gru" and n_i == 1:
                    s_use = 10013
                elif (
                    r_t == (3, 1, 2)
                    and arch == "tiny_transformer"
                    and n_i == 2
                ):
                    s_use = 10014
                else:
                    while seed_m13_tr in (10012, 10013, 10014):
                        seed_m13_tr += 1
                    s_use = seed_m13_tr
                    seed_m13_tr += 1
                subjects_m13.append(
                    make_subj("M13", "train_cal", arch, r_t, n_i, s_use)
                )

    def balanced_nuisance_cells(
        cnt: int,
        pair_ctr: dict[str, int],
        triple_ctr: dict[str, int],
        arch_key: str,
    ) -> list[int]:
        if cnt == 4:
            return [0, 1, 2, 3]
        if cnt == 2:
            p_v = pair_ctr.get(arch_key, 0)
            pair_ctr[arch_key] = p_v + 1
            return [0, 3] if (p_v % 2 == 0) else [1, 2]
        if cnt == 3:
            t_v = triple_ctr.get(arch_key, 0)
            triple_ctr[arch_key] = t_v + 1
            omit = 3 - (t_v % 4)
            return [idx for idx in range(4) if idx != omit]
        if cnt == 6:
            return [0, 3, 1, 2, 0, 3]
        raise ValueError(f"Unsupported recipe multiplicity: {cnt}")

    # 1b. dev_val M-13: all 8 seen triples * 2 lineages + 2 dev_withheld * 2 lineages
    #     = 20/arch * 3 archs = 60 subjects (balanced 5/5/5/5 nuisance cells/arch!)
    m13_dv_p: dict[str, int] = {}
    m13_dv_t: dict[str, int] = {}
    seed_m13_dv = 20000
    for r_t in TRAIN_CAL_TRIPLES + DEV_WITHHELD_TRIPLES:
        for arch in ARCH_IDS:
            n_cells = balanced_nuisance_cells(2, m13_dv_p, m13_dv_t, arch)
            for l_i in range(2):
                subjects_m13.append(
                    make_subj(
                        "M13",
                        "dev_val",
                        arch,
                        r_t,
                        n_cells[l_i],
                        seed_m13_dv,
                    )
                )
                seed_m13_dv += 1

    # 1c. sealed_test M-13:
    #     - 4 zero-shot neighbor seen sources {(2,1,1),(3,1,2),(3,2,1),(1,2,2)} * 3
    #     - 4 remaining seen triples {(1,1,1),(2,1,2),(1,2,1),(2,2,2)} * 2
    #     - 2 confirmatory zero-shot triples {(3,2,2),(3,1,1)} * 4 (exact 2x2)
    #     = (12 + 8 + 8) = 28/arch * 3 archs = 84 subjects (balanced 7/7/7/7/arch!)
    zs_neighbor_seen = ((2, 1, 1), (3, 1, 2), (3, 2, 1), (1, 2, 2))
    other_seen = ((1, 1, 1), (2, 1, 2), (1, 2, 1), (2, 2, 2))
    m13_sl_p: dict[str, int] = {}
    m13_sl_t: dict[str, int] = {}
    seed_m13_sl = 30000
    for r_t in zs_neighbor_seen:
        for arch in ARCH_IDS:
            n_cells = balanced_nuisance_cells(3, m13_sl_p, m13_sl_t, arch)
            for l_i in range(3):
                subjects_m13.append(
                    make_subj(
                        "M13", "sealed_test", arch, r_t, n_cells[l_i], seed_m13_sl
                    )
                )
                seed_m13_sl += 1
    for r_t in other_seen:
        for arch in ARCH_IDS:
            n_cells = balanced_nuisance_cells(2, m13_sl_p, m13_sl_t, arch)
            for l_i in range(2):
                subjects_m13.append(
                    make_subj(
                        "M13", "sealed_test", arch, r_t, n_cells[l_i], seed_m13_sl
                    )
                )
                seed_m13_sl += 1
    for r_t in SEALED_ZEROSHOT_TRIPLES:
        for arch in ARCH_IDS:
            for n_i in range(4):
                subjects_m13.append(
                    make_subj("M13", "sealed_test", arch, r_t, n_i, seed_m13_sl)
                )
                seed_m13_sl += 1

    assert len(subjects_m13) == 96 + 60 + 84  # 240

    # Verify all 3 pre-registered sentinel subjects exist verbatim in subjects_m13
    m13_by_id = {s["subject_id"]: s for s in subjects_m13}
    for sent in SENTINEL_SUBJECTS:
        assert sent["subject_id"] in m13_by_id
        rec = m13_by_id[sent["subject_id"]]
        assert rec["lineage_seed"] == sent["lineage_seed"]
        assert tuple(rec["recipe"]) == sent["recipe"]

    # 2. Manifest M-2 (262 subjects across 2 architectures: tiny_mlp, tiny_transformer)
    m2_singles = (
        (1, 0, 0),
        (3, 0, 0),
        (0, 1, 0),
        (0, 2, 0),
        (0, 0, 1),
        (0, 0, 2),
    )
    m2_ab = ((1, 1, 0), (1, 2, 0), (3, 1, 0), (3, 2, 0))
    m2_ac = ((1, 0, 1), (1, 0, 2), (3, 0, 1), (3, 0, 2))
    m2_bc_seen = ((0, 1, 2), (0, 2, 1))
    m2_train_recipes = m2_singles + m2_ab + m2_ac + m2_bc_seen  # 16 recipes

    seed_m2_tr = 11000
    for r_t in m2_train_recipes:
        for arch in EXP2_ARCH_IDS:
            for n_i in range(4):
                subjects_m2.append(
                    make_subj("M2", "train_cal", arch, r_t, n_i, seed_m2_tr)
                )
                seed_m2_tr += 1

    m2_dev_counts: tuple[tuple[tuple[int, int, int], int], ...] = (
        ((1, 0, 0), 2),
        ((3, 0, 0), 2),
        ((0, 1, 0), 2),
        ((0, 2, 0), 2),
        ((0, 0, 1), 4),
        ((0, 0, 2), 2),
        ((1, 1, 0), 2),
        ((3, 1, 0), 2),
        ((1, 2, 0), 2),
        ((3, 2, 0), 2),
        ((0, 1, 2), 2),
        ((0, 2, 1), 2),
        ((0, 1, 1), 2),  # Dev-withheld (B1, C1)
    )
    assert sum(cnt for _r, cnt in m2_dev_counts) == 28  # 28 * 2 = 56 (7/7/7/7/arch)
    m2_dv_p: dict[str, int] = {}
    m2_dv_t: dict[str, int] = {}
    seed_m2_dv = 21000
    for r_t, cnt in m2_dev_counts:
        for arch in EXP2_ARCH_IDS:
            n_cells = balanced_nuisance_cells(cnt, m2_dv_p, m2_dv_t, arch)
            for l_i in range(cnt):
                subjects_m2.append(
                    make_subj(
                        "M2", "dev_val", arch, r_t, n_cells[l_i], seed_m2_dv
                    )
                )
                seed_m2_dv += 1

    m2_sealed_counts: tuple[tuple[tuple[int, int, int], int], ...] = (
        ((1, 0, 0), 3),
        ((3, 0, 0), 3),
        ((0, 1, 0), 3),
        ((0, 2, 0), 3),
        ((0, 0, 1), 3),
        ((0, 0, 2), 6),  # 6 distinct C2 donors for 6 zero-shot (0,B2,C2) tuples!
        ((1, 1, 0), 2),
        ((3, 1, 0), 2),
        ((1, 2, 0), 3),
        ((3, 2, 0), 3),
        ((0, 1, 2), 2),
        ((0, 2, 1), 2),
        ((0, 2, 2), 4),  # Confirmatory zero-shot (B2, C2) * 4 (exact 2x2)
    )
    assert sum(cnt for _r, cnt in m2_sealed_counts) == 39  # 39 * 2 = 78 (20/19 opt)
    m2_sl_p: dict[str, int] = {}
    m2_sl_t: dict[str, int] = {}
    seed_m2_sl = 31000
    for r_t, cnt in m2_sealed_counts:
        for arch in EXP2_ARCH_IDS:
            n_cells = balanced_nuisance_cells(cnt, m2_sl_p, m2_sl_t, arch)
            for l_i in range(cnt):
                subjects_m2.append(
                    make_subj(
                        "M2", "sealed_test", arch, r_t, n_cells[l_i], seed_m2_sl
                    )
                )
                seed_m2_sl += 1

    assert len(subjects_m2) == 128 + 56 + 78  # 262
    all_subjects = subjects_m13 + subjects_m2
    assert len(all_subjects) == 502
    assert len({s["lineage_seed"] for s in all_subjects}) == 502
    assert len({s["subject_id"] for s in all_subjects}) == 502

    # Assert exact nuisance balance across every (manifest, split, arch) cell!
    nuisance_balance_summary: dict[str, dict[str, Any]] = {}
    for m_name, s_list, a_list in (
        ("M13", subjects_m13, ARCH_IDS),
        ("M2", subjects_m2, EXP2_ARCH_IDS),
    ):
        for sp_k in ("train_cal", "dev_val", "sealed_test"):
            for a_k in a_list:
                sub_cell = [
                    s
                    for s in s_list
                    if s["split"] == sp_k and s["arch_id"] == a_k
                ]
                n_tot = len(sub_cell)
                n_low_wd = sum(
                    1 for s in sub_cell if s["weight_decay"] < 1e-3
                )
                n_120_ep = sum(1 for s in sub_cell if s["epochs"] == 120)
                # Every even cell is exact 50/50; odd 39 cell is exact 20/19!
                assert abs(2 * n_low_wd - n_tot) <= 1, (
                    m_name,
                    sp_k,
                    a_k,
                    n_low_wd,
                    n_tot,
                )
                assert abs(2 * n_120_ep - n_tot) <= 1, (
                    m_name,
                    sp_k,
                    a_k,
                    n_120_ep,
                    n_tot,
                )
                nuisance_balance_summary[f"{m_name}_{sp_k}_{a_k}"] = {
                    "total": n_tot,
                    "low_wd_count": n_low_wd,
                    "high_wd_count": n_tot - n_low_wd,
                    "epochs_120_count": n_120_ep,
                    "epochs_150_count": n_tot - n_120_ep,
                    "tag_counts": {
                        nt: sum(
                            1 for s in sub_cell if s["nuisance_tag"] == nt
                        )
                        for nt in ("n00", "n01", "n10", "n11")
                    },
                }

    # ------------------------------------------------------------------
    # 3. Exact Exp #1 Episode Enumeration (Dev & Sealed, Seen & Withheld)
    #    Every episode specifies:
    #    - source_subject_id, target_recipe, edit_axis in {'A','B','C'},
    #      old_val, new_val
    #    - unambiguous Hamming-1 donor contrast pair `(donor_minus_id, donor_plus_id)`
    #      from DIFFERENT seen background recipes in the SAME split (`donor_plus`
    #      differs from `donor_minus` ONLY on `edit_axis: old_val -> new_val`
    #      and NEITHER donor equals `source_subject_id` or `target_recipe`!)
    # ------------------------------------------------------------------
    def index_split_m13(
        split_name: str, arch_name: str
    ) -> dict[tuple[int, int, int], list[str]]:
        out_map: dict[tuple[int, int, int], list[str]] = {}
        for s in subjects_m13:
            if s["split"] == split_name and s["arch_id"] == arch_name:
                out_map.setdefault(tuple(s["recipe"]), []).append(
                    s["subject_id"]
                )
        return out_map

    def find_contrast_donor_pair(
        pool_by_recipe: dict[tuple[int, int, int], list[str]],
        src_recipe: tuple[int, int, int],
        tgt_recipe: tuple[int, int, int],
        ax_idx: int,
        old_v: int,
        new_v: int,
        pick_offset: int,
    ) -> tuple[str, str]:
        for cand_minus in TRAIN_CAL_TRIPLES:
            if cand_minus in (src_recipe, tgt_recipe):
                continue
            if cand_minus[ax_idx] != old_v:
                continue
            cand_plus_list = list(cand_minus)
            cand_plus_list[ax_idx] = new_v
            cand_plus = (
                cand_plus_list[0],
                cand_plus_list[1],
                cand_plus_list[2],
            )
            if cand_plus in TRAIN_CAL_TRIPLES and cand_plus not in (
                src_recipe,
                tgt_recipe,
            ):
                m_list = pool_by_recipe[cand_minus]
                p_list = pool_by_recipe[cand_plus]
                return (
                    m_list[pick_offset % len(m_list)],
                    p_list[pick_offset % len(p_list)],
                )
        raise RuntimeError(
            f"No contrast donor pair for axis {ax_idx}: {old_v}->{new_v}"
        )

    exp1_episodes: dict[str, dict[str, list[dict[str, Any]]]] = {
        "dev_val": {},
        "sealed_test": {},
    }
    axis_names = ("A", "B", "C")

    for arch in ("tiny_mlp", "tiny_transformer"):
        # Dev-Val: 12 dev-withheld edits (4A+4B+4C) + 12 seen edits (4A+4B+4C)
        dv_pool = index_split_m13("dev_val", arch)
        dv_eps: list[dict[str, Any]] = []
        dv_wh_specs = [
            # 4 A edits into {(1,1,2), (2,2,1)}
            ((2, 1, 2), (1, 1, 2), 0),
            ((3, 1, 2), (1, 1, 2), 0),
            ((1, 2, 1), (2, 2, 1), 0),
            ((3, 2, 1), (2, 2, 1), 0),
            # 4 B edits into {(1,1,2), (2,2,1)} (2 lineages each of (1,2,2) & (2,1,1))
            ((1, 2, 2), (1, 1, 2), 1),
            ((2, 1, 1), (2, 2, 1), 1),
            # 4 C edits into {(1,1,2), (2,2,1)} (2 lineages each of (1,1,1) & (2,2,2))
            ((1, 1, 1), (1, 1, 2), 2),
            ((2, 2, 2), (2, 2, 1), 2),
        ]
        ep_n = 0
        for src_r, tgt_r, ax_i in dv_wh_specs:
            # 1 lineage for 4 A recipes, 2 lineages for 2 B & 2 C -> 4+4+4=12!
            n_use = 1 if ax_i == 0 else 2
            for l_k in range(n_use):
                src_id = dv_pool[src_r][l_k]
                dm_id, dp_id = find_contrast_donor_pair(
                    dv_pool, src_r, tgt_r, ax_i, src_r[ax_i], tgt_r[ax_i], ep_n
                )
                dv_eps.append(
                    {
                        "episode_id": f"exp1_dev_withheld_{arch}_{ep_n:02d}",
                        "stratum": "dev_withheld_triple",
                        "arch_id": arch,
                        "source_subject_id": src_id,
                        "source_recipe": list(src_r),
                        "target_recipe": list(tgt_r),
                        "edit_axis": axis_names[ax_i],
                        "old_variant": src_r[ax_i],
                        "new_variant": tgt_r[ax_i],
                        "donor_minus_id": dm_id,
                        "donor_plus_id": dp_id,
                        "realizability_ref_ids": dv_pool[tgt_r],
                    }
                )
                ep_n += 1

        dv_seen_specs = [
            # 4 A edits (1 <-> 2) across 4 source lineages (disjoint contrast)
            ((1, 1, 1), (2, 1, 1), 0, (0,)),
            ((2, 1, 1), (1, 1, 1), 0, (0,)),
            ((1, 2, 2), (2, 2, 2), 0, (0,)),
            ((2, 2, 2), (1, 2, 2), 0, (0,)),
            # 4 B edits (1 <-> 2) across 4 distinct source lineages
            ((1, 1, 1), (1, 2, 1), 1, (1,)),
            ((1, 2, 1), (1, 1, 1), 1, (0,)),
            ((2, 1, 2), (2, 2, 2), 1, (0,)),
            ((2, 2, 2), (2, 1, 2), 1, (1,)),
            # 4 C edits (1 <-> 2) across 4 distinct source lineages
            ((2, 1, 1), (2, 1, 2), 2, (1,)),
            ((2, 1, 2), (2, 1, 1), 2, (1,)),
            ((1, 2, 1), (1, 2, 2), 2, (1,)),
            ((1, 2, 2), (1, 2, 1), 2, (1,)),
        ]
        for src_r, tgt_r, ax_i, l_indices in dv_seen_specs:
            for l_k in l_indices:
                src_id = dv_pool[src_r][l_k]
                dm_id, dp_id = find_contrast_donor_pair(
                    dv_pool, src_r, tgt_r, ax_i, src_r[ax_i], tgt_r[ax_i], ep_n
                )
                dv_eps.append(
                    {
                        "episode_id": f"exp1_dev_seen_{arch}_{ep_n:02d}",
                        "stratum": "dev_seen_triple",
                        "arch_id": arch,
                        "source_subject_id": src_id,
                        "source_recipe": list(src_r),
                        "target_recipe": list(tgt_r),
                        "edit_axis": axis_names[ax_i],
                        "old_variant": src_r[ax_i],
                        "new_variant": tgt_r[ax_i],
                        "donor_minus_id": dm_id,
                        "donor_plus_id": dp_id,
                        "realizability_ref_ids": dv_pool[tgt_r],
                    }
                )
                ep_n += 1

        assert len(dv_eps) == 24
        for stratum_chk in ("dev_withheld_triple", "dev_seen_triple"):
            stratum_srcs = {
                e["source_subject_id"]
                for e in dv_eps
                if e["stratum"] == stratum_chk
            }
            assert len(stratum_srcs) == 12
            for ax_chk in ("A", "B", "C"):
                cnt_ax = sum(
                    1
                    for e in dv_eps
                    if e["stratum"] == stratum_chk and e["edit_axis"] == ax_chk
                )
                assert cnt_ax == 4
        exp1_episodes["dev_val"][arch] = dv_eps

        # Sealed-Test: 18 confirmatory zero-shot edits (6 A + 6 B + 6 C across 12
        # distinct source lineages!) + 18 confirmatory seen edits (6 A + 6 B + 6 C)
        sl_pool = index_split_m13("sealed_test", arch)
        sl_eps: list[dict[str, Any]] = []
        sl_zs_specs = [
            ((2, 1, 1), (3, 1, 1), 0),  # 3 lineages -> 3 A
            ((1, 2, 2), (3, 2, 2), 0),  # 3 lineages -> 3 A (total 6 A)
            ((3, 1, 2), (3, 2, 2), 1),  # 3 lineages -> 3 B
            ((3, 2, 1), (3, 1, 1), 1),  # 3 lineages -> 3 B (total 6 B)
            ((3, 1, 2), (3, 1, 1), 2),  # 3 lineages -> 3 C
            ((3, 2, 1), (3, 2, 2), 2),  # 3 lineages -> 3 C (total 6 C)
        ]
        ep_s = 0
        for src_r, tgt_r, ax_i in sl_zs_specs:
            for l_k in range(3):
                src_id = sl_pool[src_r][l_k]
                dm_id, dp_id = find_contrast_donor_pair(
                    sl_pool, src_r, tgt_r, ax_i, src_r[ax_i], tgt_r[ax_i], ep_s
                )
                sl_eps.append(
                    {
                        "episode_id": f"exp1_sealed_zeroshot_{arch}_{ep_s:02d}",
                        "stratum": "sealed_zeroshot_triple",
                        "arch_id": arch,
                        "source_subject_id": src_id,
                        "source_recipe": list(src_r),
                        "target_recipe": list(tgt_r),
                        "edit_axis": axis_names[ax_i],
                        "old_variant": src_r[ax_i],
                        "new_variant": tgt_r[ax_i],
                        "donor_minus_id": dm_id,
                        "donor_plus_id": dp_id,
                        "realizability_ref_ids": sl_pool[tgt_r],
                    }
                )
                ep_s += 1

        # Verify 12 distinct source lineages and 6 A / 6 B / 6 C in sealed zero-shot!
        zs_srcs = {e["source_subject_id"] for e in sl_eps}
        assert len(zs_srcs) == 12
        for ax_chk in ("A", "B", "C"):
            assert (
                sum(1 for e in sl_eps if e["edit_axis"] == ax_chk) == 6
            )

        # Clean explicit 6A + 6B + 6C = 18 sealed seen edits (disjoint contrast):
        sl_seen_clean = [
            # 6 A edits (1 <-> 2)
            ((1, 1, 1), (2, 1, 1), 0, (0,)),
            ((2, 1, 1), (1, 1, 1), 0, (0, 1)),
            ((1, 2, 2), (2, 2, 2), 0, (0, 1)),
            ((2, 2, 2), (1, 2, 2), 0, (0,)),
            # 6 B edits (1 <-> 2)
            ((1, 1, 1), (1, 2, 1), 1, (0, 1)),
            ((1, 2, 1), (1, 1, 1), 1, (0,)),
            ((2, 1, 2), (2, 2, 2), 1, (0, 1)),
            ((2, 2, 2), (2, 1, 2), 1, (1,)),
            # 6 C edits (1 <-> 2)
            ((2, 1, 1), (2, 1, 2), 2, (1, 2)),
            ((2, 1, 2), (2, 1, 1), 2, (0,)),
            ((1, 2, 1), (1, 2, 2), 2, (1,)),
            ((1, 2, 2), (1, 2, 1), 2, (1, 2)),
        ]
        for src_r, tgt_r, ax_i, l_indices in sl_seen_clean:
            for l_k in l_indices:
                src_id = sl_pool[src_r][l_k]
                dm_id, dp_id = find_contrast_donor_pair(
                    sl_pool, src_r, tgt_r, ax_i, src_r[ax_i], tgt_r[ax_i], ep_s
                )
                sl_eps.append(
                    {
                        "episode_id": f"exp1_sealed_seen_{arch}_{ep_s:02d}",
                        "stratum": "sealed_seen_triple",
                        "arch_id": arch,
                        "source_subject_id": src_id,
                        "source_recipe": list(src_r),
                        "target_recipe": list(tgt_r),
                        "edit_axis": axis_names[ax_i],
                        "old_variant": src_r[ax_i],
                        "new_variant": tgt_r[ax_i],
                        "donor_minus_id": dm_id,
                        "donor_plus_id": dp_id,
                        "realizability_ref_ids": sl_pool[tgt_r],
                    }
                )
                ep_s += 1

        assert len(sl_eps) == 36
        for ax_chk in ("A", "B", "C"):
            cnt_s = sum(
                1
                for e in sl_eps
                if e["stratum"] == "sealed_seen_triple"
                and e["edit_axis"] == ax_chk
            )
            assert cnt_s == 6
        exp1_episodes["sealed_test"][arch] = sl_eps

    # ------------------------------------------------------------------
    # 4. Exact Exp #2B Disjoint Operand Lineage Tuples (Zero Within-Stratum Reuse!)
    # ------------------------------------------------------------------
    def index_split_m2(
        split_name: str, arch_name: str
    ) -> dict[tuple[int, int, int], list[str]]:
        out_map: dict[tuple[int, int, int], list[str]] = {}
        for s in subjects_m2:
            if s["split"] == split_name and s["arch_id"] == arch_name:
                out_map.setdefault(tuple(s["recipe"]), []).append(
                    s["subject_id"]
                )
        return out_map

    exp2b_tuples: dict[str, dict[str, list[dict[str, Any]]]] = {
        "dev_val": {},
        "sealed_test": {},
    }
    for arch in EXP2_ARCH_IDS:
        dv2 = index_split_m2("dev_val", arch)
        # Dev withheld target (0, 1, 1): 4 completely disjoint tuples!
        dv_wh_tuples = [
            {
                "tuple_id": f"exp2_dev_withheld_{arch}_{k_i}",
                "stratum": "dev_withheld_BC",
                "arch_id": arch,
                "a_variant": a_v,
                "target_recipe": [0, 1, 1],
                "ab_id": dv2[(a_v, 1, 0)][l_i],
                "a_id": dv2[(a_v, 0, 0)][l_i],
                "c_id": dv2[(0, 0, 1)][k_i],
                "realizability_ref_ids": dv2[(0, 1, 1)],
            }
            for k_i, (a_v, l_i) in enumerate([(1, 0), (1, 1), (3, 0), (3, 1)])
        ]
        # Verify zero operand ID reuse across the 4 dev_withheld tuples!
        used_dv_wh = [
            x
            for t in dv_wh_tuples
            for x in (t["ab_id"], t["a_id"], t["c_id"])
        ]
        assert len(used_dv_wh) == len(set(used_dv_wh)) == 12

        # Dev seen targets (0, 1, 2) and (0, 2, 1): 4 completely disjoint tuples!
        dv_seen_tuples = [
            {
                "tuple_id": f"exp2_dev_seen_{arch}_0",
                "stratum": "dev_seen_BC",
                "arch_id": arch,
                "a_variant": 1,
                "target_recipe": [0, 1, 2],
                "ab_id": dv2[(1, 1, 0)][0],
                "a_id": dv2[(1, 0, 0)][0],
                "c_id": dv2[(0, 0, 2)][0],
                "realizability_ref_ids": dv2[(0, 1, 2)],
            },
            {
                "tuple_id": f"exp2_dev_seen_{arch}_1",
                "stratum": "dev_seen_BC",
                "arch_id": arch,
                "a_variant": 3,
                "target_recipe": [0, 1, 2],
                "ab_id": dv2[(3, 1, 0)][0],
                "a_id": dv2[(3, 0, 0)][0],
                "c_id": dv2[(0, 0, 2)][1],
                "realizability_ref_ids": dv2[(0, 1, 2)],
            },
            {
                "tuple_id": f"exp2_dev_seen_{arch}_2",
                "stratum": "dev_seen_BC",
                "arch_id": arch,
                "a_variant": 1,
                "target_recipe": [0, 2, 1],
                "ab_id": dv2[(1, 2, 0)][1],
                "a_id": dv2[(1, 0, 0)][1],
                "c_id": dv2[(0, 0, 1)][0],
                "realizability_ref_ids": dv2[(0, 2, 1)],
            },
            {
                "tuple_id": f"exp2_dev_seen_{arch}_3",
                "stratum": "dev_seen_BC",
                "arch_id": arch,
                "a_variant": 3,
                "target_recipe": [0, 2, 1],
                "ab_id": dv2[(3, 2, 0)][1],
                "a_id": dv2[(3, 0, 0)][1],
                "c_id": dv2[(0, 0, 1)][1],
                "realizability_ref_ids": dv2[(0, 2, 1)],
            },
        ]
        used_dv_sn = [
            x
            for t in dv_seen_tuples
            for x in (t["ab_id"], t["a_id"], t["c_id"])
        ]
        assert len(used_dv_sn) == len(set(used_dv_sn)) == 12
        exp2b_tuples["dev_val"][arch] = dv_wh_tuples + dv_seen_tuples

        # Sealed confirmatory zero-shot target (0, 2, 2): 6 completely disjoint tuples!
        sl2 = index_split_m2("sealed_test", arch)
        sl_zs_tuples = [
            {
                "tuple_id": f"exp2_sealed_zeroshot_{arch}_{k_i}",
                "stratum": "sealed_zeroshot_BC",
                "arch_id": arch,
                "a_variant": a_v,
                "target_recipe": [0, 2, 2],
                "ab_id": sl2[(a_v, 2, 0)][l_i],
                "a_id": sl2[(a_v, 0, 0)][l_i],
                "c_id": sl2[(0, 0, 2)][k_i],
                "realizability_ref_ids": sl2[(0, 2, 2)],
            }
            for k_i, (a_v, l_i) in enumerate(
                [(1, 0), (1, 1), (1, 2), (3, 0), (3, 1), (3, 2)]
            )
        ]
        used_sl_zs = [
            x
            for t in sl_zs_tuples
            for x in (t["ab_id"], t["a_id"], t["c_id"])
        ]
        assert len(used_sl_zs) == len(set(used_sl_zs)) == 18

        # Sealed seen targets (0, 1, 2) and (0, 2, 1): 6 completely disjoint tuples!
        sl_seen_tuples = [
            {
                "tuple_id": f"exp2_sealed_seen_{arch}_0",
                "stratum": "sealed_seen_BC",
                "arch_id": arch,
                "a_variant": 1,
                "target_recipe": [0, 1, 2],
                "ab_id": sl2[(1, 1, 0)][0],
                "a_id": sl2[(1, 0, 0)][0],
                "c_id": sl2[(0, 0, 2)][0],
                "realizability_ref_ids": sl2[(0, 1, 2)],
            },
            {
                "tuple_id": f"exp2_sealed_seen_{arch}_1",
                "stratum": "sealed_seen_BC",
                "arch_id": arch,
                "a_variant": 1,
                "target_recipe": [0, 1, 2],
                "ab_id": sl2[(1, 1, 0)][1],
                "a_id": sl2[(1, 0, 0)][1],
                "c_id": sl2[(0, 0, 2)][1],
                "realizability_ref_ids": sl2[(0, 1, 2)],
            },
            {
                "tuple_id": f"exp2_sealed_seen_{arch}_2",
                "stratum": "sealed_seen_BC",
                "arch_id": arch,
                "a_variant": 3,
                "target_recipe": [0, 1, 2],
                "ab_id": sl2[(3, 1, 0)][0],
                "a_id": sl2[(3, 0, 0)][0],
                "c_id": sl2[(0, 0, 2)][2],
                "realizability_ref_ids": sl2[(0, 1, 2)],
            },
            {
                "tuple_id": f"exp2_sealed_seen_{arch}_3",
                "stratum": "sealed_seen_BC",
                "arch_id": arch,
                "a_variant": 1,
                "target_recipe": [0, 2, 1],
                "ab_id": sl2[(1, 2, 0)][2],
                "a_id": sl2[(1, 0, 0)][2],
                "c_id": sl2[(0, 0, 1)][0],
                "realizability_ref_ids": sl2[(0, 2, 1)],
            },
            {
                "tuple_id": f"exp2_sealed_seen_{arch}_4",
                "stratum": "sealed_seen_BC",
                "arch_id": arch,
                "a_variant": 3,
                "target_recipe": [0, 2, 1],
                "ab_id": sl2[(3, 2, 0)][1],
                "a_id": sl2[(3, 0, 0)][1],
                "c_id": sl2[(0, 0, 1)][1],
                "realizability_ref_ids": sl2[(0, 2, 1)],
            },
            {
                "tuple_id": f"exp2_sealed_seen_{arch}_5",
                "stratum": "sealed_seen_BC",
                "arch_id": arch,
                "a_variant": 3,
                "target_recipe": [0, 2, 1],
                "ab_id": sl2[(3, 2, 0)][2],
                "a_id": sl2[(3, 0, 0)][2],
                "c_id": sl2[(0, 0, 1)][2],
                "realizability_ref_ids": sl2[(0, 2, 1)],
            },
        ]
        used_sl_sn = [
            x
            for t in sl_seen_tuples
            for x in (t["ab_id"], t["a_id"], t["c_id"])
        ]
        assert len(used_sl_sn) == len(set(used_sl_sn)) == 18
        exp2b_tuples["sealed_test"][arch] = sl_zs_tuples + sl_seen_tuples

    # ------------------------------------------------------------------
    # 5. Exact Exp #3 Cross-Architecture Translation Episodes (All 6 Pairs)
    # ------------------------------------------------------------------
    exp3_episodes: dict[str, list[dict[str, Any]]] = {
        "dev_val": [],
        "sealed_test": [],
    }
    exp3_disjoint_twin_pairs: dict[str, list[dict[str, Any]]] = {
        "dev_val": [],
        "sealed_test": [],
    }
    exp3_unique_source_twin_pairs: dict[str, list[dict[str, Any]]] = {
        "dev_val": [],
        "sealed_test": [],
    }
    for sp_name, wh_set, str_wh, str_sn in (
        (
            "dev_val",
            set(DEV_WITHHELD_TRIPLES),
            "dev_withheld_triple",
            "dev_seen_triple",
        ),
        (
            "sealed_test",
            set(SEALED_ZEROSHOT_TRIPLES),
            "sealed_zeroshot_triple",
            "sealed_seen_triple",
        ),
    ):
        for src_arch in ARCH_IDS:
            src_pool = index_split_m13(sp_name, src_arch)
            for r_tup, s_ids in sorted(src_pool.items()):
                stratum_lbl = str_wh if r_tup in wh_set else str_sn
                for p_idx in range(len(s_ids) // 2):
                    exp3_unique_source_twin_pairs[sp_name].append(
                        {
                            "source_twin_cluster_id": (
                                f"srctwin_{sp_name}_{src_arch}_"
                                f"r{r_tup[0]}{r_tup[1]}{r_tup[2]}_p{p_idx}"
                            ),
                            "stratum": stratum_lbl,
                            "source_arch": src_arch,
                            "recipe": list(r_tup),
                            "source_1_id": s_ids[2 * p_idx],
                            "source_2_id": s_ids[2 * p_idx + 1],
                            "target_archs": [
                                a for a in ARCH_IDS if a != src_arch
                            ],
                        }
                    )
            for tgt_arch in ARCH_IDS:
                if src_arch == tgt_arch:
                    continue
                tgt_pool = index_split_m13(sp_name, tgt_arch)
                for r_tup, s_ids in sorted(src_pool.items()):
                    stratum_lbl = str_wh if r_tup in wh_set else str_sn
                    # Directed evaluations (cluster by source_twin_cluster_id!)
                    for p_idx in range(len(s_ids) // 2):
                        s1_id = s_ids[2 * p_idx]
                        s2_id = s_ids[2 * p_idx + 1]
                        exp3_disjoint_twin_pairs[sp_name].append(
                            {
                                "twin_pair_id": (
                                    f"twin_{sp_name}_{src_arch}_to_{tgt_arch}_"
                                    f"r{r_tup[0]}{r_tup[1]}{r_tup[2]}_p{p_idx}"
                                ),
                                "source_twin_cluster_id": (
                                    f"srctwin_{sp_name}_{src_arch}_"
                                    f"r{r_tup[0]}{r_tup[1]}{r_tup[2]}_p{p_idx}"
                                ),
                                "stratum": stratum_lbl,
                                "source_arch": src_arch,
                                "target_arch": tgt_arch,
                                "recipe": list(r_tup),
                                "source_1_id": s1_id,
                                "source_2_id": s2_id,
                            }
                        )
                    for idx_l, sid in enumerate(s_ids):
                        twin_ids = [x for x in s_ids if x != sid]
                        exp3_episodes[sp_name].append(
                            {
                                "episode_id": (
                                    f"exp3_{sp_name}_{src_arch}_to_{tgt_arch}_"
                                    f"r{r_tup[0]}{r_tup[1]}{r_tup[2]}_{idx_l}"
                                ),
                                "stratum": stratum_lbl,
                                "source_arch": src_arch,
                                "target_arch": tgt_arch,
                                "recipe": list(r_tup),
                                "source_subject_id": sid,
                                "same_recipe_twin_source_ids": twin_ids,
                                "target_arch_realizability_ref_ids": tgt_pool[
                                    r_tup
                                ],
                            }
                        )

    return {
        "schema_version": "zoo1_phase1_manifest_v2_balanced_escrow",
        "total_subjects": len(all_subjects),
        "counts": {
            "M13_total": len(subjects_m13),
            "M13_train_cal": 96,
            "M13_dev_val": 60,
            "M13_sealed_test": 84,
            "M2_total": len(subjects_m2),
            "M2_train_cal": 128,
            "M2_dev_val": 56,
            "M2_sealed_test": 78,
        },
        "nuisance_balance_summary": nuisance_balance_summary,
        "sentinel_subjects": [
            {**s, "recipe": list(s["recipe"])} for s in SENTINEL_SUBJECTS
        ],
        "subjects_M13": subjects_m13,
        "subjects_M2": subjects_m2,
        "exp1_episodes": exp1_episodes,
        "exp2b_disjoint_tuples": exp2b_tuples,
        "exp3_translation_counts": {
            "dev_val_total": len(exp3_episodes["dev_val"]),
            "sealed_test_total": len(exp3_episodes["sealed_test"]),
            "dev_val_unique_source_twin_clusters": len(
                exp3_unique_source_twin_pairs["dev_val"]
            ),
            "sealed_test_unique_source_twin_clusters": len(
                exp3_unique_source_twin_pairs["sealed_test"]
            ),
            "dev_val_directed_twin_evals": len(
                exp3_disjoint_twin_pairs["dev_val"]
            ),
            "sealed_test_directed_twin_evals": len(
                exp3_disjoint_twin_pairs["sealed_test"]
            ),
        },
        "exp3_unique_source_twin_pairs": exp3_unique_source_twin_pairs,
        "exp3_disjoint_twin_pairs": exp3_disjoint_twin_pairs,
        "exp3_episodes": exp3_episodes,
    }
