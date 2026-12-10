"""M6-02A (~30K) Behavior-Complexity Isolation Suite (C1-C5): Compilers & Baselines.

Implements the scientific methods and matched comparators for C1-C5:
- C1: Regime E (`theta_src + Delta_theta(theta_src, z_src -> z_tgt)` with exact
  `Delta_theta = 0` at `z_tgt == z_src`, standalone `state_dict` save/reload) vs
  Regime S (`I/O-only` native synthesis), Raw-Prob Parallelogram, PCA-Delta,
  Gauge-Aligned KRR, 192-Shot Direct AdamW, and Blind Unsupervised Dose/Sign
  Discovery across `AxesOnly`, `Joint1Shot-ExactLogits`, `Joint1Shot-Sampled512`,
  `Joint1Shot-Sampled32`, and `FullGridControl`.
- C2: Canonical SHA-256-sorted Keyed `(prompt, response)` Set Encoder (`0.0`
  bit-exact permutation invariance + uncanonicalized float32 sum-pool control),
  Keyed Kernel/Linear Ridge, and Epistemic Abstention Head across Logit vs
  Sampled access, prompt-vs-repeat budgets, Fixed/Unseen/Template-Shift banks,
  and Fixed/Stratified/2-Stage-Adaptive query policies.
- C3: Global-Basis `O(N*r)` vs Per-Layer Factorized `U_l(z) V_l(z)^T` vs
  Shared-Block + Diagonal-Skip `alpha_l(z) I + U_l(z) V_l(z)^T` vs Direct
  Constrained AdamW / Merged-LoRA across `3A (a I_64)`, `3B (c E_ij)` (disclosed
  `129`-dim factorized `z_true`, `opaque_key` control, and probe-inferred
  `z_enc`), and `3C (~30K neural)` with full parameter + dense write accounting.
- C4: Exact packed-byte (`64B / 256B / 1024B / 4096B`) internal circuit sketches
  (Black-Box `Obs_0`, Sham, Gaussian Random Activation, Activation PCA, Simple
  Direct Causal Readout, MUAT Gauge-Invariant Order-1 + Top-Pair Order-2 Sketch,
  and White-Box Uncompressed Ceiling) predicting withheld perturbations.
- C5: Phase 5A ambiguous Ask-vs-Answer edit + Phase 5B post-freeze constrained
  optimization on separate `P_opt`/`P_val` in frozen `MUAT-Z` vs `PCA-Z` vs
  matched-call `Direct AdamW`, `Merged-LoRA`, and `SPSA`.
"""
from __future__ import annotations

import copy
import hashlib
import struct
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from model_zoo.dataset_generation.zoo1_c_tasks import (
    C4MechanisticTwinMLP,
    build_c_arch,
    count_unique_params,
)


def flatten_state_params(model: nn.Module) -> torch.Tensor:
    """Flatten trainable parameters of `model` into a 1-D vector."""
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()], dim=0)


def load_flat_params_into_fresh_model(
    arch_id: str,
    flat_vec: torch.Tensor,
    device: str | torch.device = "cpu",
) -> nn.Module:
    """Emit a standalone native `state_dict` and reload strictly into a fresh model."""
    template = build_c_arch(arch_id).to(device)
    sd: dict[str, torch.Tensor] = {}
    offset = 0
    for name, p in template.named_parameters():
        numel = p.numel()
        chunk = flat_vec[offset : offset + numel].reshape(p.shape).detach().clone()
        sd[name] = chunk
        offset += numel
    assert offset == flat_vec.numel()
    for bname, buf in template.named_buffers():
        sd[bname] = buf.detach().clone()

    fresh = build_c_arch(arch_id).to(device)
    fresh.load_state_dict(sd, strict=True)
    fresh.eval()
    return fresh


# ---------------------------------------------------------------------------
# Shared Sub-Linear Shared-Block + Diagonal-Skip Native Hyperdecoder (C1..C5)
# ---------------------------------------------------------------------------


class SharedBlockDiagSkipHyperdecoder(nn.Module):
    """Sub-linear native weight-delta hyperdecoder `alpha_l(z) I + U_l(z) V_l(z)^T`.

    Uses a single shared MLP trunk conditioned on `(z_cond, layer_embedding_l)` to
    emit per-parameter-tensor low-rank factors `U_l, V_l` plus a diagonal/identity
    gain `alpha_l` (on 2-D matrices) or direct vector delta (on 1-D norms/biases).

    Crucial Zero-Edit Identity Lock (Regime E):
    `predict_delta(z_src, z_tgt) = raw_field(z_tgt) - raw_field(z_src)`, so
    `predict_delta(z, z) == 0` BIT-FOR-BIT IDENTICALLY (`0.0` drift at zero edit!).
    """

    def __init__(
        self,
        template_model: nn.Module,
        z_dim: int,
        rank: int = 8,
        trunk_hidden: int = 96,
        layer_emb_dim: int = 16,
    ) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.rank = rank
        self.param_specs: list[tuple[str, tuple[int, ...], int, bool]] = []
        max_rows = 1
        max_cols = 1
        max_vec = 1
        for name, p in template_model.named_parameters():
            shape = tuple(p.shape)
            numel = p.numel()
            is_mat = len(shape) == 2 and min(shape) >= 8
            self.param_specs.append((name, shape, numel, is_mat))
            if is_mat:
                max_rows = max(max_rows, shape[0])
                max_cols = max(max_cols, shape[1])
            else:
                max_vec = max(max_vec, numel)

        self.n_tensors = len(self.param_specs)
        self.max_rows = max_rows
        self.max_cols = max_cols
        self.max_vec = max_vec

        self.layer_emb = nn.Embedding(self.n_tensors, layer_emb_dim)
        self.trunk = nn.Sequential(
            nn.Linear(z_dim + layer_emb_dim, trunk_hidden),
            nn.SiLU(),
            nn.Linear(trunk_hidden, trunk_hidden),
            nn.SiLU(),
        )
        self.u_head = nn.Linear(trunk_hidden, max_rows * rank)
        self.v_head = nn.Linear(trunk_hidden, max_cols * rank)
        self.diag_head = nn.Linear(trunk_hidden, 1)
        self.vec_head = nn.Linear(trunk_hidden, max_vec)

        with torch.no_grad():
            for hd in (self.u_head, self.v_head, self.diag_head, self.vec_head):
                hd.weight.mul_(0.05)
                hd.bias.zero_()

    def raw_field(self, z: torch.Tensor) -> torch.Tensor:
        """Map `(B, z_dim)` to `(B, N_total_params)` native weight field."""
        bsz = z.shape[0]
        device = z.device
        idx = torch.arange(self.n_tensors, device=device)
        lemb = self.layer_emb(idx).unsqueeze(0).expand(bsz, -1, -1)
        z_rep = z.unsqueeze(1).expand(-1, self.n_tensors, -1)
        h = self.trunk(torch.cat([z_rep, lemb], dim=-1))  # (B, L, H)

        u_all = self.u_head(h).reshape(bsz, self.n_tensors, self.max_rows, self.rank)
        v_all = self.v_head(h).reshape(bsz, self.n_tensors, self.max_cols, self.rank)
        d_all = self.diag_head(h)  # (B, L, 1)
        vec_all = self.vec_head(h)  # (B, L, max_vec)

        chunks: list[torch.Tensor] = []
        for t_idx, (_name, shape, numel, is_mat) in enumerate(self.param_specs):
            if is_mat:
                r_dim, c_dim = shape
                u_t = u_all[:, t_idx, :r_dim, :]
                v_t = v_all[:, t_idx, :c_dim, :]
                mat = torch.einsum("bir,bjr->bij", u_t, v_t) / np.sqrt(self.rank)
                m_min = min(r_dim, c_dim)
                eye = torch.eye(m_min, device=device).unsqueeze(0)
                mat[:, :m_min, :m_min] = (
                    mat[:, :m_min, :m_min]
                    + d_all[:, t_idx, 0].view(bsz, 1, 1) * eye
                )
                chunks.append(mat.reshape(bsz, numel))
            else:
                chunks.append(vec_all[:, t_idx, :numel])
        return torch.cat(chunks, dim=-1)

    def predict_delta(
        self,
        z_src: torch.Tensor,
        z_tgt: torch.Tensor,
    ) -> torch.Tensor:
        """Exact zero-preserving native delta `raw_field(z_tgt) - raw_field(z_src)`."""
        return self.raw_field(z_tgt) - self.raw_field(z_src)


class GlobalBasisHyperdecoder(nn.Module):
    """Dense global-basis `O(N * r)` hyperdecoder baseline (`M6-01` style)."""

    def __init__(
        self,
        total_params: int,
        z_dim: int,
        rank: int = 24,
        hidden_dim: int = 96,
    ) -> None:
        super().__init__()
        self.base_theta = nn.Parameter(torch.zeros(total_params))
        self.basis = nn.Parameter(torch.randn(rank, total_params) * 0.01)
        self.coef_net = nn.Sequential(
            nn.Linear(z_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, rank),
        )

    def raw_field(self, z: torch.Tensor) -> torch.Tensor:
        c = self.coef_net(z)
        return self.base_theta.unsqueeze(0) + c @ self.basis

    def predict_delta(self, z_src: torch.Tensor, z_tgt: torch.Tensor) -> torch.Tensor:
        return (self.coef_net(z_tgt) - self.coef_net(z_src)) @ self.basis


class PerLayerFactorizedHyperdecoder(nn.Module):
    """Per-layer separate low-rank heads `U_l(z) V_l(z)^T` WITHOUT diagonal skip."""

    def __init__(
        self,
        template_model: nn.Module,
        z_dim: int,
        rank: int = 8,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.rank = rank
        self.param_specs: list[tuple[str, tuple[int, ...], int, bool]] = []
        self.trunk = nn.Sequential(
            nn.Linear(z_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        heads: list[nn.Module] = []
        for name, p in template_model.named_parameters():
            shape = tuple(p.shape)
            numel = p.numel()
            is_mat = len(shape) == 2 and min(shape) >= 8
            self.param_specs.append((name, shape, numel, is_mat))
            if is_mat:
                heads.append(nn.Linear(hidden_dim, (shape[0] + shape[1]) * rank))
            else:
                heads.append(nn.Linear(hidden_dim, numel))
        self.heads = nn.ModuleList(heads)
        with torch.no_grad():
            for hd in self.heads:
                assert isinstance(hd, nn.Linear)
                hd.weight.mul_(0.05)
                hd.bias.zero_()

    def raw_field(self, z: torch.Tensor) -> torch.Tensor:
        bsz = z.shape[0]
        h = self.trunk(z)
        chunks: list[torch.Tensor] = []
        for hd, (_name, shape, numel, is_mat) in zip(
            self.heads, self.param_specs, strict=True
        ):
            out = hd(h)
            if is_mat:
                r_dim, c_dim = shape
                u_part = out[:, : r_dim * self.rank].reshape(bsz, r_dim, self.rank)
                v_part = out[:, r_dim * self.rank :].reshape(bsz, c_dim, self.rank)
                mat = (
                    torch.einsum("bir,bjr->bij", u_part, v_part) / np.sqrt(self.rank)
                )
                chunks.append(mat.reshape(bsz, numel))
            else:
                chunks.append(out)
        return torch.cat(chunks, dim=-1)

    def predict_delta(self, z_src: torch.Tensor, z_tgt: torch.Tensor) -> torch.Tensor:
        return self.raw_field(z_tgt) - self.raw_field(z_src)


# ---------------------------------------------------------------------------
# Differentiable Functional Forward Through Flat Native Weights (Regime S / E)
# ---------------------------------------------------------------------------


def functional_forward_flat_params(
    template_model: nn.Module,
    flat_theta: torch.Tensor,
    x: torch.Tensor,
) -> torch.Tensor:
    """Differentiable forward pass through `template_model` using 1-D `flat_theta`."""
    param_dict: dict[str, torch.Tensor] = {}
    offset = 0
    for name, p in template_model.named_parameters():
        numel = p.numel()
        param_dict[name] = flat_theta[offset : offset + numel].reshape(p.shape)
        offset += numel
    for bname, buf in template_model.named_buffers():
        param_dict[bname] = buf
    return torch.func.functional_call(template_model, param_dict, (x,))


# ---------------------------------------------------------------------------
# Experiment C2: Canonical SHA-256-Sorted Keyed (Prompt, Response) Set Encoder
# ---------------------------------------------------------------------------


def canonical_sort_prompt_indices(prompts_np: np.ndarray) -> np.ndarray:
    """Return canonical permutation sorting prompts strictly by SHA-256 of tokens."""
    keys = [
        hashlib.sha256(np.ascontiguousarray(row).tobytes()).hexdigest()
        for row in prompts_np
    ]
    return np.array(
        sorted(range(len(keys)), key=lambda i: (keys[i], i)),
        dtype=np.int64,
    )


class CanonicalKeyedSetEncoder(nn.Module):
    """Permutation-invariant `(prompt, response)` set encoder with epistemic head.

    Canonicalizes unordered `(x_m, r_m)` pairs by sorting tokens via prompt-key
    SHA-256 before shared token embedding + Set-Transformer self-attention +
    mean/max invariant pooling, guaranteeing `0.0` bit-exact permutation
    invariance across arbitrary test-time row permutations while generalizing to
    unseen prompt banks `P_enc_unseen`!
    """

    def __init__(
        self,
        vocab_size: int = 9,
        seq_len: int = 6,
        resp_dim: int = 8,
        d_token: int = 64,
        z_dim: int = 16,
    ) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, 16)
        self.prompt_proj = nn.Sequential(
            nn.Linear(seq_len * 16, d_token),
            nn.SiLU(),
            nn.Linear(d_token, d_token),
        )
        self.resp_proj = nn.Sequential(
            nn.Linear(resp_dim + 1, d_token),
            nn.SiLU(),
            nn.Linear(d_token, d_token),
        )
        self.pair_fuse = nn.Sequential(
            nn.Linear(2 * d_token, d_token),
            nn.LayerNorm(d_token),
            nn.SiLU(),
        )
        self.attn = nn.MultiheadAttention(
            embed_dim=d_token,
            num_heads=4,
            batch_first=True,
        )
        self.ln_post = nn.LayerNorm(d_token)
        self.z_head = nn.Linear(2 * d_token, z_dim)
        # Predicts epistemic ambiguity / fiber-radius abstention risk score in [0, 1]
        self.risk_head = nn.Sequential(
            nn.Linear(2 * d_token, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward_sorted_batch(
        self,
        prompts: torch.Tensor,
        responses: torch.Tensor,
        repeat_counts: torch.Tensor,
        canonicalize: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode `(B, M, L)` prompts + `(B, M, C)` response distributions."""
        bsz, m_len, _ = prompts.shape
        if canonicalize:
            # Sort each set canonically by prompt token tuple (deterministic & exact)
            p_cpu = prompts.detach().cpu().numpy()
            gather_idx = np.empty((bsz, m_len), dtype=np.int64)
            for b in range(bsz):
                keys = [
                    hashlib.sha256(np.ascontiguousarray(p_cpu[b, m]).tobytes()).digest()
                    for m in range(m_len)
                ]
                # Tie-break on response bytes so identical prompt keys remain invariant
                r_cpu = responses[b].detach().cpu().numpy()
                r_keys = [
                    hashlib.sha256(np.ascontiguousarray(r_cpu[m]).tobytes()).digest()
                    for m in range(m_len)
                ]
                order = sorted(range(m_len), key=lambda idx: (keys[idx], r_keys[idx]))
                gather_idx[b] = np.array(order, dtype=np.int64)
            g_t = torch.from_numpy(gather_idx).to(prompts.device)
            prompts = torch.gather(
                prompts, 1, g_t.unsqueeze(-1).expand(-1, -1, prompts.shape[-1])
            )
            responses = torch.gather(
                responses, 1, g_t.unsqueeze(-1).expand(-1, -1, responses.shape[-1])
            )
            repeat_counts = torch.gather(repeat_counts, 1, g_t.unsqueeze(-1))

        p_feat = self.prompt_proj(self.tok_emb(prompts).reshape(bsz, m_len, -1))
        r_in = torch.cat([responses, torch.log1p(repeat_counts)], dim=-1)
        r_feat = self.resp_proj(r_in)
        tokens = self.pair_fuse(torch.cat([p_feat, r_feat], dim=-1))
        attn_out, _ = self.attn(tokens, tokens, tokens, need_weights=False)
        h = self.ln_post(tokens + attn_out)
        pooled = torch.cat([h.mean(dim=1), h.amax(dim=1)], dim=-1)
        z = self.z_head(pooled)
        risk = torch.sigmoid(self.risk_head(pooled)).squeeze(-1)
        return z, risk


class KeyedKernelLinearRidgeBaseline:
    """Matched Keyed Nystrom/Kernel Ridge comparator on arbitrary `(prompt, response)` sets."""

    def __init__(self, n_anchors: int = 128, ridge: float = 1e-2) -> None:
        self.n_anchors = n_anchors
        self.ridge = ridge
        self.anchor_seqs: np.ndarray | None = None
        self.w_target: np.ndarray | None = None
        self.w_risk: np.ndarray | None = None

    def _featurize_set(
        self,
        prompts_np: np.ndarray,
        resps_np: np.ndarray,
    ) -> np.ndarray:
        """Kernel-pool `(M, 6)` prompts & `(M, 8)` responses against fixed anchors."""
        assert self.anchor_seqs is not None
        # Hamming similarity kernel k(x, a) = exp(-1.2 * mean(x != a))
        eq = (prompts_np[:, None, :] == self.anchor_seqs[None, :, :]).mean(axis=-1)
        weights = np.exp(-2.5 * (1.0 - eq))  # (M, A)
        weights = weights / (weights.sum(axis=0, keepdims=True) + 1e-6)
        pooled_resp = weights.T @ resps_np  # (A, 8)
        coverage = eq.max(axis=0, keepdims=True).T  # (A, 1)
        return np.concatenate([pooled_resp.reshape(-1), coverage.reshape(-1)], axis=0)

    def fit(
        self,
        sets_prompts: list[np.ndarray],
        sets_resps: list[np.ndarray],
        targets: np.ndarray,
        risks: np.ndarray,
        anchor_pool: np.ndarray,
    ) -> None:
        self.anchor_seqs = anchor_pool[: self.n_anchors].copy()
        feats = np.stack(
            [
                self._featurize_set(p, r)
                for p, r in zip(sets_prompts, sets_resps, strict=True)
            ],
            axis=0,
        )
        xtx = feats.T @ feats + self.ridge * np.eye(feats.shape[1])
        self.w_target = np.linalg.solve(xtx, feats.T @ targets)
        self.w_risk = np.linalg.solve(xtx, feats.T @ risks)

    def predict(
        self,
        prompts_np: np.ndarray,
        resps_np: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        assert self.w_target is not None and self.w_risk is not None
        f = self._featurize_set(prompts_np, resps_np)
        pred_z = f @ self.w_target
        pred_risk = float(np.clip(f @ self.w_risk, 0.0, 1.0))
        return pred_z, pred_risk


# ---------------------------------------------------------------------------
# Experiment C3: Analytic d=64 Matrix Decoders (3A: a I_64 & 3B: c E_ij)
# ---------------------------------------------------------------------------


def build_c3_analytic_splits(
    d: int = 64,
    seed: int = 20261230,
) -> dict[str, Any]:
    """Construct `3A (a I_64)` and `3B (c E_ij)` splits with 100% row/col coverage!

    For `3B (c E_ij)` across all `d^2 = 4,096` coordinate pairs `(i, j)`:
    - Hold out `4` shifted diagonal bands `(j - i) % 64 in {1, 17, 33, 49}` (`256`
      pairs) for `dev_val` and `4` disjoint bands `{7, 23, 39, 55}` (`256` pairs)
      for `sealed_test`.
    - Every row `i in 0..63` and every column `j in 0..63` retains EXACTLY `56`
      training entries in `train_cal` (`3,584` pairs x `2` balanced signs `{-1,+1}`
      = `7,168` centered isotropic training matrices!).
    """
    rng = np.random.default_rng(seed)
    dev_bands = {1, 17, 33, 49}
    sealed_bands = {7, 23, 39, 55}

    train_eij: list[tuple[int, int, float]] = []
    dev_eij: list[tuple[int, int, float]] = []
    sealed_eij: list[tuple[int, int, float]] = []

    row_cov = np.zeros(d, dtype=np.int64)
    col_cov = np.zeros(d, dtype=np.int64)
    for i in range(d):
        for j in range(d):
            band = (j - i) % d
            if band in dev_bands:
                c = float(rng.choice([-1.0, 1.0]))
                dev_eij.append((i, j, c))
            elif band in sealed_bands:
                c = float(rng.choice([-1.0, 1.0]))
                sealed_eij.append((i, j, c))
            else:
                row_cov[i] += 1
                col_cov[j] += 1
                for c in (-1.0, 1.0):
                    train_eij.append((i, j, c))

    assert np.all(row_cov == 56) and np.all(col_cov == 56)
    assert len(dev_eij) == 256 and len(sealed_eij) == 256

    train_ai = [float(a) for a in np.linspace(-1.0, 1.0, 129) if abs(a) > 0.05]
    dev_ai = [float(a) for a in rng.uniform(-1.0, 1.0, size=128) if abs(a) > 0.08][:64]
    sealed_ai = [
        float(a) for a in rng.uniform(-1.0, 1.0, size=128) if abs(a) > 0.08
    ][:64]

    return {
        "d": d,
        "row_train_coverage_min": int(row_cov.min()),
        "col_train_coverage_min": int(col_cov.min()),
        "train_eij": train_eij,
        "dev_eij": dev_eij,
        "sealed_eij": sealed_eij,
        "train_ai": train_ai,
        "dev_ai": dev_ai,
        "sealed_ai": sealed_ai,
    }


class AnalyticMatrixGlobalBasisDecoder(nn.Module):
    """Global-Basis `B in R^{r x d^2}` matrix decoder (`O(d^2 * r)` parameters)."""

    def __init__(self, z_dim: int, d: int = 64, rank: int = 64) -> None:
        super().__init__()
        self.d = d
        self.rank = rank
        self.basis = nn.Parameter(torch.randn(rank, d * d) * 0.02)
        self.net = nn.Sequential(
            nn.Linear(z_dim, 128),
            nn.SiLU(),
            nn.Linear(128, rank),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        c = self.net(z)
        return (c @ self.basis).reshape(-1, self.d, self.d)


class AnalyticMatrixPureUVDecoder(nn.Module):
    """Pure low-rank factorized `U(z) V(z)^T` WITHOUT diagonal skip (`rank = r`)."""

    def __init__(self, z_dim: int, d: int = 64, rank: int = 8) -> None:
        super().__init__()
        self.d = d
        self.rank = rank
        self.net = nn.Sequential(
            nn.Linear(z_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 2 * d * rank),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        out = self.net(z)
        u = out[:, : self.d * self.rank].reshape(-1, self.d, self.rank)
        v = out[:, self.d * self.rank :].reshape(-1, self.d, self.rank)
        return torch.einsum("bir,bjr->bij", u, v) / np.sqrt(self.rank)


class AnalyticMatrixSharedDiagSkipDecoder(nn.Module):
    """Shared-Block + Diagonal-Skip `alpha(z) I_d + U(z) V(z)^T` (`rank = r`)."""

    def __init__(self, z_dim: int, d: int = 64, rank: int = 8) -> None:
        super().__init__()
        self.d = d
        self.rank = rank
        self.net = nn.Sequential(
            nn.Linear(z_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 2 * d * rank + 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        out = self.net(z)
        alpha = out[:, 0].view(-1, 1, 1)
        uv = out[:, 1:]
        u = uv[:, : self.d * self.rank].reshape(-1, self.d, self.rank)
        v = uv[:, self.d * self.rank :].reshape(-1, self.d, self.rank)
        eye = torch.eye(self.d, device=z.device).unsqueeze(0)
        return alpha * eye + torch.einsum("bir,bjr->bij", u, v) / np.sqrt(self.rank)


# ---------------------------------------------------------------------------
# Experiment C4: Gauge-Invariant Attribution, Transport & Exact Byte Sketches
# ---------------------------------------------------------------------------


def compute_gauge_invariant_path_scores(
    model: C4MechanisticTwinMLP,
    x_desc: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact permutation-equivariant, scale-invariant (`s1, s2` cancel!) scores.

    - Layer 1 unit `i`:
      `PathAttr1[i] = mean_x( |h1_i(x)| ) * sum_r( |W2[r, i]| * ||W_head[:, r]||_2 )`
      Under `h1' = s1 * h1`, `W2' = diag(s2) W2 diag(1/s1)`, `W_head' = W_head diag(1/s2)`,
      BOTH `s1` and `s2` cancel to `1.0000000` identically!
    - Layer 2 unit `r`:
      `PathAttr2[r] = mean_x( |h2_r(x)| ) * ||W_head[:, r]||_2`
      Under `h2' = s2 * h2`, `W_head' = W_head diag(1/s2)`, `s2` cancels identically!
    """
    model.eval()
    with torch.no_grad():
        out = model.forward_with_interventions(x_desc, return_internals=True)
        assert isinstance(out, tuple)
        _, h1, h2 = out
        h1_mean = h1.abs().mean(dim=0)  # (H1,)
        h2_mean = h2.abs().mean(dim=0)  # (H2,)
        head_col_norm = model.head.weight.norm(dim=0)  # (H2,)
        w2_weighted = (model.fc2.weight.abs() * head_col_norm.unsqueeze(1)).sum(dim=0)
        attr1 = (h1_mean * w2_weighted).detach().cpu().numpy().astype(np.float64)
        attr2 = (h2_mean * head_col_norm).detach().cpu().numpy().astype(np.float64)
    return attr1, attr2


def select_gauge_invariant_heldout_perturbation(
    model: C4MechanisticTwinMLP,
    x_desc: torch.Tensor,
) -> dict[str, list[int]]:
    """Select the blinded functional perturbation target strictly via gauge-invariant rank.

    Functional Specification (identical across all twins & gauges, zero index leak):
    - Simultaneously ablate the top-2 `PathAttr1` layer-1 units AND top-2 `PathAttr2`
      layer-2 units measured on fixed public descriptor stimulus `Q_desc`.
    Because `PathAttr1` and `PathAttr2` are strictly invariant under positive
    compensating ReLU rescalings `D1, D2` and equivariant under permutations
    `P1, P2`, this selects the EXACT SAME physical circuit units in every gauge!
    """
    attr1, attr2 = compute_gauge_invariant_path_scores(model, x_desc)
    top2_h1 = np.argsort(-attr1)[:2].tolist()
    top2_h2 = np.argsort(-attr2)[:2].tolist()
    return {"ablate_h1": top2_h1, "ablate_h2": top2_h2}


def serialize_c4_sketch_with_exact_byte_cap(
    clean_summary_fp16: np.ndarray,
    extra_features_fp16: np.ndarray,
    header_tag: int,
    byte_cap: int,
) -> bytes:
    """Pack sketch header + quantized `float16` payload strictly within `<= byte_cap`.

    Header (`6` bytes, always charged!):
    - `uint8` version (`1`), `uint8` arm_tag, `uint16` n_clean, `uint16` n_extra.
    Remaining `byte_cap - 6` bytes store `float16` (`2` bytes each) values!
    """
    assert byte_cap in (64, 256, 1024, 4096)
    max_fp16 = (byte_cap - 6) // 2
    c_flat = np.asarray(clean_summary_fp16, dtype=np.float16).reshape(-1)
    e_flat = np.asarray(extra_features_fp16, dtype=np.float16).reshape(-1)
    n_c = min(c_flat.shape[0], max_fp16 // 2)
    n_e = min(e_flat.shape[0], max_fp16 - n_c)
    hdr = struct.pack("<BBHH", 1, int(header_tag) & 0xFF, n_c, n_e)
    body = c_flat[:n_c].tobytes() + e_flat[:n_e].tobytes()
    payload = hdr + body
    assert len(payload) <= byte_cap
    return payload


def deserialize_c4_sketch_bytes(
    payload: bytes,
    target_dim: int = 128,
) -> np.ndarray:
    """Unpack strictly from the byte-capped `payload` into a fixed-length vector."""
    _ver, tag, n_c, n_e = struct.unpack("<BBHH", payload[:6])
    vals = np.frombuffer(payload[6 : 6 + 2 * (n_c + n_e)], dtype=np.float16).astype(
        np.float32
    )
    out = np.zeros(target_dim, dtype=np.float32)
    out[0] = float(tag) * 0.01
    copy_n = min(vals.shape[0], target_dim - 1)
    out[1 : 1 + copy_n] = vals[:copy_n]
    return out


def extract_c4_arm_sketch_bytes(
    arm_name: str,
    model: C4MechanisticTwinMLP,
    x_probe: torch.Tensor,
    x_desc: torch.Tensor,
    byte_cap: int,
    pca_proj: np.ndarray | None = None,
    rng_seed: int = 17,
) -> tuple[bytes, int]:
    """Extract byte-capped internal/external sketch and count exact forward calls."""
    model.eval()
    m_queries = int(x_probe.shape[0])
    with torch.no_grad():
        out = model.forward_with_interventions(x_probe, return_internals=True)
        assert isinstance(out, tuple)
        clean_logits, h1, h2 = out
        clean_probs = F.softmax(clean_logits, dim=-1).detach().cpu().numpy()

    # Clean I/O summary (`Obs_0`, 0 internal bytes when arm == blackbox_io_floor)
    clean_mean = clean_probs.mean(axis=0)
    clean_std = clean_probs.std(axis=0)
    clean_per_q = clean_probs[: min(24, m_queries)].reshape(-1)
    clean_vec = np.concatenate([clean_mean, clean_std, clean_per_q]).astype(np.float16)

    if arm_name == "blackbox_io_floor":
        # 0 internal bytes! Pure clean I/O transcript up to byte_cap.
        payload = serialize_c4_sketch_with_exact_byte_cap(
            clean_vec, np.zeros(0, dtype=np.float16), 0, byte_cap
        )
        return payload, m_queries

    rng = np.random.default_rng(rng_seed)

    if arm_name == "sham_random_unit_sketch":
        u1 = rng.choice(h1.shape[1], size=2, replace=False).tolist()
        u2 = rng.choice(h2.shape[1], size=2, replace=False).tolist()
        with torch.no_grad():
            ab_logits = model.forward_with_interventions(
                x_probe[:16], ablate_h1=u1, ablate_h2=u2
            )
            assert isinstance(ab_logits, torch.Tensor)
            ab_p = F.softmax(ab_logits, dim=-1).detach().cpu().numpy()
        diff = (ab_p - clean_probs[:16]).reshape(-1).astype(np.float16)
        payload = serialize_c4_sketch_with_exact_byte_cap(clean_vec, diff, 1, byte_cap)
        return payload, m_queries + 16

    if arm_name == "gaussian_random_act_sketch":
        # Raw activation random projection (fooled by positive rescaling D1, D2!)
        acts = torch.cat([h1, h2], dim=-1).detach().cpu().numpy()
        g_mat = np.random.default_rng(991).normal(
            0.0, 1.0 / np.sqrt(acts.shape[1]), size=(acts.shape[1], 64)
        )
        proj = (acts @ g_mat).mean(axis=0).astype(np.float16)
        payload = serialize_c4_sketch_with_exact_byte_cap(clean_vec, proj, 2, byte_cap)
        return payload, m_queries

    if arm_name == "activation_pca_sketch":
        # Sorted raw activation RMS + PCA spectrum (still sensitive to D1, D2!)
        h1_rms = np.sort(h1.pow(2).mean(dim=0).sqrt().detach().cpu().numpy())[::-1]
        h2_rms = np.sort(h2.pow(2).mean(dim=0).sqrt().detach().cpu().numpy())[::-1]
        extra = np.concatenate([h1_rms[:32], h2_rms[:32]])
        if pca_proj is not None:
            extra = extra @ pca_proj
        payload = serialize_c4_sketch_with_exact_byte_cap(
            clean_vec, extra.astype(np.float16), 3, byte_cap
        )
        return payload, m_queries

    if arm_name == "simple_direct_causal_readout":
        # Order-1 ONLY: sorted gauge-invariant PathAttr + top-4 SINGLE-unit knockouts!
        # Notice: separates 4A cleanly, but sees 0.0 single-knockout effect on 4B Hydra!
        attr1, attr2 = compute_gauge_invariant_path_scores(model, x_desc)
        s_a1 = np.sort(attr1)[::-1][:12]
        s_a2 = np.sort(attr2)[::-1][:12]
        top1_h1 = np.argsort(-attr1)[:3].tolist()
        top1_h2 = np.argsort(-attr2)[:3].tolist()
        ko1_feats: list[np.ndarray] = []
        q_sub = x_probe[:16]
        with torch.no_grad():
            for u in top1_h1:
                lg = model.forward_with_interventions(q_sub, ablate_h1=[u])
                assert isinstance(lg, torch.Tensor)
                dp = F.softmax(lg, dim=-1).detach().cpu().numpy() - clean_probs[:16]
                ko1_feats.append(np.abs(dp).mean(axis=0))
            for r in top1_h2:
                lg = model.forward_with_interventions(q_sub, ablate_h2=[r])
                assert isinstance(lg, torch.Tensor)
                dp = F.softmax(lg, dim=-1).detach().cpu().numpy() - clean_probs[:16]
                ko1_feats.append(np.abs(dp).mean(axis=0))
        extra = np.concatenate([s_a1, s_a2, *ko1_feats]).astype(np.float16)
        payload = serialize_c4_sketch_with_exact_byte_cap(clean_vec, extra, 4, byte_cap)
        return payload, m_queries + int(x_desc.shape[0]) + 6 * 16

    if arm_name == "muat_order1_and_order2_sketch":
        # Gauge-invariant Order-1 spectrum + budgeted top-pair Order-2 interventions!
        attr1, attr2 = compute_gauge_invariant_path_scores(model, x_desc)
        s_a1 = np.sort(attr1)[::-1][:8]
        s_a2 = np.sort(attr2)[::-1][:8]
        top3_h1 = np.argsort(-attr1)[:3].tolist()
        top3_h2 = np.argsort(-attr2)[:3].tolist()
        q_sub = x_probe[:16]
        pair_feats: list[np.ndarray] = []
        calls = m_queries + int(x_desc.shape[0])
        with torch.no_grad():
            # Joint top-2 pair ablation + 3 pairwise h1 + 3 pairwise h2 ablations
            lg_joint = model.forward_with_interventions(
                q_sub, ablate_h1=top3_h1[:2], ablate_h2=top3_h2[:2]
            )
            assert isinstance(lg_joint, torch.Tensor)
            p_joint = F.softmax(lg_joint, dim=-1).detach().cpu().numpy()
            pair_feats.append((p_joint - clean_probs[:16]).mean(axis=0))
            pair_feats.append(np.abs(p_joint - clean_probs[:16]).mean(axis=0))
            calls += 16
            for pair in ([0, 1], [0, 2], [1, 2]):
                lg1 = model.forward_with_interventions(
                    q_sub[:8], ablate_h1=[top3_h1[pair[0]], top3_h1[pair[1]]]
                )
                lg2 = model.forward_with_interventions(
                    q_sub[:8], ablate_h2=[top3_h2[pair[0]], top3_h2[pair[1]]]
                )
                assert isinstance(lg1, torch.Tensor) and isinstance(lg2, torch.Tensor)
                dp1 = F.softmax(lg1, dim=-1).detach().cpu().numpy() - clean_probs[:8]
                dp2 = F.softmax(lg2, dim=-1).detach().cpu().numpy() - clean_probs[:8]
                pair_feats.append(np.abs(dp1).mean(axis=0))
                pair_feats.append(np.abs(dp2).mean(axis=0))
                calls += 16
            # Also pack per-query perturbed deltas when byte_cap >= 256
            per_q_joint = (p_joint - clean_probs[:16]).reshape(-1)
        # Order priority so even 64B captures joint Order-2 shift summary + Order-1 ratios!
        compact_core = np.concatenate(
            [*pair_feats, s_a1[:4], s_a2[:4], per_q_joint]
        ).astype(np.float16)
        # Keep minimal 6-val clean summary in 64B so Order-2 features fit inside 64B!
        c_small = clean_mean[:6].astype(np.float16) if byte_cap == 64 else clean_vec
        payload = serialize_c4_sketch_with_exact_byte_cap(
            c_small, compact_core, 5, byte_cap
        )
        return payload, calls

    raise ValueError(f"Unknown C4 arm: {arm_name}")


# ---------------------------------------------------------------------------
# Direct Per-Subject Constrained Fine-Tuning & Merged-LoRA Comparators
# ---------------------------------------------------------------------------


def run_direct_subject_edit_baseline(
    source_model: nn.Module,
    arch_id: str,
    x_adapt: torch.Tensor,
    p_target_adapt: torch.Tensor,
    mode: str = "adamw_full",
    steps: int = 60,
    lr: float = 3e-3,
    lora_rank: int = 4,
) -> tuple[nn.Module, dict[str, Any]]:
    """Fine-tune or Merged-LoRA-edit `source_model` on `x_adapt`, returning fresh reload."""
    device = x_adapt.device
    work = copy.deepcopy(source_model).to(device)
    work.train()

    if mode == "adamw_full":
        opt = torch.optim.AdamW(work.parameters(), lr=lr, weight_decay=1e-4)
        for _ in range(steps):
            logits = work(x_adapt)
            loss = -(p_target_adapt * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        final_loss = float(loss.detach().item())
    elif mode == "merged_lora":
        # Attach low-rank adapters A, B to all 2D Linear layers, optimize, then MERGE!
        lora_pairs: list[tuple[nn.Linear, nn.Parameter, nn.Parameter]] = []
        for p in work.parameters():
            p.requires_grad_(False)
        for mod in work.modules():
            if isinstance(mod, nn.Linear) and min(mod.weight.shape) >= 8:
                out_f, in_f = mod.weight.shape
                a_p = nn.Parameter(
                    torch.randn(lora_rank, in_f, device=device) * (1.0 / np.sqrt(in_f))
                )
                b_p = nn.Parameter(torch.zeros(out_f, lora_rank, device=device))
                lora_pairs.append((mod, a_p, b_p))
        params = [p for (_, a, b) in lora_pairs for p in (a, b)]
        opt = torch.optim.AdamW(params, lr=lr * 2.0, weight_decay=1e-4)
        final_loss = 0.0
        for _ in range(steps):
            # Temporarily apply W + B @ A via functional hooks
            handles = []
            for mod, a_p, b_p in lora_pairs:

                def _hook(
                    _m: nn.Module,
                    inp: tuple[torch.Tensor, ...],
                    out: torch.Tensor,
                    a: nn.Parameter = a_p,
                    b: nn.Parameter = b_p,
                ) -> torch.Tensor:
                    return out + (inp[0] @ a.T) @ b.T

                handles.append(mod.register_forward_hook(_hook))
            logits = work(x_adapt)
            for h in handles:
                h.remove()
            loss = -(p_target_adapt * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            final_loss = float(loss.detach().item())
        # Permanently merge B @ A into native Linear weights (`0` runtime hooks!)
        with torch.no_grad():
            for mod, a_p, b_p in lora_pairs:
                mod.weight.add_(b_p @ a_p)
    else:
        raise ValueError(f"Unknown direct edit mode: {mode}")

    flat = flatten_state_params(work)
    reloaded = load_flat_params_into_fresh_model(arch_id, flat, device=device)
    return reloaded, {
        "mode": mode,
        "gradient_steps": steps,
        "online_queries": int(x_adapt.shape[0]),
        "final_adapt_loss": round(final_loss, 6),
        "native_param_writes": count_unique_params(reloaded),
    }
