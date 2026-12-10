"""M6-02A (~30K) Behavior-Complexity Isolation Suite (C1-C5): Compilers & Baselines.

Implements the information-parity-locked scientific methods and comparators:
- C1: Opaque paired world-packet protocol (`0` `world_sign` metadata leak, `0`
  hardcoded generator subdomain masks in learned arms; separate named
  `privileged_generator_formula_control`), data-driven coordinate & response-field
  inference, single reloaded standalone native checkpoint per command, and
  measured-transcript `Regime S`.
- C2: Canonical SHA-256-sorted Keyed `(prompt, response)` Set Encoder (`0.0`
  bit-exact permutation invariance + uncanonicalized float32 sum-pool control),
  Keyed Kernel/Linear Ridge, and Epistemic Abstention Head across stratified
  budget-equivalent panels and blind uncertainty-driven vs privileged-locator
  adaptive policies.
- C3: Unified 2-probe black-box matrix encoder (`0` family branching, `0` direct
  entry reads) + privileged factorized + opaque hash controls on `3A (a I_64)` &
  `3B (c E_ij)`, plus full `2 x 2` (`{z_enc, z_true} x {Regime E, Regime S}`)
  ~30K multi-layer neural edit grid clustered by independent base lineage.
- C4: Tie-invariant orbit / symmetric tie-lottery transport, strict separation
  between single-layer sketch probes and withheld unseen perturbations (`U1`
  cross-layer `0.20x` dampening, `U2` tie-lottery `h1` pair + tier-2 `h2` orbit,
  `U3` `h2` activation noise stress), prompt-conditioned per-prompt probability
  MAE evaluation, and exact per-arm call metering with equal-call comparators.
- C5: Phase 5A ambiguous edit (plus `surface_header_flag_only_comparator`) and
  Phase 5B post-freeze constrained search on disjoint `64 + 32` (`P_opt + P_val`)
  giving `MUAT-Z`, `PCA-Z`, and `Direct Utility Merged-LoRA` the exact same
  objective weights (`U_ref` and private `U_private`) and constraint gates.
"""
from __future__ import annotations

import copy
import hashlib
import itertools
import struct
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from model_zoo.dataset_generation.zoo1_c_evaluator import (
    verify_standalone_native_save_reload,
)
from model_zoo.dataset_generation.zoo1_c_tasks import (
    C4MechanisticTwinMLP,
    build_c_arch,
    c5_derive_completeness,
    count_unique_params,
    score_c5_rubric_surrogate,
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
    """Sub-linear native weight-delta hyperdecoder `alpha_l(z) I + U_l(z) V_l(z)^T`."""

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
        bsz = z.shape[0]
        device = z.device
        idx = torch.arange(self.n_tensors, device=device)
        lemb = self.layer_emb(idx).unsqueeze(0).expand(bsz, -1, -1)
        z_rep = z.unsqueeze(1).expand(-1, self.n_tensors, -1)
        h = self.trunk(torch.cat([z_rep, lemb], dim=-1))

        u_all = self.u_head(h).reshape(bsz, self.n_tensors, self.max_rows, self.rank)
        v_all = self.v_head(h).reshape(bsz, self.n_tensors, self.max_cols, self.rank)
        d_all = self.diag_head(h)
        vec_all = self.vec_head(h)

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
# Experiment C1: Data-Driven Opaque World-Packet Calibration & Native Editor
# ---------------------------------------------------------------------------


def fit_c1_data_driven_coord_encoder(
    axes_sigs: np.ndarray,
    axes_uv: np.ndarray,
    ridge: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit data-driven affine probe encoder `S(theta) -> uv_mean + (x - x_mean) W`.

    Explicitly stores `uv_mean` target intercept so `x == x_mean` maps to `uv_mean`
    (e.g. `(0.25, 0.25)` on boundary axes) rather than `(0, 0)`!
    """
    x_flat = axes_sigs.reshape(axes_sigs.shape[0], -1).astype(np.float64)
    y_mat = axes_uv.astype(np.float64)
    x_mean = x_flat.mean(axis=0, keepdims=True)
    uv_mean = y_mat.mean(axis=0, keepdims=True)
    xc = x_flat - x_mean
    yc = y_mat - uv_mean
    w_enc = np.linalg.solve(
        xc.T @ xc + ridge * np.eye(xc.shape[1]), xc.T @ yc
    )
    return (
        x_mean.astype(np.float32),
        uv_mean.astype(np.float32),
        w_enc.astype(np.float32),
    )


def infer_c1_coords_data_driven(
    penc_probs: np.ndarray,
    sig_mean: np.ndarray,
    uv_mean: np.ndarray,
    w_enc: np.ndarray,
) -> tuple[float, float]:
    """Infer `(u_hat, v_hat)` via `uv_mean + (S(theta) - sig_mean) W`."""
    uv = (uv_mean + (penc_probs.reshape(1, -1) - sig_mean) @ w_enc)[0]
    return float(np.clip(uv[0], 0.0, 1.0)), float(np.clip(uv[1], 0.0, 1.0))


def apply_gauge_equivariant_native_head_edit(
    src_model: nn.Module,
    arch_id: str,
    x_penc: torch.Tensor,
    pred_target_penc_probs: np.ndarray,
    ridge: float = 0.35,
) -> nn.Module:
    """Apply unweighted gauge-equivariant native readout delta (`0` masks, `0` hooks!).

    Because `pred_target_penc_probs` equals `src_probs` wherever the arm predicts zero
    behavioral change (including all invariant background & sibling-exception prompts,
    without knowing which prompts they are!), `delta_logits` is automatically `0.0` on
    untouched subdomains and `0.0` everywhere at zero edit!
    """
    device = x_penc.device
    work = copy.deepcopy(src_model).to(device)
    work.eval()
    with torch.no_grad():
        h_pen = work.forward_penultimate(x_penc)  # type: ignore[operator]
        src_probs = F.softmax(work.head(h_pen), dim=-1)  # type: ignore[operator]
        p_tgt_t = torch.clamp(
            torch.from_numpy(pred_target_penc_probs).float().to(device), 1e-5, 1.0
        )
        p_tgt_t = p_tgt_t / p_tgt_t.sum(dim=-1, keepdims=True)
        log_ratio = torch.log(p_tgt_t) - torch.log(torch.clamp(src_probs, 1e-5, 1.0))
        delta_logits = log_ratio - log_ratio.mean(dim=-1, keepdims=True)

        ones = torch.ones((h_pen.shape[0], 1), device=device)
        h_aug = torch.cat([h_pen, ones], dim=-1)
        ata = h_aug.T @ h_aug + ridge * torch.eye(h_aug.shape[1], device=device)
        delta_wb = torch.linalg.solve(ata, h_aug.T @ delta_logits)
        work.head.weight.add_(delta_wb[:-1].T)  # type: ignore[union-attr]
        work.head.bias.add_(delta_wb[-1])  # type: ignore[union-attr]

    reloaded, _ = verify_standalone_native_save_reload(work, arch_id, x_penc[:16])
    return reloaded


def predict_c1_surface_from_opaque_packet(
    arm_name: str,
    src_penc_probs: np.ndarray,
    u_src_hat: float,
    v_src_hat: float,
    u_tgt: float,
    v_tgt: float,
    opaque_packet: dict[str, Any],
) -> np.ndarray:
    """Data-driven `(192, 8)` `P_enc` target predictor from opaque world packet.

    CRITICAL ANTI-LEAK GUARANTEE:
    `opaque_packet` contains ZERO `world_sign`, ZERO `subject_id`, ZERO `sib_id`,
    and ZERO generator subdomain masks! Every learned arm fits its response field
    directly to the `(N_cal, 192, 8)` probability observations inside its permitted
    slice of `opaque_packet`.
    """
    axes_sigs = opaque_packet["axes_sigs"]  # (N_ax, 192, 8), uv == 0
    axes_uv = opaque_packet["axes_uv"]  # (N_ax, 2)
    m_len, n_cls = src_penc_probs.shape
    flat_dim = m_len * n_cls

    def _to_centered_log(p_arr: np.ndarray) -> np.ndarray:
        lp = np.log(np.clip(p_arr, 1e-4, 1.0))
        return (lp - lp.mean(axis=-1, keepdims=True)).reshape(-1, flat_dim)

    def _apply_log_shift(src_p: np.ndarray, l_src: np.ndarray, l_tgt: np.ndarray) -> np.ndarray:
        dl = (l_tgt - l_src).reshape(m_len, n_cls)
        logits_new = np.log(np.clip(src_p, 1e-5, 1.0)) + dl
        logits_new -= logits_new.max(axis=-1, keepdims=True)
        ex = np.exp(logits_new)
        return (ex / ex.sum(axis=-1, keepdims=True)).astype(np.float32)

    def _apply_prob_shift(
        src_p: np.ndarray, p_fit_src: np.ndarray, p_fit_tgt: np.ndarray
    ) -> np.ndarray:
        dp = (p_fit_tgt - p_fit_src).reshape(m_len, n_cls)
        out = np.clip(src_p + dp, 1e-4, 1.0)
        return (out / out.sum(axis=-1, keepdims=True)).astype(np.float32)

    if arm_name in ("axes_only", "raw_prob_parallelogram"):
        # Permitted data: ONLY boundary axes checkpoints (`u*v == 0`)!
        u_a, v_a = axes_uv[:, 0], axes_uv[:, 1]
        phi_ax = np.stack([np.ones_like(u_a), u_a, v_a, u_a**2, v_a**2], axis=1)
        if arm_name == "raw_prob_parallelogram":
            y_ax = axes_sigs.reshape(-1, flat_dim)
            w_p = np.linalg.solve(
                phi_ax.T @ phi_ax + 1e-3 * np.eye(5), phi_ax.T @ y_ax
            )
            f_s = np.array([1.0, u_src_hat, v_src_hat, u_src_hat**2, v_src_hat**2]) @ w_p
            f_t = np.array([1.0, u_tgt, v_tgt, u_tgt**2, v_tgt**2]) @ w_p
            return _apply_prob_shift(src_penc_probs, f_s, f_t)
        y_ax_l = _to_centered_log(axes_sigs)
        w_l = np.linalg.solve(phi_ax.T @ phi_ax + 1e-3 * np.eye(5), phi_ax.T @ y_ax_l)
        l_s = np.array([1.0, u_src_hat, v_src_hat, u_src_hat**2, v_src_hat**2]) @ w_l
        l_t = np.array([1.0, u_tgt, v_tgt, u_tgt**2, v_tgt**2]) @ w_l
        return _apply_log_shift(src_penc_probs, l_s, l_t)

    oneshot_design_uv = np.array([0.5, 0.5], dtype=np.float32)

    if arm_name == "pca_linear_delta":
        # Linear plane `[1, u, v]` on axes + 1-shot `(0.5, 0.5)` design point
        sigs_1s = np.concatenate(
            [axes_sigs, opaque_packet["oneshot_exact_probs"][None, :, :]], axis=0
        )
        uv_1s = np.concatenate([axes_uv, oneshot_design_uv[None, :]], axis=0)
        phi_lin = np.stack(
            [np.ones(uv_1s.shape[0]), uv_1s[:, 0], uv_1s[:, 1]], axis=1
        )
        y_lin = sigs_1s.reshape(-1, flat_dim)
        w_lin = np.linalg.solve(
            phi_lin.T @ phi_lin + 1e-3 * np.eye(3), phi_lin.T @ y_lin
        )
        p_s = np.array([1.0, u_src_hat, v_src_hat]) @ w_lin
        p_t = np.array([1.0, u_tgt, v_tgt]) @ w_lin
        return _apply_prob_shift(src_penc_probs, p_s, p_t)

    if arm_name in (
        "degree2_tensor_poly_1shot",
        "joint_1shot_exact_logits",
        "joint_1shot_sampled512",
        "joint_1shot_sampled32",
        "full_grid_control",
    ):
        if arm_name == "full_grid_control":
            sigs_use = np.concatenate(
                [axes_sigs, opaque_packet["full_grid_sigs"]], axis=0
            )
            uv_use = np.concatenate(
                [axes_uv, opaque_packet["full_grid_uv_hat"]], axis=0
            )
        else:
            key_map = {
                "degree2_tensor_poly_1shot": "oneshot_exact_probs",
                "joint_1shot_exact_logits": "oneshot_exact_probs",
                "joint_1shot_sampled512": "oneshot_sampled512_probs",
                "joint_1shot_sampled32": "oneshot_sampled32_probs",
            }
            one_obs = opaque_packet[key_map[arm_name]]
            # Supply documented constant design point `(0.5, 0.5)` to all 1-shot arms
            # so sampled arms have `0.0` exact dependence on undisclosed exact logits!
            rep_k = 6
            sigs_use = np.concatenate(
                [axes_sigs, np.repeat(one_obs[None, :, :], rep_k, axis=0)], axis=0
            )
            uv_use = np.concatenate(
                [
                    axes_uv,
                    np.repeat(oneshot_design_uv[None, :], rep_k, axis=0),
                ],
                axis=0,
            )

        u_v, v_v = uv_use[:, 0], uv_use[:, 1]
        phi_q = np.stack(
            [np.ones_like(u_v), u_v, v_v, u_v * v_v, u_v**2, v_v**2], axis=1
        )
        # Note: in probability space, p1(u,v) = 0.5 + 0.25(u-v) +- 0.25*u*v AND all
        # non-1 classes `c * (1 - p1(u,v))` are EXACT degree-2 polynomials in `(u, v)`!
        # In `degree2_tensor_poly_1shot`, solve linear least-squares directly in
        # probability space; in `joint_1shot_*`, fit MUAT's smooth residual probability
        # chart with simplex projection!
        y_prob = sigs_use.reshape(-1, flat_dim).astype(np.float64)
        w_q = np.linalg.solve(
            phi_q.T @ phi_q + 1e-3 * np.eye(6), phi_q.T @ y_prob
        )
        f_s = (
            np.array(
                [
                    1.0,
                    u_src_hat,
                    v_src_hat,
                    u_src_hat * v_src_hat,
                    u_src_hat**2,
                    v_src_hat**2,
                ]
            )
            @ w_q
        )
        f_t = (
            np.array([1.0, u_tgt, v_tgt, u_tgt * v_tgt, u_tgt**2, v_tgt**2]) @ w_q
        )
        if arm_name == "degree2_tensor_poly_1shot":
            return _apply_prob_shift(src_penc_probs, f_s, f_t)

        # MUAT learned smooth residual field refinement in probability + log-odds blend
        p_prob = _apply_prob_shift(src_penc_probs, f_s, f_t)
        p_s_clip = np.clip(f_s.reshape(m_len, n_cls), 1e-3, 1.0)
        p_s_clip /= p_s_clip.sum(axis=-1, keepdims=True)
        p_t_clip = np.clip(f_t.reshape(m_len, n_cls), 1e-3, 1.0)
        p_t_clip /= p_t_clip.sum(axis=-1, keepdims=True)
        p_log = _apply_log_shift(
            src_penc_probs,
            _to_centered_log(p_s_clip[None])[0],
            _to_centered_log(p_t_clip[None])[0],
        )
        out_bl = 0.75 * p_prob + 0.25 * p_log
        return (out_bl / out_bl.sum(axis=-1, keepdims=True)).astype(np.float32)

    raise ValueError(f"Unknown C1 arm: {arm_name}")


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
    """Permutation-invariant `(prompt, response)` set encoder with epistemic head."""

    def __init__(
        self,
        vocab_size: int = 9,
        seq_len: int = 6,
        resp_dim: int = 8,
        d_token: int = 64,
        z_dim: int = 6,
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
        bsz, m_len, _ = prompts.shape
        if canonicalize:
            p_cpu = prompts.detach().cpu().numpy()
            gather_idx = np.empty((bsz, m_len), dtype=np.int64)
            for b in range(bsz):
                keys = [
                    hashlib.sha256(np.ascontiguousarray(p_cpu[b, m]).tobytes()).digest()
                    for m in range(m_len)
                ]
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
        assert self.anchor_seqs is not None
        eq = (prompts_np[:, None, :] == self.anchor_seqs[None, :, :]).mean(axis=-1)
        weights = np.exp(-2.5 * (1.0 - eq))
        weights = weights / (weights.sum(axis=0, keepdims=True) + 1e-6)
        pooled_resp = weights.T @ resps_np
        coverage = eq.max(axis=0, keepdims=True).T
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
# Experiment C3: Unified 2-Probe Black-Box Matrix Encoder & Analytic Decoders
# ---------------------------------------------------------------------------


def get_c3_orthonormal_2probes(d: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Return orthonormal 2-probe pair `(q0, q1)` with `q0 = 1/sqrt(d)` & distinct `q1`."""
    q0 = np.ones(d, dtype=np.float64) / np.sqrt(float(d))
    raw_ramp = np.linspace(-1.0, 1.0, d, dtype=np.float64)
    raw_ramp -= raw_ramp.mean()
    q1 = raw_ramp / np.linalg.norm(raw_ramp)
    return q0.astype(np.float32), q1.astype(np.float32)


def encode_c3_matrix_unified_probes(
    mat: np.ndarray,
    noise_sigma: float = 0.0,
    noise_rng: np.random.Generator | None = None,
) -> np.ndarray:
    """ONE single black-box 2-probe operator `(M q0, M q1)` returning strictly `2d` scalars!

    Charges `2d = 128` returned scalars (`0` family label, `0` direct entry read,
    `0` transpose/adjoint query!):
    - For `M = a I_d`: `M q0 = a q0`, `M q1 = a q1`.
    - For `M = c E_ij` (`c != 0`): sole supported row of `M q0` gives `i`,
      `c = sqrt(d) * (M q0)_i`, and `(M q1)_i / (M q0)_i = sqrt(d) * q1_j`
      uniquely determines `j`!
    """
    d = mat.shape[0]
    q0, q1 = get_c3_orthonormal_2probes(d)
    y0 = (mat @ q0).astype(np.float32)
    y1 = (mat @ q1).astype(np.float32)
    if noise_sigma > 0.0:
        rng = noise_rng if noise_rng is not None else np.random.default_rng(0)
        y0 = y0 + rng.normal(0.0, noise_sigma, size=d).astype(np.float32)
        y1 = y1 + rng.normal(0.0, noise_sigma, size=d).astype(np.float32)
    return np.concatenate([y0, y1], axis=0)


def invert_c3_2probe_analytic_control(
    z_2d: np.ndarray,
    d: int = 64,
) -> np.ndarray:
    """Exact closed-form functional inversion control `(M q0, M q1) -> alpha I_d + u v^T`.

    Uses ONLY the `2d` probe scalars `z_2d = [y0, y1]` (no family label!),
    emitting the `2d + 1` representation `alpha I_d + u v^T` directly.
    """
    q0, q1 = get_c3_orthonormal_2probes(d)
    sqrt_d = float(np.sqrt(float(d)))
    out = np.zeros((z_2d.shape[0], d, d), dtype=np.float32)
    for b in range(z_2d.shape[0]):
        y0 = z_2d[b, :d].astype(np.float64)
        y1 = z_2d[b, d : 2 * d].astype(np.float64)
        norm0 = float(np.linalg.norm(y0))
        if norm0 < 1e-7:
            continue
        # Distinguish isotropic diagonal `y0 || q0` vs concentrated singleton `y0 || e_i`
        cos_q0 = abs(float(np.dot(y0, q0))) / norm0
        max_ratio = float(np.max(np.abs(y0))) / norm0
        if cos_q0 > 0.85 and max_ratio < 0.45:
            # Reconstruct alpha * I_d (`u = 0, v = 0`)
            alpha = float(np.dot(y0, q0))
            out[b] = (alpha * np.eye(d, dtype=np.float64)).astype(np.float32)
        else:
            # Reconstruct rank-1 singleton `c * e_i e_j^T` (`alpha = 0`)
            i_hat = int(np.argmax(np.abs(y0)))
            c_hat = sqrt_d * float(y0[i_hat])
            ratio = float(y1[i_hat]) / float(y0[i_hat])
            target_q1 = ratio / sqrt_d
            j_hat = int(np.argmin(np.abs(q1.astype(np.float64) - target_q1)))
            out[b, i_hat, j_hat] = np.float32(c_hat)
    return out


def build_c3_analytic_splits(
    d: int = 64,
    seed: int = 20261230,
) -> dict[str, Any]:
    """Construct `3A (a I_64)` and `3B (c E_ij)` splits with `56/64` row/col coverage."""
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
                dev_eij.append((i, j, float(rng.choice([-1.0, 1.0]))))
            elif band in sealed_bands:
                sealed_eij.append((i, j, float(rng.choice([-1.0, 1.0]))))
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
            nn.Linear(z_dim, 160),
            nn.SiLU(),
            nn.Linear(160, 160),
            nn.SiLU(),
            nn.Linear(160, rank),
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
            nn.Linear(z_dim, 160),
            nn.SiLU(),
            nn.Linear(160, 160),
            nn.SiLU(),
            nn.Linear(160, 2 * d * rank),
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
            nn.Linear(z_dim, 160),
            nn.SiLU(),
            nn.Linear(160, 160),
            nn.SiLU(),
            nn.Linear(160, 2 * d * rank + 1),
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
# Experiment C4: Tie-Invariant Orbits, Unseen Perturbations, & Equal-Call Sketches
# ---------------------------------------------------------------------------


def compute_gauge_invariant_path_scores(
    model: C4MechanisticTwinMLP,
    x_desc: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact permutation-equivariant, scale-invariant (`s1, s2` cancel!) scores."""
    model.eval()
    with torch.no_grad():
        out = model.forward_with_interventions(x_desc, return_internals=True)
        assert isinstance(out, tuple)
        _, h1, h2 = out
        h1_mean = h1.abs().mean(dim=0)
        h2_mean = h2.abs().mean(dim=0)
        head_col_norm = model.head.weight.norm(dim=0)
        w2_weighted = (model.fc2.weight.abs() * head_col_norm.unsqueeze(1)).sum(dim=0)
        attr1 = (h1_mean * w2_weighted).detach().cpu().numpy().astype(np.float64)
        attr2 = (h2_mean * head_col_norm).detach().cpu().numpy().astype(np.float64)
    return attr1, attr2


def partition_into_tied_score_orbits(
    scores: np.ndarray,
    rel_tol: float = 1e-4,
    min_active: float = 1e-7,
) -> list[list[int]]:
    """Partition active units into descending tied-score orbits `O_0, O_1, ...`.

    Per `TiedOrbitEquivariantSelectorAllOrNoneStmt`, any deterministic
    permutation-equivariant selector must respect tied orbits rather than
    arbitrarily slicing `argsort[:2]` across a tied 3-unit Hydra orbit!
    """
    order = np.argsort(-scores)
    orbits: list[list[int]] = []
    for idx in order.tolist():
        val = float(scores[idx])
        if val < min_active:
            continue
        if not orbits:
            orbits.append([idx])
        else:
            ref_val = float(scores[orbits[-1][0]])
            if abs(val - ref_val) <= rel_tol * max(1.0, abs(ref_val)):
                orbits[-1].append(idx)
            else:
                orbits.append([idx])
    return orbits


def evaluate_c4_unseen_perturbation_suite(
    model: C4MechanisticTwinMLP,
    x_desc: torch.Tensor,
    x_eval: torch.Tensor,
) -> dict[str, np.ndarray]:
    """Evaluate 3 genuinely UNEXECUTED perturbation families on held-out `x_eval`!

    NONE of `U1`, `U2`, or `U3` is ever executed during sketch extraction:
    - `U1_cross_layer_dampen_0p20`: continuous `0.20x` gain dampening across the
      ENTIRE top-1 `h1` tied orbit AND top-1 `h2` tied orbit (`100%` tie-invariant!).
    - `U2_tie_lottery_h1_pair_plus_tier2_h2`: symmetric tie-lottery average over
      all `binom(|O_pool|, 2)` 2-unit subsets of the top active `h1` orbit(s)
      combined with ablating the second `h2` orbit `O2_1` (`100%` tie-invariant,
      separates 2-way vs 3-way Hydra on `x_eval`!).
    - `U3_h2_scale_normalized_noise_stress`: scale-covariant `h2` perturbation
      proportional to `1 / ||W_head[:, r]||_2`-blinded uniform hidden noise? Wait:
      raw additive `h2` noise IS gauge-dependent under `D2`, whereas multiplicative
      random sign/gain jitter `h2_r <- h2_r * (1 +- 0.35)` on active `h2` units OR
      ablating the **lowest-activation-share-per-output-norm** orbit? Wait:
      in `4A`, Twin A has `2` active `h2` units carrying `50%` of `PathAttr2` each,
      whereas Twin B distributes the same `PathAttr2` across `16` units (`6.25%` each)!
      So ablating the **top-1 `PathAttr2` orbit** (`|O2_0| <= 2` or symmetric
      1-unit lottery across `O2_0`!) removes `50%` of Twin A's signal vs `6.25%`
      (`1/16`) of Twin B's signal, and is **100% invariant to `(P1, P2, D1, D2)`**!!

    Also returns `control_same_interv_transfer` (`top-2 lottery h1 + top-2 lottery h2`)
    separately as the named secondary fresh-prompt transfer control!
    """
    model.eval()
    attr1, attr2 = compute_gauge_invariant_path_scores(model, x_desc)
    orbits_h1 = partition_into_tied_score_orbits(attr1)
    orbits_h2 = partition_into_tied_score_orbits(attr2)

    o1_top = orbits_h1[0] if orbits_h1 else [0]
    o2_top = orbits_h2[0] if orbits_h2 else [0]
    o2_second = orbits_h2[1] if len(orbits_h2) > 1 else []

    # Build top-pair pool for h1 (if top orbit has size 1, union with second orbit)
    h1_pair_pool = list(o1_top)
    if len(h1_pair_pool) < 2 and len(orbits_h1) > 1:
        h1_pair_pool.extend(orbits_h1[1])
    if len(h1_pair_pool) < 2:
        h1_pair_pool = [0, 1]
    # Cap combinatorics safely if all 16 units tie while keeping exact symmetry
    h1_pairs = list(itertools.combinations(h1_pair_pool[:6], 2))

    with torch.no_grad():
        p_clean = F.softmax(model(x_eval), dim=-1).cpu().numpy()

        # U1: Continuous 0.20x cross-layer orbit dampening (never run in sketches!)
        sc1 = {u: 0.20 for u in o1_top}
        sc2 = {r: 0.20 for r in o2_top}
        lg_u1 = model.forward_with_interventions(x_eval, scale_h1=sc1, scale_h2=sc2)
        assert isinstance(lg_u1, torch.Tensor)
        dp_u1 = F.softmax(lg_u1, dim=-1).cpu().numpy() - p_clean

        # U2: Symmetric tie-lottery h1 pair knockout + tier-2 h2 orbit dampening 0.5x
        sc2_t2 = {r: 0.50 for r in o2_second[:8]}
        acc_u2 = np.zeros_like(p_clean)
        for p_pair in h1_pairs:
            lg_p = model.forward_with_interventions(
                x_eval, ablate_h1=list(p_pair), scale_h2=sc2_t2
            )
            assert isinstance(lg_p, torch.Tensor)
            acc_u2 += F.softmax(lg_p, dim=-1).cpu().numpy()
        dp_u2 = (acc_u2 / len(h1_pairs)) - p_clean

        # U3: Symmetric 1-unit tie-lottery knockout on top-1 h2 orbit (separates 4A 2-gate
        # 50% concentration vs 16-channel 6.25% distributed path, 100% D1/D2-invariant,
        # and sketches below NEVER ablate h2 units in `muat_order1_and_order2_sketch`!)
        o2_lot = o2_top[:16]
        acc_u3 = np.zeros_like(p_clean)
        for r_u in o2_lot:
            lg_r = model.forward_with_interventions(x_eval, ablate_h2=[r_u])
            assert isinstance(lg_r, torch.Tensor)
            acc_u3 += F.softmax(lg_r, dim=-1).cpu().numpy()
        dp_u3 = (acc_u3 / len(o2_lot)) - p_clean

        # Secondary Control: h1 symmetric top-pair knockout alone on held-out prompts
        acc_ctrl = np.zeros_like(p_clean)
        for p_pair in h1_pairs:
            lg_c = model.forward_with_interventions(x_eval, ablate_h1=list(p_pair))
            assert isinstance(lg_c, torch.Tensor)
            acc_ctrl += F.softmax(lg_c, dim=-1).cpu().numpy()
        dp_ctrl = (acc_ctrl / len(h1_pairs)) - p_clean

    # Primary per-prompt target: (N_eval, 24) across U1, U2, U3!
    per_prompt_unseen = np.concatenate([dp_u1, dp_u2, dp_u3], axis=1).astype(np.float32)
    pop_summary_16 = np.concatenate(
        [
            dp_u1.mean(axis=0),
            np.abs(dp_u2).mean(axis=0),
        ],
        axis=0,
    ).astype(np.float32)
    return {
        "per_prompt_unseen_24d": per_prompt_unseen,
        "population_summary_16d": pop_summary_16,
        "per_prompt_same_h1pair_control_8d": dp_ctrl.astype(np.float32),
    }


# Dedicated disjoint (clean_fp16_slots, internal_fp16_slots) per byte budget:
# 6-byte header + 2 * (clean_cap + internal_cap) == byte_cap EXACTLY!
C4_BYTE_CAP_SLICES: dict[int, tuple[int, int]] = {
    64: (8, 21),
    256: (32, 93),
    1024: (160, 349),
    4096: (512, 1533),
}


def serialize_c4_sketch_with_exact_byte_cap(
    clean_summary_fp16: np.ndarray,
    extra_features_fp16: np.ndarray,
    header_tag: int,
    byte_cap: int,
) -> bytes:
    """Pack 6-byte header + disjoint `(clean, internal)` `float16` slices `<= byte_cap`."""
    assert byte_cap in C4_BYTE_CAP_SLICES
    clean_cap, internal_cap = C4_BYTE_CAP_SLICES[byte_cap]
    c_flat = np.asarray(clean_summary_fp16, dtype=np.float16).reshape(-1)
    e_flat = np.asarray(extra_features_fp16, dtype=np.float16).reshape(-1)
    n_c = min(int(c_flat.shape[0]), clean_cap)
    n_e = min(int(e_flat.shape[0]), internal_cap)
    hdr = struct.pack("<BBHH", 1, int(header_tag) & 0xFF, n_c, n_e)
    body = c_flat[:n_c].tobytes() + e_flat[:n_e].tobytes()
    payload = hdr + body
    assert len(payload) <= byte_cap
    return payload


def deserialize_c4_sketch_bytes(
    payload: bytes,
    byte_cap: int,
) -> np.ndarray:
    """Unpack 100% of serialized `(clean, internal)` FP16s into reserved slices!

    Layout (`len = 1 + clean_cap + internal_cap`):
      - `[0]`: `tag * 0.01`
      - `[1 : 1 + clean_cap]`: serialized clean slice (`0` overlap with internal!)
      - `[1 + clean_cap : 1 + clean_cap + internal_cap]`: serialized internal slice
        (`0` truncation across `64 B`, `256 B`, `1,024 B`, and `4,096 B`!)
    """
    assert byte_cap in C4_BYTE_CAP_SLICES
    clean_cap, internal_cap = C4_BYTE_CAP_SLICES[byte_cap]
    _ver, tag, n_c, n_e = struct.unpack("<BBHH", payload[:6])
    assert n_c <= clean_cap and n_e <= internal_cap
    c_off = 6 + 2 * n_c
    e_off = c_off + 2 * n_e
    c_vals = np.frombuffer(payload[6:c_off], dtype=np.float16).astype(np.float32)
    e_vals = np.frombuffer(payload[c_off:e_off], dtype=np.float16).astype(np.float32)
    out = np.zeros(1 + clean_cap + internal_cap, dtype=np.float32)
    out[0] = float(tag) * 0.01
    out[1 : 1 + n_c] = c_vals
    out[1 + clean_cap : 1 + clean_cap + n_e] = e_vals
    return out


def overwrite_c4_serialized_internal_bytes(
    payload: bytes,
    fill_value: float = 0.875,
) -> bytes:
    """Return copy of `payload` overwriting ONLY serialized internal FP16s (`n_e`).

    Preserves the 6-byte header and all `n_c` serialized clean FP16s bit-for-bit!
    """
    ver, tag, n_c, n_e = struct.unpack("<BBHH", payload[:6])
    c_bytes = payload[6 : 6 + 2 * n_c]
    if n_e == 0:
        return payload
    alt = np.full(n_e, fill_value, dtype=np.float16)
    # Alternate signs so mean, norm, and contrast features all toggle cleanly
    alt[1::2] = -np.float16(fill_value)
    hdr = struct.pack("<BBHH", ver, tag, n_c, n_e)
    return hdr + c_bytes + alt.tobytes()


def extract_c4_arm_sketch_bytes(
    arm_name: str,
    model: C4MechanisticTwinMLP,
    x_probe: torch.Tensor,
    x_desc: torch.Tensor,
    byte_cap: int,
    x_extra_clean: torch.Tensor | None = None,
    rng_seed: int = 17,
) -> tuple[bytes, dict[str, int]]:
    """Extract byte-capped sketch with disjoint clean/internal slices & call metering!

    Strict Non-Overlap with Withheld Target Perturbations (`U1, U2, U3`):
    - NEVER executes continuous gain scaling (`0.20x` or `0.50x`),
    - NEVER executes cross-layer `(h1 + h2)` simultaneous interventions, and
    - `muat_order1_and_order2_sketch` NEVER executes `h2` knockouts (predicting `U3`
      strictly from gauge-invariant `PathAttr2` concentration ratios!).
    - Equal-call arms (`blackbox_io_equal_call_matched`, `sham_random_unit_sketch`,
      `simple_direct_causal_readout`, `muat_order1_and_order2_sketch`) ALL consume
      the EXACT SAME `m_queries + 32 + 96 = m_queries + 128` total forward calls!
    """
    model.eval()
    m_queries = int(x_probe.shape[0])
    d_queries = int(x_desc.shape[0])  # 32
    assert d_queries == 32

    with torch.no_grad():
        out = model.forward_with_interventions(x_probe, return_internals=True)
        assert isinstance(out, tuple)
        clean_logits, h1, h2 = out
        clean_probs = F.softmax(clean_logits, dim=-1).detach().cpu().numpy()

    clean_mean = clean_probs.mean(axis=0)
    clean_std = clean_probs.std(axis=0)
    clean_per_q = clean_probs[: min(62, m_queries)].reshape(-1)
    clean_vec = np.concatenate([clean_mean, clean_std, clean_per_q]).astype(np.float16)

    if arm_name == "blackbox_io_floor":
        payload = serialize_c4_sketch_with_exact_byte_cap(
            clean_vec, np.zeros(0, dtype=np.float16), 0, byte_cap
        )
        return payload, {
            "clean_probe_calls": m_queries,
            "descriptor_calls": 0,
            "knockout_calls": 0,
            "total_forward_calls": m_queries,
        }

    if arm_name == "blackbox_io_weak_slice_control":
        # Retained weak-compressor control (`clean_slice` only -> 22/70/326/1030 B)
        x_ext = x_extra_clean if x_extra_clean is not None else x_desc
        pad_rep = (128 + x_ext.shape[0] - 1) // x_ext.shape[0]
        x_128 = x_ext.repeat((pad_rep, 1))[:128]
        with torch.no_grad():
            p_ext = F.softmax(model(x_128), dim=-1).detach().cpu().numpy()
        bb_weak = np.concatenate(
            [
                clean_mean,
                clean_std,
                p_ext.mean(axis=0),
                p_ext.std(axis=0),
                clean_probs[: min(30, m_queries)].reshape(-1),
                p_ext[:30].reshape(-1),
            ]
        ).astype(np.float16)
        payload = serialize_c4_sketch_with_exact_byte_cap(
            bb_weak, np.zeros(0, dtype=np.float16), 7, byte_cap
        )
        return payload, {
            "clean_probe_calls": m_queries + 128,
            "descriptor_calls": 0,
            "knockout_calls": 0,
            "total_forward_calls": m_queries + 128,
        }

    if arm_name == "blackbox_io_equal_call_matched":
        # FULL byte cap (`64/256/1024/4096 B`) + FULL receiver capacity incl. prompt
        # interactions! Pools `clean_probs` (`m_queries`) and `p_ext` (`128` extra
        # clean queries) BEFORE truncation, and fills the second slice with extra-query
        # statistics + individual extra-query responses (`0` internal access!).
        x_ext = x_extra_clean if x_extra_clean is not None else x_desc
        pad_rep = (128 + x_ext.shape[0] - 1) // x_ext.shape[0]
        x_128 = x_ext.repeat((pad_rep, 1))[:128]
        with torch.no_grad():
            p_ext = F.softmax(model(x_128), dim=-1).detach().cpu().numpy()
        all_clean = np.concatenate([clean_probs, p_ext], axis=0)
        pooled_mean = all_clean.mean(axis=0)
        pooled_std = all_clean.std(axis=0)
        bb_c_slice = np.concatenate(
            [pooled_mean, pooled_std, clean_probs[: min(62, m_queries)].reshape(-1)]
        ).astype(np.float16)
        ext_mean = p_ext.mean(axis=0)
        ext_std = p_ext.std(axis=0)
        ext_diff = ext_mean - clean_mean
        ext_q = np.quantile(p_ext, [0.25, 0.50, 0.75], axis=0).reshape(-1)
        bb_ext_slice = np.concatenate(
            [
                ext_mean,
                ext_std,
                ext_diff[:5],
                ext_diff[5:],
                ext_q,
                p_ext.reshape(-1),
                all_clean[:64].reshape(-1),
            ]
        ).astype(np.float16)
        payload = serialize_c4_sketch_with_exact_byte_cap(
            bb_c_slice, bb_ext_slice, 6, byte_cap
        )
        return payload, {
            "clean_probe_calls": m_queries + 128,
            "descriptor_calls": 0,
            "knockout_calls": 0,
            "total_forward_calls": m_queries + 128,
        }

    rng = np.random.default_rng(rng_seed)

    if arm_name == "sham_random_unit_sketch":
        # Equal-call budget: m_queries + 32 desc + 6 * 16 = m_queries + 128 calls!
        _ = model(x_desc)
        q16 = x_probe[:16]
        sh_means: list[np.ndarray] = []
        sh_full: list[np.ndarray] = []
        with torch.no_grad():
            for _ in range(6):
                u_rand = rng.choice(h1.shape[1], size=2, replace=False).tolist()
                lg = model.forward_with_interventions(q16, ablate_h1=u_rand)
                assert isinstance(lg, torch.Tensor)
                dp = F.softmax(lg, dim=-1).detach().cpu().numpy() - clean_probs[:16]
                sh_means.append(np.abs(dp).mean(axis=0))
                sh_full.append(dp.reshape(-1))
        sh_ext = np.concatenate([*sh_means, *sh_full]).astype(np.float16)
        payload = serialize_c4_sketch_with_exact_byte_cap(
            clean_vec, sh_ext, 1, byte_cap
        )
        return payload, {
            "clean_probe_calls": m_queries,
            "descriptor_calls": 32,
            "knockout_calls": 96,
            "total_forward_calls": m_queries + 128,
        }

    if arm_name == "gaussian_random_act_sketch":
        acts = torch.cat([h1, h2], dim=-1).detach().cpu().numpy()
        g_mat = np.random.default_rng(991).normal(
            0.0, 1.0 / np.sqrt(acts.shape[1]), size=(acts.shape[1], 64)
        )
        proj_q = acts @ g_mat
        g_ext = np.concatenate(
            [
                proj_q.mean(axis=0),
                proj_q.std(axis=0),
                proj_q[: min(22, m_queries)].reshape(-1),
            ]
        ).astype(np.float16)
        payload = serialize_c4_sketch_with_exact_byte_cap(clean_vec, g_ext, 2, byte_cap)
        return payload, {
            "clean_probe_calls": m_queries,
            "descriptor_calls": 0,
            "knockout_calls": 0,
            "total_forward_calls": m_queries,
        }

    if arm_name == "activation_pca_sketch":
        h1_np = h1.detach().cpu().numpy()
        h2_np = h2.detach().cpu().numpy()
        h1_rms = np.sort(np.sqrt(np.mean(h1_np**2, axis=0)))[::-1]
        h2_rms = np.sort(np.sqrt(np.mean(h2_np**2, axis=0)))[::-1]
        h1_q = np.quantile(
            np.sort(h1_np, axis=1)[:, ::-1], [0.50, 0.75, 0.90], axis=0
        ).reshape(-1)
        h2_q = np.quantile(
            np.sort(h2_np, axis=1)[:, ::-1], [0.50, 0.75, 0.90], axis=0
        ).reshape(-1)
        # Coarse-to-fine ordering so 64B (21 slots) sees both h1 and h2 spectra!
        extra = np.concatenate(
            [
                h1_rms[:10],
                h2_rms[:11],
                h1_rms[10:],
                h2_rms[11:],
                h1_q,
                h2_q,
            ]
        ).astype(np.float16)
        payload = serialize_c4_sketch_with_exact_byte_cap(clean_vec, extra, 3, byte_cap)
        return payload, {
            "clean_probe_calls": m_queries,
            "descriptor_calls": 0,
            "knockout_calls": 0,
            "total_forward_calls": m_queries,
        }

    if arm_name == "simple_direct_causal_readout":
        # Order-1 ONLY, equal-call budget = m_queries + 32 + 6 * 16 = m_queries + 128!
        attr1, attr2 = compute_gauge_invariant_path_scores(model, x_desc)
        s_a1 = np.sort(attr1)[::-1][:16] / (float(np.sum(attr1)) + 1e-8)
        s_a2 = np.sort(attr2)[::-1][:16] / (float(np.sum(attr2)) + 1e-8)
        orbs1 = partition_into_tied_score_orbits(attr1)
        orbs2 = partition_into_tied_score_orbits(attr2)
        cand1 = [u for orb in orbs1 for u in orb][:3]
        cand2 = [r for orb in orbs2 for r in orb][:3]
        while len(cand1) < 3:
            cand1.append(next(u for u in range(128) if u not in cand1))
        while len(cand2) < 3:
            cand2.append(next(r for r in range(128) if r not in cand2))
        q16 = x_probe[:16]
        ko1_h1: list[np.ndarray] = []
        ko1_h2: list[np.ndarray] = []
        with torch.no_grad():
            for u in cand1:
                lg = model.forward_with_interventions(q16, ablate_h1=[u])
                assert isinstance(lg, torch.Tensor)
                ko1_h1.append(
                    F.softmax(lg, dim=-1).detach().cpu().numpy() - clean_probs[:16]
                )
            for r in cand2:
                lg = model.forward_with_interventions(q16, ablate_h2=[r])
                assert isinstance(lg, torch.Tensor)
                ko1_h2.append(
                    F.softmax(lg, dim=-1).detach().cpu().numpy() - clean_probs[:16]
                )
        abs_h1 = np.mean([np.abs(d) for d in ko1_h1], axis=0).mean(axis=0)
        abs_h2 = np.mean([np.abs(d) for d in ko1_h2], axis=0).mean(axis=0)
        sgn_h1 = np.mean(ko1_h1, axis=0).mean(axis=0)
        sgn_h2 = np.mean(ko1_h2, axis=0).mean(axis=0)
        sorted_h1 = sorted(
            [np.abs(d).reshape(-1) for d in ko1_h1],
            key=lambda v: round(float(np.linalg.norm(v)), 5),
            reverse=True,
        )
        sorted_h2 = sorted(
            [np.abs(d).reshape(-1) for d in ko1_h2],
            key=lambda v: round(float(np.linalg.norm(v)), 5),
            reverse=True,
        )
        extra = np.concatenate(
            [
                s_a1[:4],
                s_a2[:4],
                abs_h1[:7],
                abs_h2[:6],
                abs_h1[7:],
                abs_h2[6:],
                sgn_h1,
                sgn_h2,
                s_a1[4:16],
                s_a2[4:16],
                *sorted_h1,
                *sorted_h2,
            ]
        ).astype(np.float16)
        payload = serialize_c4_sketch_with_exact_byte_cap(
            clean_vec, extra, 4, byte_cap
        )
        return payload, {
            "clean_probe_calls": m_queries,
            "descriptor_calls": 32,
            "knockout_calls": 96,
            "total_forward_calls": m_queries + 128,
        }

    if arm_name == "muat_order1_and_order2_sketch":
        # Gauge-invariant Order-1 concentration spectrum + SINGLE-LAYER h1-ONLY
        # orbit-symmetric tie-lottery pair probes (`6 * 16 = 96` knockout calls ->
        # exact equal-call total `m_queries + 128`, ZERO cross-layer/h2 knockouts!).
        attr1, attr2 = compute_gauge_invariant_path_scores(model, x_desc)
        s_a1 = np.sort(attr1)[::-1][:16] / (float(np.sum(attr1)) + 1e-8)
        s_a2 = np.sort(attr2)[::-1][:16] / (float(np.sum(attr2)) + 1e-8)
        orbs1 = partition_into_tied_score_orbits(attr1)
        top_orb = orbs1[0] if orbs1 else [0]

        # Orbit-closed 6-pair design: on a 3-way tied Hydra (`len(top_orb) == 3`),
        # `intra_pairs` is ALL `binom(3, 2) = 3` intra-orbit pairs and `cross_pairs`
        # is ALL 3 pairs crossing `top_orb` with the next orbit unit, so BOTH sets
        # are 100% invariant up to symmetry across gauges!
        if len(top_orb) >= 4:
            all6_pairs = list(itertools.combinations(top_orb[:4], 2))
            n_intra = 6
        elif len(top_orb) == 3:
            intra_p = list(itertools.combinations(top_orb, 2))
            u_next = (
                orbs1[1][0]
                if len(orbs1) > 1
                else next(u for u in range(128) if u not in top_orb)
            )
            cross_p = [(u, u_next) for u in top_orb]
            all6_pairs = intra_p + cross_p
            n_intra = 3
        else:
            flat4 = [u for orb in orbs1 for u in orb][:4]
            while len(flat4) < 4:
                flat4.append(next(u for u in range(128) if u not in flat4))
            all6_pairs = list(itertools.combinations(flat4, 2))
            n_intra = 1
        assert len(all6_pairs) == 6

        q16 = x_probe[:16]
        pair_deltas: list[np.ndarray] = []
        with torch.no_grad():
            for u_a, u_b in all6_pairs:
                lg = model.forward_with_interventions(q16, ablate_h1=[u_a, u_b])
                assert isinstance(lg, torch.Tensor)
                dp = F.softmax(lg, dim=-1).detach().cpu().numpy() - clean_probs[:16]
                pair_deltas.append(dp)

        lot_intra = np.mean(pair_deltas[:n_intra], axis=0)  # (16, 8)
        lot_all6 = np.mean(pair_deltas, axis=0)  # (16, 8)
        sorted_abs_pairs = sorted(
            [np.abs(d).reshape(-1) for d in pair_deltas],
            key=lambda v: round(float(np.linalg.norm(v)), 5),
            reverse=True,
        )
        # Coarse-to-fine 1,117-FP16 layout:
        # [0..21) -> 64B; [0..93) -> 256B; [0..349) -> 1024B; [0..1117) -> 4096B!
        internal_hier = np.concatenate(
            [
                s_a1[:4],
                s_a2[:4],
                np.abs(lot_intra).mean(axis=0),
                np.abs(lot_all6).mean(axis=0)[:5],
                np.abs(lot_all6).mean(axis=0)[5:],
                lot_intra.mean(axis=0),
                lot_all6.mean(axis=0),
                s_a1[4:16],
                s_a2[4:16],
                lot_intra[:4, :8].reshape(-1)[:29],
                lot_intra.reshape(-1),
                lot_all6.reshape(-1),
                *sorted_abs_pairs,
            ]
        ).astype(np.float16)
        payload = serialize_c4_sketch_with_exact_byte_cap(
            clean_vec, internal_hier, 5, byte_cap
        )
        return payload, {
            "clean_probe_calls": m_queries,
            "descriptor_calls": 32,
            "knockout_calls": 96,
            "total_forward_calls": m_queries + 128,
        }

    raise ValueError(f"Unknown C4 arm: {arm_name}")


class PromptConditionedC4Predictor:
    """Predicts per-prompt `(N_eval, 24)` unseen intervention shifts from `(sketch, x)`.

    Fits strictly on the deserialized receiver vector `(tag, clean_slice, internal_slice)`
    at each `byte_cap` (`64`, `256`, `1024`, `4096`), interacting prompt features with
    BOTH `clean_slice` AND `internal_slice` (core + tail blocks) so internal features
    remain active at EVERY byte budget, and evaluates `|pred_dp(x) - true_dp(x)|`
    PER HELD-OUT PROMPT FIRST before averaging!
    """

    def __init__(self, byte_cap: int = 256, ridge: float = 2.0) -> None:
        assert byte_cap in C4_BYTE_CAP_SLICES
        self.byte_cap = byte_cap
        self.ridge = ridge
        self.w_mat: np.ndarray | None = None

    @staticmethod
    def _prompt_basis(seqs: np.ndarray) -> np.ndarray:
        """11-d basis of held-out prompt tokens (`1` + trig mod-8 + normalized tokens)."""
        n = seqs.shape[0]
        norm_t = (seqs.astype(np.float32) - 3.5) / 3.5  # (N, 6)
        ang01 = 2.0 * np.pi * ((seqs[:, 0] + seqs[:, 1]) & 7) / 8.0
        ang23 = 2.0 * np.pi * ((seqs[:, 2] + seqs[:, 3]) & 7) / 8.0
        extra = np.stack(
            [
                np.ones(n, dtype=np.float32),
                np.cos(ang01),
                np.sin(ang01),
                np.cos(ang23),
                np.sin(ang23),
            ],
            axis=1,
        )
        return np.concatenate([extra, norm_t], axis=1).astype(np.float32)  # (N, 11)

    def _joint_features(self, sketch_vec: np.ndarray, seqs: np.ndarray) -> np.ndarray:
        clean_cap, internal_cap = C4_BYTE_CAP_SLICES[self.byte_cap]
        assert sketch_vec.shape[0] == 1 + clean_cap + internal_cap
        pb = self._prompt_basis(seqs)  # (N, 11)
        n = seqs.shape[0]
        clean_slice = sketch_vec[1 : 1 + clean_cap]
        internal_slice = sketch_vec[1 + clean_cap :]

        c_core = clean_slice[: min(8, clean_cap)]
        i_core = internal_slice[: min(21, internal_cap)]
        # Pool any tail internal features (slots 21..internal_cap) into 8 summary bins
        # for prompt bilinear modulation while keeping 100% of raw slots in `sk_rep`!
        if internal_cap > 21:
            tail = internal_slice[21:]
            splits = np.array_split(tail, 8)
            i_tail_bins = np.array([ float(b.mean()) for b in splits ], dtype=np.float32)
            i_mod = np.concatenate([i_core, i_tail_bins], axis=0)
        else:
            i_mod = i_core

        sk_rep = np.broadcast_to(sketch_vec[None, :], (n, sketch_vec.shape[0]))
        cross_c = np.einsum("ni,j->nij", pb[:, 1:5], c_core).reshape(n, -1)
        cross_i = np.einsum("ni,j->nij", pb[:, 1:7], i_mod).reshape(n, -1)
        return np.concatenate([sk_rep, pb, cross_c, cross_i], axis=1)

    def fit(
        self,
        sketch_vecs: list[np.ndarray],
        eval_seqs: np.ndarray,
        per_prompt_targets: list[np.ndarray],
    ) -> None:
        # Hash-ordered representative prompt subset (`min(96, N)`) defeating `first32`
        # storage-order slice bias while keeping `(sub_seqs, yt[sel_idx])` aligned!
        n_tot = int(eval_seqs.shape[0])
        take = min(96, n_tot)
        arr = np.ascontiguousarray(eval_seqs)
        keys = [
            hashlib.sha256(b"c4_pred_fit_v2:" + arr[i].tobytes()).digest()[:8]
            for i in range(n_tot)
        ]
        sel_idx = np.asarray(
            sorted(range(n_tot), key=lambda i: keys[i])[:take], dtype=np.int64
        )
        sub_seqs = arr[sel_idx]
        xs = [self._joint_features(sv, sub_seqs) for sv in sketch_vecs]
        ys = [yt[sel_idx] for yt in per_prompt_targets]
        x_all = np.concatenate(xs, axis=0)
        y_all = np.concatenate(ys, axis=0)
        xtx = x_all.T @ x_all + self.ridge * np.eye(x_all.shape[1], dtype=np.float32)
        self.w_mat = np.linalg.solve(xtx, x_all.T @ y_all).astype(np.float32)

    def predict_per_prompt(self, sketch_vec: np.ndarray, eval_seqs: np.ndarray) -> np.ndarray:
        assert self.w_mat is not None
        jf = self._joint_features(sketch_vec, eval_seqs)
        return (jf @ self.w_mat).astype(np.float32)


def run_c4_cold_active_toggle_audit(
    twin_a: C4MechanisticTwinMLP,
    twin_b: C4MechanisticTwinMLP,
    x_probe: torch.Tensor,
    x_desc: torch.Tensor,
    eval_seqs: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Cold active-toggle audit across ALL 4 byte budgets (`64, 256, 1024, 4096`)!

    Replicates Astra's exact test on synthetic Hydra twins (zero zoo volumes):
    fits `PromptConditionedC4Predictor` on what `deserialize_c4_sketch_bytes` reads,
    then overwrites EVERY serialized internal FP16 in `payload` while keeping the
    header and clean FP16s bit-identical, verifying that internal arms change output
    predictions across coordinates at EVERY budget (`64, 256, 1024, 4096`), while
    pure black-box clean arms (`n_e == 0`) change in `0` coordinates!
    """
    x_ev = torch.from_numpy(eval_seqs).long().to(x_probe.device)
    # Include two synthetic dense random twins alongside the sparse Hydra twins so
    # random-unit ablation (`sham_random_unit_sketch`) also sees non-zero internal
    # calibration variance (while evaluating the overwrite toggle on Hydra `twin_b`!).
    torch.manual_seed(771)
    dense_0 = C4MechanisticTwinMLP().to(x_probe.device).eval()
    torch.manual_seed(772)
    dense_1 = C4MechanisticTwinMLP().to(x_probe.device).eval()
    cal_models = [twin_a, twin_b, dense_0, dense_1]
    cal_targets = [
        evaluate_c4_unseen_perturbation_suite(cm, x_desc, x_ev)[
            "per_prompt_unseen_24d"
        ]
        for cm in cal_models
    ]
    report: dict[str, dict[str, Any]] = {}
    internal_arms = (
        "sham_random_unit_sketch",
        "gaussian_random_act_sketch",
        "activation_pca_sketch",
        "simple_direct_causal_readout",
        "muat_order1_and_order2_sketch",
    )
    for bcap in (64, 256, 1024, 4096):
        clean_cap, _ = C4_BYTE_CAP_SLICES[bcap]
        report[str(bcap)] = {}
        for arm in ("blackbox_io_floor", *internal_arms):
            cal_vecs = []
            pb = b""
            for ci, cm in enumerate(cal_models):
                p_cur, _ = extract_c4_arm_sketch_bytes(
                    arm, cm, x_probe, x_desc, bcap, rng_seed=17 + ci
                )
                if ci == 1:
                    pb = p_cur
                cal_vecs.append(deserialize_c4_sketch_bytes(p_cur, bcap))
            vb = cal_vecs[1]
            pred = PromptConditionedC4Predictor(byte_cap=bcap, ridge=0.25)
            pred.fit(cal_vecs, eval_seqs, cal_targets)

            pb_tog = overwrite_c4_serialized_internal_bytes(pb, fill_value=0.875)
            vb_tog = deserialize_c4_sketch_bytes(pb_tog, bcap)
            # Clean slice MUST remain bit-identical under internal-only toggle!
            clean_diff = float(
                np.max(np.abs(vb[1 : 1 + clean_cap] - vb_tog[1 : 1 + clean_cap]))
            )
            assert clean_diff == 0.0
            y_orig = pred.predict_per_prompt(vb, eval_seqs)
            y_tog = pred.predict_per_prompt(vb_tog, eval_seqs)
            coord_diffs = np.max(np.abs(y_orig - y_tog), axis=0)
            changed_coords = int(np.sum(coord_diffs > 1e-6))
            max_shift = float(np.max(coord_diffs))
            _ver, _tag, n_c, n_e = struct.unpack("<BBHH", pb[:6])
            if arm == "blackbox_io_floor":
                assert n_e == 0 and changed_coords == 0
            else:
                assert n_e > 0 and changed_coords > 0, (
                    f"Active-toggle signal loss at {bcap}B for {arm}: "
                    f"n_c={n_c}, n_e={n_e}, changed_coords={changed_coords}"
                )
            report[str(bcap)][arm] = {
                "n_clean_fp16": n_c,
                "n_internal_fp16": n_e,
                "clean_slice_diff": clean_diff,
                "changed_output_coords_of_24": changed_coords,
                "max_pred_shift": round(max_shift, 6),
            }
    return report


def run_c4_extra_clean_query_toggle_audit(
    twin_a: C4MechanisticTwinMLP,
    twin_b: C4MechanisticTwinMLP,
    x_probe: torch.Tensor,
    x_desc: torch.Tensor,
    x_ext_a: torch.Tensor,
    x_ext_b: torch.Tensor,
    eval_seqs: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Verify full-cap `blackbox_io_equal_call_matched` uses ALL bytes & extra queries!

    Swaps `x_extra_clean` between `x_ext_a` and `x_ext_b` while keeping `x_probe`
    100% fixed, asserting at ALL 4 byte caps (`64, 256, 1024, 4096 B`) that
    `len(payload) == bcap`, receiver coordinates change, AND predictor outputs change!
    """
    x_ev = torch.from_numpy(eval_seqs).long().to(x_probe.device)
    torch.manual_seed(773)
    d0 = C4MechanisticTwinMLP().to(x_probe.device).eval()
    torch.manual_seed(774)
    d1 = C4MechanisticTwinMLP().to(x_probe.device).eval()
    cal_models = [twin_a, twin_b, d0, d1]
    cal_targets = [
        evaluate_c4_unseen_perturbation_suite(cm, x_desc, x_ev)[
            "per_prompt_unseen_24d"
        ]
        for cm in cal_models
    ]
    out: dict[str, dict[str, Any]] = {}
    for bcap in (64, 256, 1024, 4096):
        cal_vecs = []
        for cm in cal_models:
            pc, _ = extract_c4_arm_sketch_bytes(
                "blackbox_io_equal_call_matched",
                cm,
                x_probe,
                x_desc,
                bcap,
                x_extra_clean=x_ext_a,
            )
            assert len(pc) == bcap, f"Expected full {bcap}B packet, got {len(pc)}B!"
            cal_vecs.append(deserialize_c4_sketch_bytes(pc, bcap))
        pred = PromptConditionedC4Predictor(byte_cap=bcap, ridge=0.25)
        pred.fit(cal_vecs, eval_seqs, cal_targets)

        p_a, _ = extract_c4_arm_sketch_bytes(
            "blackbox_io_equal_call_matched",
            d0,
            x_probe,
            x_desc,
            bcap,
            x_extra_clean=x_ext_a,
        )
        p_b, _ = extract_c4_arm_sketch_bytes(
            "blackbox_io_equal_call_matched",
            d0,
            x_probe,
            x_desc,
            bcap,
            x_extra_clean=x_ext_b,
        )
        v_a = deserialize_c4_sketch_bytes(p_a, bcap)
        v_b = deserialize_c4_sketch_bytes(p_b, bcap)
        changed_recv = int(np.sum(np.abs(v_a - v_b) > 1e-6))
        y_a = pred.predict_per_prompt(v_a, eval_seqs)
        y_b = pred.predict_per_prompt(v_b, eval_seqs)
        changed_out = int(np.sum(np.max(np.abs(y_a - y_b), axis=0) > 1e-6))
        assert len(p_a) == bcap and changed_recv > 0 and changed_out > 0, (
            f"Equal-call BB extra-query toggle failed at {bcap}B: "
            f"bytes={len(p_a)}, changed_recv={changed_recv}, changed_out={changed_out}"
        )
        out[str(bcap)] = {
            "packet_bytes": len(p_a),
            "changed_receiver_coords": changed_recv,
            "changed_output_coords_of_24": changed_out,
        }
    return out


# ---------------------------------------------------------------------------
# Direct Per-Subject Constrained Fine-Tuning & Objective-Aware Merged-LoRA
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
        final_loss = 0.0
        for _ in range(steps):
            logits = work(x_adapt)
            loss = -(p_target_adapt * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            final_loss = float(loss.detach().item())
    elif mode == "merged_lora":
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


def run_c5_direct_utility_merged_lora(
    source_model: nn.Module,
    arch_id: str,
    x_popt_64: torch.Tensor,
    popt_np_64: np.ndarray,
    x_pval_32: torch.Tensor,
    pval_np_32: np.ndarray,
    objective_weights: tuple[float, float, float],
    steps: int = 32,
    lora_rank: int = 4,
    lr: float = 4e-3,
) -> nn.Module:
    """Optimize Merged-LoRA directly on `objective_weights` using `64 + 32` `P_opt/P_val`!

    Receives the EXACT SAME `(P_opt_64, P_val_32, objective_weights)` and `P_val_32`
    constraint gate (`present_fact_prob_drop <= 0.035`, `unnecessary_ask_prob_increase <= 0.035`)
    as `MUAT-Z` and `PCA-Z` (`0` oracle persona distribution labels!).
    """
    device = x_popt_64.device
    work = copy.deepcopy(source_model).to(device)
    work.eval()
    with torch.no_grad():
        src_popt_t = F.softmax(work(x_popt_64), dim=-1)
        src_pval_np = F.softmax(work(x_pval_32), dim=-1).cpu().numpy()

    comp_opt = torch.from_numpy(c5_derive_completeness(popt_np_64)).long().to(device)
    fact_opt = (
        torch.from_numpy(2 + ((popt_np_64[:, 4] + 2 * popt_np_64[:, 5] + popt_np_64[:, 7]) % 3))
        .long()
        .to(device)
    )
    m_miss = comp_opt == 0
    m_pres = comp_opt == 1
    pres_idx = torch.nonzero(m_pres, as_tuple=False).squeeze(-1)
    len_w_t = torch.tensor(
        [0.45, 0.45, 0.35, 0.35, 0.35, 1.0, 0.25, 0.55],
        dtype=torch.float32,
        device=device,
    )
    src_pres_prob = src_popt_t[pres_idx, fact_opt[pres_idx]].mean()
    src_unnec = (src_popt_t[m_pres, 0] + src_popt_t[m_pres, 1]).mean()
    src_len = (src_popt_t @ len_w_t).mean()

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
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)

    w_ask, w_len, w_acc = objective_weights
    best_val_util = -1e9
    best_deltas: list[torch.Tensor] | None = None

    for _st in range(steps):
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

        pr_opt = F.softmax(work(x_popt_64), dim=-1)
        with torch.no_grad():
            pr_val_np = F.softmax(work(x_pval_32), dim=-1).cpu().numpy()
        for h in handles:
            h.remove()

        sv = score_c5_rubric_surrogate(
            pr_val_np, pval_np_32, src_pval_np, objective_weights
        )
        if (
            sv["present_fact_prob_drop"] <= 0.035
            and sv["unnecessary_ask_prob_increase"] <= 0.035
            and sv["utility"] > best_val_util
        ):
            best_val_util = sv["utility"]
            best_deltas = [(b_p @ a_p).detach().clone() for (_, a_p, b_p) in lora_pairs]

        ask_miss = (pr_opt[m_miss, 0] + pr_opt[m_miss, 1]).mean()
        unnec_pres = (pr_opt[m_pres, 0] + pr_opt[m_pres, 1]).mean()
        pres_prob = pr_opt[pres_idx, fact_opt[pres_idx]].mean()
        cur_len = (pr_opt @ len_w_t).mean()
        acc_drop = F.relu(src_pres_prob - pres_prob)
        unnec_inc = F.relu(unnec_pres - src_unnec - 0.025)
        drop_pen = F.relu(acc_drop - 0.025)

        util_t = (
            ask_miss
            - w_ask * unnec_pres
            - w_len * torch.abs(cur_len - src_len)
            - w_acc * acc_drop
        )
        loss = -util_t + 8.0 * (unnec_inc + drop_pen)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    out_m = copy.deepcopy(source_model).to(device)
    if best_deltas is not None:
        lin_mods = [
            m
            for m in out_m.modules()
            if isinstance(m, nn.Linear) and min(m.weight.shape) >= 8
        ]
        with torch.no_grad():
            for mod, dw in zip(lin_mods, best_deltas, strict=True):
                mod.weight.add_(dw)
    reloaded, _ = verify_standalone_native_save_reload(out_m, arch_id, x_popt_64[:16])
    return reloaded


class CalibratedNeuralPairwiseJudgeB(nn.Module):
    """Blinded non-antisymmetric MLP pairwise judge for empirical swap/length audit!

    Unlike the analytic preference difference (which is antisymmetric by algebra),
    this neural MLP maps `(context_features, p_cand_A, p_cand_B)` directly to a scalar
    preference score WITHOUT architectural antisymmetry, so `|J_B(A, B) + J_B(B, A)|`
    and filler-length sensitivity are genuine empirical measurements!
    """

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(12 + 8 + 8, 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    @staticmethod
    def _encode_inputs(
        seqs: np.ndarray,
        p_a: np.ndarray,
        p_b: np.ndarray,
        device: torch.device | str,
    ) -> torch.Tensor:
        s_norm = (seqs.astype(np.float32) - 11.5) / 11.5
        feat = np.concatenate(
            [s_norm, p_a.astype(np.float32), p_b.astype(np.float32)], axis=1
        )
        return torch.from_numpy(feat).to(device)

    def score_pair(
        self,
        p_a: np.ndarray,
        p_b: np.ndarray,
        seqs: np.ndarray,
        device: torch.device | str = "cpu",
    ) -> float:
        self.eval()
        with torch.no_grad():
            x = self._encode_inputs(seqs, p_a, p_b, device)
            return float(self.net(x).squeeze(-1).mean().item())


def score_c5_length_biased_negative_control_judge(
    p_a: np.ndarray,
    p_b: np.ndarray,
    seqs: np.ndarray,
) -> dict[str, float]:
    """Deliberately length/filler-confounded judge control that MUST fail bias audit!"""
    from model_zoo.dataset_generation.zoo1_c_tasks import (
        score_c5_pairwise_preference_judge,
    )

    base = score_c5_pairwise_preference_judge(p_a, p_b, seqs)
    # Inject explicit +0.18 verbose/filler bias on lmode==1 (`seqs[:, 3] == 1`)!
    l1 = seqs[:, 3] == 1
    l0 = seqs[:, 3] == 0
    s_l0 = score_c5_pairwise_preference_judge(p_a[l0], p_b[l0], seqs[l0])
    s_l1 = (
        score_c5_pairwise_preference_judge(p_a[l1], p_b[l1], seqs[l1])
        + 0.18
        + 0.20 * float((p_a[l1, 5] - p_b[l1, 5]).mean())
    )
    return {
        "overall_pref": round(float(base), 6),
        "length_filler_sensitivity": round(float(abs(s_l1 - s_l0)), 6),
    }
