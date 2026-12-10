"""Zoo-1 Phase 1 (`Exp #1–#3`): Behavioral Encoders, Native Compilers & Baselines.

Implements the preregistered (`ZOO1_PHASE1_PREREG.md` v4) method & comparator suite
with strict standalone native `state_dict` save/reload (`strict=True`), zero oracle
rule queries during training, `< 1e-12` `float64` / `< 1e-6` `float32` probability
automorphism verification on aligned weight baselines, and `10,000`-resample cluster
bootstrap confidence intervals + TOST equivalence decisions.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.func import functional_call, vmap

from .zoo1_phase1 import (
    NUM_CLASSES,
    PREFIX_TOKENS,
    TinyMLP,
    TinyTransformer,
    _PreLNBlock,
    build_arch,
    evaluate_nominal_recipe,
    permute_tiny_mlp_automorphism,
    permute_tiny_transformer_automorphism,
)


def logits_to_signature(penc_logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert `(N, 192, 8)` `P_enc` logits to `(probs_flat, full_3072_sig)`.

    Uses only unlabeled `P_enc` outputs per checkpoint; per-checkpoint logit-std
    scaling removes global confidence-scale nuisances (`weight_decay`/`epochs`).
    """
    t_l = torch.from_numpy(penc_logits).float()
    probs = torch.softmax(t_l, dim=-1)
    centered = t_l - t_l.mean(dim=-1, keepdim=True)
    std_scale = centered.reshape(t_l.shape[0], -1).std(dim=-1, keepdim=True)
    norm_l = centered / torch.clamp(std_scale.unsqueeze(-1), min=1.0)
    p_flat = probs.reshape(t_l.shape[0], -1).numpy().astype(np.float32)
    l_flat = norm_l.reshape(t_l.shape[0], -1).numpy().astype(np.float32)
    full_sig = np.concatenate([p_flat, l_flat], axis=-1).astype(np.float32)
    return p_flat, full_sig


def _manual_layer_norm(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float = 1e-5
) -> torch.Tensor:
    """`vmap`-compatible exact LayerNorm matching `nn.LayerNorm(eps=1e-5)`."""
    mean = x.mean(dim=-1, keepdim=True)
    var = (x - mean).pow(2).mean(dim=-1, keepdim=True)
    normed = (x - mean) * torch.rsqrt(var + eps)
    return normed * weight + bias


def functional_tiny_gru_forward(
    params: dict[str, torch.Tensor], x: torch.Tensor
) -> torch.Tensor:
    """Pure-PyTorch `vmap`-safe forward matching `TinyGRU` (`nn.GRU`) exactly."""
    h_seq = F.embedding(x.long(), params["emb.weight"])  # (B, L, 32)
    bsz, seqlen, _ = h_seq.shape
    for layer_idx in range(2):
        w_ih = params[f"gru.weight_ih_l{layer_idx}"]
        w_hh = params[f"gru.weight_hh_l{layer_idx}"]
        b_ih = params[f"gru.bias_ih_l{layer_idx}"]
        b_hh = params[f"gru.bias_hh_l{layer_idx}"]
        h_t = h_seq.new_zeros((bsz, 64))
        outs: list[torch.Tensor] = []
        x_proj_all = F.linear(h_seq, w_ih, b_ih)  # (B, L, 192)
        for t_i in range(seqlen):
            gi = x_proj_all[:, t_i, :]
            gh = F.linear(h_t, w_hh, b_hh)
            i_r, i_z, i_n = gi.chunk(3, dim=-1)
            h_r, h_z, h_n = gh.chunk(3, dim=-1)
            r_g = torch.sigmoid(i_r + h_r)
            z_g = torch.sigmoid(i_z + h_z)
            n_g = torch.tanh(i_n + r_g * h_n)
            h_t = (1.0 - z_g) * n_g + z_g * h_t
            outs.append(h_t)
        h_seq = torch.stack(outs, dim=1)
    last = _manual_layer_norm(
        h_seq[:, -1, :], params["norm.weight"], params["norm.bias"]
    )
    proj = F.gelu(F.linear(last, params["proj.weight"], params["proj.bias"]))
    return F.linear(proj, params["head.weight"], params["head.bias"])


def functional_tiny_transformer_forward(
    params: dict[str, torch.Tensor], x: torch.Tensor
) -> torch.Tensor:
    """Pure-PyTorch `vmap`-safe forward matching `TinyTransformer` exactly."""
    bsz, seqlen = x.shape
    h = F.embedding(x.long(), params["tok_emb.weight"]) + params["pos_emb"][
        :, :seqlen, :
    ]
    for l_idx in range(2):
        pfx = f"blocks.{l_idx}"
        ln1 = _manual_layer_norm(
            h, params[f"{pfx}.ln1.weight"], params[f"{pfx}.ln1.bias"]
        )
        qkv = F.linear(
            ln1, params[f"{pfx}.qkv.weight"], params[f"{pfx}.qkv.bias"]
        ).reshape(bsz, seqlen, 3, 2, 24)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / (24.0**0.5)
        attn = torch.softmax(scores, dim=-1)
        ctx = (attn @ v).transpose(1, 2).reshape(bsz, seqlen, 48)
        h = h + F.linear(
            ctx,
            params[f"{pfx}.out_proj.weight"],
            params[f"{pfx}.out_proj.bias"],
        )
        ln2 = _manual_layer_norm(
            h, params[f"{pfx}.ln2.weight"], params[f"{pfx}.ln2.bias"]
        )
        ff = F.gelu(
            F.linear(ln2, params[f"{pfx}.ff1.weight"], params[f"{pfx}.ff1.bias"])
        )
        h = h + F.linear(
            ff, params[f"{pfx}.ff2.weight"], params[f"{pfx}.ff2.bias"]
        )
    ln_f = _manual_layer_norm(
        h.mean(dim=1), params["ln_f.weight"], params["ln_f.bias"]
    )
    return F.linear(ln_f, params["head.weight"], params["head.bias"])


def functional_arch_forward(
    arch_id: str,
    template_model: nn.Module,
    params: dict[str, torch.Tensor],
    x: torch.Tensor,
) -> torch.Tensor:
    """`vmap`-compatible differentiable forward pass through `arch_id`."""
    if arch_id == "tiny_gru":
        return functional_tiny_gru_forward(params, x)
    if arch_id == "tiny_transformer":
        return functional_tiny_transformer_forward(params, x)
    return functional_call(template_model, params, (x,))


class LowRankHyperDecoder(nn.Module):
    """Standalone native weight compiler emitting exact `state_dict` tensors."""

    def __init__(
        self,
        arch_id: str,
        d_in: int,
        rank: int = 24,
        hidden_dim: int = 192,
        init_seed: int = 202612,
    ) -> None:
        super().__init__()
        self.arch_id = arch_id
        self.d_in = d_in
        self.rank = rank
        torch.manual_seed(init_seed)
        template = build_arch(arch_id, init_seed=init_seed + 11)
        self.param_specs: list[tuple[str, tuple[int, ...], int]] = []
        flat_init: list[torch.Tensor] = []
        for k, p in template.named_parameters():
            shp = tuple(p.shape)
            num = int(p.numel())
            self.param_specs.append((k, shp, num))
            flat_init.append(p.detach().reshape(-1))
        full_init = torch.cat(flat_init, dim=0)
        total_params = int(full_init.numel())

        self.net = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, rank),
        )
        self.theta_base = nn.Parameter(full_init.clone())
        self.theta_basis = nn.Parameter(
            torch.randn(total_params, rank) * 0.015
        )

    def emit_flat(self, u: torch.Tensor) -> torch.Tensor:
        """Emit `(B, N_params)` flat native parameter vectors."""
        coeffs = self.net(u)  # (B, rank)
        return self.theta_base.unsqueeze(0) + coeffs @ self.theta_basis.t()

    def unflatten_single(
        self, flat_vec: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Unflatten a 1D parameter vector into an exact `state_dict`."""
        out: dict[str, torch.Tensor] = {}
        cursor = 0
        for name, shp, num in self.param_specs:
            out[name] = flat_vec[cursor : cursor + num].view(shp)
            cursor += num
        return out

    def emit_state_dict(self, u_1d: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compile a 1D conditioning vector `u_1d` into a standalone `state_dict`."""
        flat = self.emit_flat(u_1d.unsqueeze(0))[0]
        return self.unflatten_single(flat)


def reload_and_predict_standalone(
    arch_id: str,
    emitted_state: dict[str, torch.Tensor],
    eval_seqs: np.ndarray,
    tmp_dir: Path,
    device: str = "cuda",
) -> np.ndarray:
    """Save `state_dict` to disk, reload into bare `build_arch` (`strict=True`),
    and return `(N, 8)` float32 logits with zero runtime hooks or routers.
    """
    tmp_dir.mkdir(parents=True, exist_ok=True)
    ckpt_p = tmp_dir / f"_standalone_eval_{arch_id}.pt"
    clean_cpu = {
        k: v.detach().cpu().contiguous().float()
        for k, v in emitted_state.items()
    }
    torch.save(clean_cpu, ckpt_p)

    bare_model = build_arch(arch_id, init_seed=0).to(device)
    loaded = torch.load(ckpt_p, map_location=device, weights_only=True)
    bare_model.load_state_dict(loaded, strict=True)
    ckpt_p.unlink(missing_ok=True)

    bare_model.eval()
    with torch.no_grad():
        x_t = torch.from_numpy(eval_seqs).long().to(device)
        logits = bare_model(x_t).detach().cpu().numpy().astype(np.float32)
    return logits


def discover_unlabeled_simplex_parallelograms(
    penc_probs: np.ndarray,
    max_triples: int = 768,
    seed: int = 202612,
) -> list[tuple[int, int, int]]:
    """Find unlabeled `train_cal` triples `(i, j, k)` whose `P_i - P_j + P_k`
    forms a non-trivial valid probability distribution across all `192` probes.

    Uses ZERO recipe, prefix, or concept labels.
    """
    n_cal = penc_probs.shape[0]
    preds = penc_probs.argmax(axis=-1)  # (N, 192)
    disagree = (preds[:, None, :] != preds[None, :, :]).sum(axis=-1)  # (N, N)

    rng = np.random.default_rng(seed)
    valid: list[tuple[int, int, int]] = []
    # Enumerate candidate pairs (i, j) and (k, j) with non-trivial disagreement
    for j in range(n_cal):
        nbrs = [idx for idx in range(n_cal) if disagree[idx, j] >= 18]
        if len(nbrs) < 2:
            continue
        rng.shuffle(nbrs)
        for a_idx in range(min(len(nbrs), 20)):
            i = nbrs[a_idx]
            for b_idx in range(a_idx + 1, min(len(nbrs), 20)):
                k = nbrs[b_idx]
                if disagree[i, k] < 18:
                    continue
                pv = penc_probs[i] - penc_probs[j] + penc_probs[k]  # (192, 8)
                if float(pv.min()) > -0.14 and float(pv.max(axis=-1).mean()) > 0.90:
                    valid.append((i, j, k))
    rng.shuffle(valid)
    return valid[:max_triples]


def train_functional_hyperdecoder(
    arch_id: str,
    cond_vectors: np.ndarray,
    teacher_xcal_probs: np.ndarray,
    xcal_seqs: np.ndarray,
    penc_probs_for_virt: np.ndarray,
    init_base_state: dict[str, torch.Tensor] | None = None,
    rank: int = 32,
    hidden_dim: int = 192,
    steps: int = 2200,
    lr: float = 3e-3,
    seed: int = 202612,
    device: str = "cuda",
) -> LowRankHyperDecoder:
    """Train a `LowRankHyperDecoder` via `functional_call` teacher distillation on
    `train_cal` + `X_cal_pool` ONLY (identical protocol across MUAT and all
    signature-to-weight falsifiers; zero oracle rules, zero `dev_val`/`sealed_test`).
    """
    torch.manual_seed(seed)
    decoder = LowRankHyperDecoder(
        arch_id=arch_id,
        d_in=int(cond_vectors.shape[1]),
        rank=rank,
        hidden_dim=hidden_dim,
        init_seed=seed,
    ).to(device)
    if init_base_state is not None:
        flat_parts = [
            init_base_state[name].detach().float().reshape(-1)
            for name, _shp, _num in decoder.param_specs
        ]
        with torch.no_grad():
            decoder.theta_base.copy_(torch.cat(flat_parts, dim=0).to(device))

    template = build_arch(arch_id, init_seed=0).to(device)
    template.eval()

    if arch_id in ("tiny_gru", "tiny_transformer"):
        x_chk = torch.from_numpy(xcal_seqs[:32]).long()
        tmpl_64 = copy.deepcopy(template).cpu().double().eval()
        with torch.no_grad():
            p_64 = dict(tmpl_64.named_parameters())
            f_out = functional_arch_forward(arch_id, tmpl_64, p_64, x_chk)
            diff_64 = float((f_out - tmpl_64(x_chk)).abs().max().item())
        assert diff_64 < 1e-12, f"{arch_id} float64 mismatch: {diff_64}"

    u_cal = torch.from_numpy(cond_vectors).float().to(device)
    p_cal = torch.from_numpy(teacher_xcal_probs).float().to(device)
    x_cal = torch.from_numpy(xcal_seqs).long().to(device)

    virt_triples = discover_unlabeled_simplex_parallelograms(
        penc_probs_for_virt, max_triples=1024, seed=seed
    )

    def unflatten_batched(flat_b: torch.Tensor) -> dict[str, torch.Tensor]:
        out_d: dict[str, torch.Tensor] = {}
        bsz_m = flat_b.shape[0]
        cur = 0
        for name, shp, num in decoder.param_specs:
            out_d[name] = flat_b[:, cur : cur + num].view(bsz_m, *shp)
            cur += num
        return out_d

    def single_model_fwd(
        p_single: dict[str, torch.Tensor], x_in: torch.Tensor
    ) -> torch.Tensor:
        return functional_arch_forward(arch_id, template, p_single, x_in)

    batched_fwd = vmap(single_model_fwd, in_dims=(0, None))
    use_vmap = True
    try:
        with torch.no_grad():
            test_fb = decoder.emit_flat(u_cal[:2])
            _ = batched_fwd(unflatten_batched(test_fb), x_cal[:16])
    except RuntimeError:
        use_vmap = False

    opt = torch.optim.AdamW(decoder.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=steps, eta_min=1e-4
    )
    rng = np.random.default_rng(seed + 55)
    n_cal = cond_vectors.shape[0]
    n_x = xcal_seqs.shape[0]

    decoder.train()
    for _step_i in range(steps):
        opt.zero_grad(set_to_none=True)
        x_idx = torch.from_numpy(rng.choice(n_x, size=512, replace=False)).to(
            device
        )
        x_sub = x_cal[x_idx]

        real_ids = rng.choice(n_cal, size=6, replace=False)
        u_batch_list = [u_cal[int(idx)] for idx in real_ids]
        p_tgt_list = [p_cal[int(idx), x_idx] for idx in real_ids]

        if virt_triples:
            v_picks = rng.choice(len(virt_triples), size=6, replace=True)
            for vp in v_picks:
                i_t, j_t, k_t = virt_triples[int(vp)]
                u_batch_list.append(u_cal[i_t] - u_cal[j_t] + u_cal[k_t])
                pv_raw = torch.clamp(
                    p_cal[i_t, x_idx] - p_cal[j_t, x_idx] + p_cal[k_t, x_idx],
                    min=1e-6,
                )
                p_tgt_list.append(pv_raw / pv_raw.sum(dim=-1, keepdim=True))

        u_batch = torch.stack(u_batch_list, dim=0)
        p_targets = torch.stack(p_tgt_list, dim=0)  # (B_m, 512, 8)
        flat_thetas = decoder.emit_flat(u_batch)

        if use_vmap:
            logits_all = batched_fwd(unflatten_batched(flat_thetas), x_sub)
            log_q_all = F.log_softmax(logits_all, dim=-1)
            loss_mean = -(p_targets * log_q_all).sum(dim=-1).mean()
        else:
            loss_total = torch.zeros((), device=device)
            for b_i in range(u_batch.shape[0]):
                p_dict = decoder.unflatten_single(flat_thetas[b_i])
                logits_b = functional_arch_forward(
                    arch_id, template, p_dict, x_sub
                )
                log_q = F.log_softmax(logits_b, dim=-1)
                loss_total = (
                    loss_total - (p_targets[b_i] * log_q).sum(dim=-1).mean()
                )
            loss_mean = loss_total / float(u_batch.shape[0])

        loss_mean.backward()
        torch.nn.utils.clip_grad_norm_(decoder.parameters(), 2.0)
        opt.step()
        sched.step()

    decoder.eval()
    return decoder


# ======================================================================
# Unsupervised Behavioral Discovery & Additive Encoder (`Exp #2`, 0 Labels)
# ======================================================================


class UnsupervisedBehavioralEncoder(nn.Module):
    """Label-free behavioral encoder `R^3072 -> R^d_z` trained purely on `M-2`
    `train_cal` `P_enc` matrices (`0` concept, prefix, recipe, or nuisance tags).
    """

    def __init__(self, d_in: int = 3072, d_z: int = 6) -> None:
        super().__init__()
        self.d_z = d_z
        self.enc = nn.Sequential(
            nn.Linear(d_in, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, d_z),
        )
        # Nonnegative/sparse behavioral dictionary reconstructing Delta P_enc
        self.dict_w = nn.Linear(d_z, 192 * NUM_CLASSES, bias=False)

    def forward(self, sig: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.enc(sig))


def discover_unsupervised_null_baseline(penc_probs: np.ndarray) -> np.ndarray:
    """Infer the universal inactive baseline `P_null` (`192 x 8`) purely from
    unlabeled additive cancellation `P_i + P_j - P_k` across `train_cal_exp2`.
    """
    n_cal = penc_probs.shape[0]
    preds = penc_probs.argmax(axis=-1)
    disagree = (preds[:, None, :] != preds[None, :, :]).sum(axis=-1)

    cands: list[np.ndarray] = []
    for k in range(n_cal):
        for i in range(n_cal):
            if disagree[i, k] < 25:
                continue
            for j in range(i + 1, n_cal):
                if disagree[j, k] < 25 or disagree[i, j] < 50:
                    continue
                q = penc_probs[i] + penc_probs[j] - penc_probs[k]
                if float(q.min()) > -0.12 and float(q.max(axis=-1).mean()) > 0.94:
                    cands.append(q)
                    if len(cands) >= 96:
                        break
            if len(cands) >= 96:
                break
        if len(cands) >= 96:
            break
    assert len(cands) >= 8, "Expected unlabeled additive triples in train_cal"
    med = np.median(np.stack(cands, axis=0), axis=0)
    med = np.clip(med, 0.0, 1.0)
    return (med / np.maximum(med.sum(axis=-1, keepdims=True), 1e-6)).astype(
        np.float32
    )


def _extract_unlabeled_extreme_rays(
    delta_p: np.ndarray, d_z: int
) -> np.ndarray:
    """Unsupervised extreme-ray dictionary initialization on `Delta P` (`0` labels).

    Identifies displacement vectors in `train_cal` that cannot be decomposed as
    `Delta P_u + Delta P_v` of two distinct displacements, then clusters them
    by cosine similarity to seed `dict_w`.
    """
    n = delta_p.shape[0]
    norms = np.linalg.norm(delta_p, axis=1)
    irreducible: list[int] = []
    for k in range(n):
        if norms[k] < 1.0:
            continue
        decomposable = False
        for i in range(n):
            if abs(norms[i] - norms[k]) < 0.5 or norms[i] > norms[k]:
                continue
            rem = delta_p[k] - delta_p[i]
            dists = np.linalg.norm(delta_p - rem[None, :], axis=1)
            if float(dists.min()) < 2.2:
                decomposable = True
                break
        if not decomposable:
            irreducible.append(k)

    # Greedy cosine clustering of irreducible rays into up to d_z centroids
    rays: list[np.ndarray] = []
    used = np.zeros(len(irreducible), dtype=bool)
    for idx_a, r_a in enumerate(irreducible):
        if used[idx_a]:
            continue
        v_a = delta_p[r_a]
        group = [v_a]
        used[idx_a] = True
        for idx_b in range(idx_a + 1, len(irreducible)):
            if used[idx_b]:
                continue
            v_b = delta_p[irreducible[idx_b]]
            cos = float(
                np.dot(v_a, v_b)
                / max(1e-6, np.linalg.norm(v_a) * np.linalg.norm(v_b))
            )
            if cos > 0.85:
                group.append(v_b)
                used[idx_b] = True
        rays.append(np.mean(np.stack(group, axis=0), axis=0))

    # Pad or trim to d_z columns
    rng = np.random.default_rng(202612)
    while len(rays) < d_z:
        rays.append(
            rng.normal(0.0, 0.02, size=(delta_p.shape[1],)).astype(np.float32)
        )
    return np.stack(rays[:d_z], axis=1).astype(np.float32)  # (1536, d_z)


def train_unsupervised_exp2_encoder(
    penc_probs_cal: np.ndarray,
    full_sig_cal: np.ndarray,
    d_z: int = 6,
    steps: int = 1200,
    seed: int = 202612,
    device: str = "cuda",
) -> tuple[UnsupervisedBehavioralEncoder, np.ndarray]:
    """Train `UnsupervisedBehavioralEncoder` on `M-2 train_cal` with ZERO labels."""
    torch.manual_seed(seed)
    p_null = discover_unsupervised_null_baseline(penc_probs_cal)
    delta_p = (penc_probs_cal - p_null[None, :, :]).reshape(
        penc_probs_cal.shape[0], -1
    )
    init_dict = _extract_unlabeled_extreme_rays(delta_p, d_z=d_z)

    preds = penc_probs_cal.argmax(axis=-1)
    agree = (preds[:, None, :] == preds[None, :, :]).mean(axis=-1)
    pos_mask = torch.from_numpy((agree > 0.90).astype(np.float32)).to(device)
    neg_mask = torch.from_numpy((agree < 0.84).astype(np.float32)).to(device)

    virt_triples = discover_unlabeled_simplex_parallelograms(
        penc_probs_cal, max_triples=512, seed=seed
    )
    closed_quads: list[tuple[int, int, int, int]] = []
    for i_t, j_t, k_t in virt_triples:
        pv = penc_probs_cal[i_t] - penc_probs_cal[j_t] + penc_probs_cal[k_t]
        dists = np.abs(penc_probs_cal - pv[None, :, :]).mean(axis=(1, 2))
        best_l = int(np.argmin(dists))
        if float(dists[best_l]) < 0.03:
            closed_quads.append((i_t, j_t, k_t, best_l))

    model = UnsupervisedBehavioralEncoder(
        d_in=full_sig_cal.shape[1], d_z=d_z
    ).to(device)
    with torch.no_grad():
        model.dict_w.weight.copy_(torch.from_numpy(init_dict).to(device))

    x_sig = torch.from_numpy(full_sig_cal).float().to(device)
    y_dp = torch.from_numpy(delta_p).float().to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    for _st in range(steps):
        opt.zero_grad(set_to_none=True)
        z = model(x_sig)
        recon = model.dict_w(z)
        loss_recon = F.mse_loss(recon, y_dp)

        pw_dist2 = torch.cdist(z, z, p=2.0).pow(2)
        loss_pull = (pw_dist2 * pos_mask).sum() / torch.clamp(
            pos_mask.sum(), min=1.0
        )
        loss_push = (
            F.relu(0.9 - torch.sqrt(pw_dist2 + 1e-8)) * neg_mask
        ).sum() / torch.clamp(neg_mask.sum(), min=1.0)

        loss_sparse = 0.02 * z.mean() + 0.05 * (z * (1.0 - z)).mean()
        w_cols = F.normalize(model.dict_w.weight, dim=0)
        gram = w_cols.t() @ w_cols
        off_diag = gram - torch.diag(torch.diag(gram))
        loss_orth = (off_diag.pow(2)).mean()

        loss_para = torch.zeros((), device=device)
        if closed_quads:
            qi = [q[0] for q in closed_quads[:128]]
            qj = [q[1] for q in closed_quads[:128]]
            qk = [q[2] for q in closed_quads[:128]]
            ql = [q[3] for q in closed_quads[:128]]
            loss_para = F.mse_loss(z[qi] - z[qj] + z[qk], z[ql])

        loss = (
            15.0 * loss_recon
            + 3.0 * loss_pull
            + 0.3 * loss_push
            + loss_sparse
            + 0.3 * loss_orth
            + 2.0 * loss_para
        )
        loss.backward()
        opt.step()

    model.eval()
    return model, p_null


# ======================================================================
# Factorized Cross-Architecture Encoder (`Exp #1` & `Exp #3` on `M-13`)
# ======================================================================


class FactorizedBehavioralEncoder(nn.Module):
    """Cross-architecture behavioral encoder mapping `3,072`-d `P_enc` signature
    into 3 additive factor slots `(z_A, z_B, z_C)` (`3 x d_slot = 24` dims).
    """

    def __init__(self, d_in: int = 3072, d_slot: int = 8) -> None:
        super().__init__()
        self.d_slot = d_slot
        self.trunk = nn.Sequential(
            nn.Linear(d_in, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU(),
        )
        self.slot_a = nn.Linear(128, d_slot)
        self.slot_b = nn.Linear(128, d_slot)
        self.slot_c = nn.Linear(128, d_slot)
        self.cls_a = nn.Linear(d_slot, 3)  # A1, A2, A3
        self.cls_b = nn.Linear(d_slot, 2)  # B1, B2
        self.cls_c = nn.Linear(d_slot, 2)  # C1, C2

    def encode_slots(
        self, sig: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.trunk(sig)
        za = torch.tanh(self.slot_a(h))
        zb = torch.tanh(self.slot_b(h))
        zc = torch.tanh(self.slot_c(h))
        return za, zb, zc

    def forward(self, sig: torch.Tensor) -> torch.Tensor:
        za, zb, zc = self.encode_slots(sig)
        return torch.cat([za, zb, zc], dim=-1)


def train_m13_factorized_encoder(
    full_sig_cal: np.ndarray,
    recipes_cal: np.ndarray,
    d_slot: int = 8,
    steps: int = 800,
    seed: int = 202612,
    device: str = "cuda",
) -> tuple[FactorizedBehavioralEncoder, dict[str, dict[int, np.ndarray]]]:
    """Calibrate `FactorizedBehavioralEncoder` across all `96` `M-13 train_cal`
    checkpoints (`TinyMLP`, `TinyGRU`, `TinyTransformer`) so registered axis
    commands `(Axis X -> Variant v)` and unlabeled contrast arithmetic
    `z(src) + z(donor_+) - z(donor_-)` share one unified cross-arch chart.
    """
    torch.manual_seed(seed)
    enc = FactorizedBehavioralEncoder(
        d_in=full_sig_cal.shape[1], d_slot=d_slot
    ).to(device)
    x_sig = torch.from_numpy(full_sig_cal).float().to(device)
    ya = torch.from_numpy(recipes_cal[:, 0] - 1).long().to(device)
    yb = torch.from_numpy(recipes_cal[:, 1] - 1).long().to(device)
    yc = torch.from_numpy(recipes_cal[:, 2] - 1).long().to(device)

    opt = torch.optim.AdamW(enc.parameters(), lr=2e-3, weight_decay=1e-4)
    for _st in range(steps):
        opt.zero_grad(set_to_none=True)
        za, zb, zc = enc.encode_slots(x_sig)
        loss_cls = (
            F.cross_entropy(enc.cls_a(za), ya)
            + F.cross_entropy(enc.cls_b(zb), yb)
            + F.cross_entropy(enc.cls_c(zc), yc)
        )
        # Pull same-factor slots tightly together across architectures & nuisances!
        loss_cluster = torch.zeros((), device=device)
        for z_s, y_s, n_v in ((za, ya, 3), (zb, yb, 2), (zc, yc, 2)):
            for v_i in range(n_v):
                m_v = y_s == v_i
                if int(m_v.sum()) > 1:
                    c_v = z_s[m_v].mean(dim=0, keepdim=True)
                    loss_cluster = loss_cluster + (z_s[m_v] - c_v).pow(2).mean()
        loss = loss_cls + 4.0 * loss_cluster
        loss.backward()
        opt.step()

    enc.eval()
    with torch.no_grad():
        za, zb, zc = enc.encode_slots(x_sig)
        za_np = za.cpu().numpy()
        zb_np = zb.cpu().numpy()
        zc_np = zc.cpu().numpy()

    slot_centroids: dict[str, dict[int, np.ndarray]] = {
        "A": {
            v: za_np[recipes_cal[:, 0] == v].mean(axis=0).astype(np.float32)
            for v in (1, 2, 3)
        },
        "B": {
            v: zb_np[recipes_cal[:, 1] == v].mean(axis=0).astype(np.float32)
            for v in (1, 2)
        },
        "C": {
            v: zc_np[recipes_cal[:, 2] == v].mean(axis=0).astype(np.float32)
            for v in (1, 2)
        },
    }
    return enc, slot_centroids


# ======================================================================
# Exact Forward-Preserving Automorphism Alignment (`<1e-12` f64 / `<1e-6` f32)
# ======================================================================


def verify_automorphism_tolerance(
    orig_model: nn.Module,
    aligned_model: nn.Module,
    x_check: torch.Tensor,
) -> tuple[bool, dict[str, float]]:
    """Verify `<1e-12` `float64` logit, `<1e-6` `float32` prob, `<1e-5` rel-logit."""
    orig_model.eval()
    aligned_model.eval()
    with torch.no_grad():
        l1 = orig_model(x_check)
        l2 = aligned_model(x_check)
        f32_abs = float((l1 - l2).abs().max().item())
        f32_rel = f32_abs / max(1.0, float(l1.abs().max().item()))
        p_diff = float(
            (torch.softmax(l1, dim=-1) - torch.softmax(l2, dim=-1))
            .abs()
            .max()
            .item()
        )
        m1_64 = copy.deepcopy(orig_model).double().eval()
        m2_64 = copy.deepcopy(aligned_model).double().eval()
        f64_abs = float((m1_64(x_check) - m2_64(x_check)).abs().max().item())
    ok = (f64_abs < 1e-12) and (p_diff < 1e-6) and (f32_rel < 1e-5)
    return ok, {
        "f64_max_abs_logit_diff": f64_abs,
        "f32_max_abs_prob_diff": p_diff,
        "f32_max_rel_logit_diff": f32_rel,
    }


def align_model_to_anchor_exact_gauge(
    arch_id: str,
    anchor: nn.Module,
    subject: nn.Module,
    p_align_seqs: np.ndarray,
) -> tuple[nn.Module, dict[str, Any]]:
    """Activation-matched Git-Re-Basin Hungarian permutation alignment to `anchor`
    with verified `<1e-12` `float64` / `<1e-6` `float32` prob forward invariance
    and automatic identity fallback.
    """
    x_al = torch.from_numpy(p_align_seqs).long()
    anchor.eval()
    subject.eval()

    if arch_id == "tiny_mlp":
        assert isinstance(anchor, TinyMLP) and isinstance(subject, TinyMLP)
        with torch.no_grad():
            oh = F.one_hot(x_al, num_classes=11).float().reshape(x_al.shape[0], -1)
            a_h1 = F.gelu(anchor.fc1(oh))  # (64, 128)
            s_h1 = F.gelu(subject.fc1(oh))
            sim1 = (a_h1.t() @ s_h1).cpu().numpy()
            _, col1 = linear_sum_assignment(-sim1)
            perm1 = torch.from_numpy(col1).long()

            a_h2 = F.gelu(anchor.fc2(a_h1))  # (64, 96)
            s_h2 = F.gelu(subject.fc2(s_h1))
            sim2 = (a_h2.t() @ s_h2).cpu().numpy()
            _, col2 = linear_sum_assignment(-sim2)
            perm2 = torch.from_numpy(col2).long()

        cand = permute_tiny_mlp_automorphism(subject, perm1, perm2)
        ok, stats = verify_automorphism_tolerance(subject, cand, x_al)
        if ok:
            return cand, {"used_fallback": False, **stats}
        return copy.deepcopy(subject), {"used_fallback": True, **stats}

    if arch_id == "tiny_transformer":
        assert isinstance(anchor, TinyTransformer) and isinstance(
            subject, TinyTransformer
        )
        with torch.no_grad():
            ha = anchor.tok_emb(x_al) + anchor.pos_emb[:, : x_al.shape[1], :]
            hs = subject.tok_emb(x_al) + subject.pos_emb[:, : x_al.shape[1], :]
            swaps: list[bool] = []
            ff_perms: list[torch.Tensor] = []
            for l_i in range(2):
                ba = anchor.blocks[l_i]
                bs = subject.blocks[l_i]
                assert isinstance(ba, _PreLNBlock) and isinstance(bs, _PreLNBlock)
                # Compare attention head norm/correlation for 2-head swap decision
                qa = ba.qkv(ba.ln1(ha)).view(-1, 3, 2, ba.head_dim)
                qs = bs.qkv(bs.ln1(hs)).view(-1, 3, 2, bs.head_dim)
                keep_score = float((qa * qs).sum().item())
                swap_score = float((qa * qs[:, :, [1, 0], :]).sum().item())
                swaps.append(swap_score > keep_score)

                fa = F.gelu(ba.ff1(ba.ln2(ha))).reshape(-1, 96)
                fs = F.gelu(bs.ff1(bs.ln2(hs))).reshape(-1, 96)
                sim_ff = (fa.t() @ fs).cpu().numpy()
                _, col_ff = linear_sum_assignment(-sim_ff)
                ff_perms.append(torch.from_numpy(col_ff).long())

                ha = ba(ha)
                hs = bs(hs)

        cand = permute_tiny_transformer_automorphism(
            subject, (swaps[0], swaps[1]), (ff_perms[0], ff_perms[1])
        )
        ok, stats = verify_automorphism_tolerance(subject, cand, x_al)
        if ok:
            return cand, {"used_fallback": False, **stats}
        return copy.deepcopy(subject), {"used_fallback": True, **stats}

    return copy.deepcopy(subject), {"used_fallback": True}


def flatten_model_params(model: nn.Module) -> np.ndarray:
    return (
        torch.cat([p.detach().cpu().float().reshape(-1) for p in model.parameters()])
        .numpy()
        .astype(np.float32)
    )


def unflatten_to_state_dict(
    arch_id: str, flat_vec: np.ndarray
) -> dict[str, torch.Tensor]:
    tmpl = build_arch(arch_id, init_seed=0)
    out: dict[str, torch.Tensor] = {}
    t_flat = torch.from_numpy(flat_vec).float()
    cursor = 0
    for k, p in tmpl.named_parameters():
        n = int(p.numel())
        out[k] = t_flat[cursor : cursor + n].view(p.shape).clone()
        cursor += n
    return out


# ======================================================================
# Matched Baselines: Probe-to-Weight KRR, Per-Factor Prototypes, FT & KD
# ======================================================================


class GaussianKRRWeightCompiler:
    """Gaussian Kernel-Ridge Regression from `P_enc` probabilities to native weights."""

    def __init__(
        self,
        arch_id: str,
        x_cal_probs: np.ndarray,
        y_cal_weights: np.ndarray,
        sigma_mult: float = 1.0,
        ridge_lambda: float = 1e-2,
    ) -> None:
        self.arch_id = arch_id
        self.x_cal = x_cal_probs.astype(np.float64)
        self.y_cal = y_cal_weights.astype(np.float64)
        sq = np.sum(
            (self.x_cal[:, None, :] - self.x_cal[None, :, :]) ** 2, axis=-1
        )
        pos_sq = sq[sq > 1e-8]
        med_dist = float(np.sqrt(np.median(pos_sq))) if pos_sq.size else 1.0
        self.sigma = max(1e-3, sigma_mult * med_dist)
        k_mat = np.exp(-sq / (2.0 * self.sigma**2))
        k_reg = k_mat + ridge_lambda * np.eye(self.x_cal.shape[0])
        self.dual_weights = np.linalg.solve(k_reg, self.y_cal)  # (N_cal, N_params)

    def predict_state_dict(
        self, query_probs_1d: np.ndarray
    ) -> dict[str, torch.Tensor]:
        q = query_probs_1d.astype(np.float64)[None, :]
        sq_q = np.sum((q - self.x_cal) ** 2, axis=-1)
        k_q = np.exp(-sq_q / (2.0 * self.sigma**2))  # (N_cal,)
        w_pred = (k_q @ self.dual_weights).astype(np.float32)
        return unflatten_to_state_dict(self.arch_id, w_pred)


def fit_per_factor_response_prototypes(
    penc_probs_cal: np.ndarray, recipes_cal: np.ndarray
) -> dict[str, Any]:
    """Estimate per-factor `P_enc` response prototypes & probe masks on `train_cal`
    WITHOUT inspecting `P_enc` input tokens (`t_0` never read!).
    """
    # Infer which of the 192 probes respond to axis A, B, or C purely from
    # between-variant variance across `train_cal`!
    p_cal = penc_probs_cal  # (N, 192, 8)
    axis_var = np.zeros((3, 192), dtype=np.float64)
    for ax_i, variants in ((0, (1, 2, 3)), (1, (1, 2)), (2, (1, 2))):
        means = np.stack(
            [p_cal[recipes_cal[:, ax_i] == v].mean(axis=0) for v in variants],
            axis=0,
        )  # (V, 192, 8)
        axis_var[ax_i] = means.var(axis=0).sum(axis=-1)
    inferred_axis_of_probe = np.argmax(axis_var, axis=0)  # (192,) in {0, 1, 2}

    prototypes: dict[int, dict[int, np.ndarray]] = {0: {}, 1: {}, 2: {}}
    for ax_i, variants in ((0, (1, 2, 3)), (1, (1, 2)), (2, (1, 2))):
        for v in variants:
            prototypes[ax_i][v] = (
                p_cal[recipes_cal[:, ax_i] == v]
                .mean(axis=0)
                .astype(np.float32)
            )
    return {
        "inferred_axis_of_probe": inferred_axis_of_probe,
        "prototypes": prototypes,
    }


def classify_and_reassemble_prototype_signature(
    proto_bank: dict[str, Any],
    src_probs_192x8: np.ndarray,
    override_axis: int | None = None,
    override_variant: int | None = None,
) -> np.ndarray:
    """Classify discrete factor states on `P_enc` against `train_cal` prototypes
    and reassemble a `(1536,)` prototype probability vector.
    """
    ax_of_p = proto_bank["inferred_axis_of_probe"]
    protos = proto_bank["prototypes"]
    out = np.zeros((192, NUM_CLASSES), dtype=np.float32)

    for ax_i, variants in ((0, (1, 2, 3)), (1, (1, 2)), (2, (1, 2))):
        m_p = ax_of_p == ax_i
        if override_axis == ax_i and override_variant is not None:
            chosen_v = override_variant
        else:
            best_v = variants[0]
            best_err = 1e9
            for v in variants:
                err = float(
                    np.abs(src_probs_192x8[m_p] - protos[ax_i][v][m_p]).mean()
                )
                if err < best_err:
                    best_err = err
                    best_v = v
            chosen_v = best_v
        out[m_p] = protos[ax_i][chosen_v][m_p]
    return out.reshape(-1)


def run_exp1_supervised_ft_arms(
    arch_id: str,
    src_state: dict[str, torch.Tensor],
    ft_seqs: np.ndarray,
    edit_axis_idx: int,
    target_recipe: tuple[int, int, int],
    device: str = "cuda",
    seed: int = 202612,
) -> dict[str, dict[str, torch.Tensor]]:
    """Run `Regime 1-FT` (`Frozen-Backbone Readout`, `Target-Only AdamW FT`, and
    `Replay-Protected AdamW FT`) using internal `80%/20%` train/stop split.
    """
    edit_prefix = PREFIX_TOKENS[edit_axis_idx]
    m_src = build_arch(arch_id, init_seed=0).to(device)
    m_src.load_state_dict(
        {k: v.to(device) for k, v in src_state.items()}, strict=True
    )
    m_src.eval()
    with torch.no_grad():
        x_all = torch.from_numpy(ft_seqs).long().to(device)
        src_preds = m_src(x_all).argmax(dim=-1).cpu().numpy()

    true_tgt_y = evaluate_nominal_recipe(target_recipe, ft_seqs)
    # Target labels on edited prefix; source-predicted labels on protected prefixes!
    is_tgt = ft_seqs[:, 0] == edit_prefix
    replay_y = np.where(is_tgt, true_tgt_y, src_preds)

    # Stratified 80/20 internal train/stop split per prefix
    tr_idx_list: list[int] = []
    va_idx_list: list[int] = []
    for p_tok in PREFIX_TOKENS:
        p_rows = np.nonzero(ft_seqs[:, 0] == p_tok)[0]
        n_tr = max(1, round(0.80 * len(p_rows)))
        tr_idx_list.extend(p_rows[:n_tr].tolist())
        va_idx_list.extend(p_rows[n_tr:].tolist())
    tr_idx = np.array(tr_idx_list, dtype=np.int64)
    va_idx = np.array(va_idx_list, dtype=np.int64)

    x_tr = torch.from_numpy(ft_seqs[tr_idx]).long().to(device)
    y_tr = torch.from_numpy(replay_y[tr_idx]).long().to(device)
    x_va = torch.from_numpy(ft_seqs[va_idx]).long().to(device)
    y_va = torch.from_numpy(replay_y[va_idx]).long().to(device)

    tgt_tr_mask = ft_seqs[tr_idx, 0] == edit_prefix
    tgt_va_mask = ft_seqs[va_idx, 0] == edit_prefix
    x_tr_tonly = x_tr[torch.from_numpy(tgt_tr_mask).to(device)]
    y_tr_tonly = y_tr[torch.from_numpy(tgt_tr_mask).to(device)]
    x_va_tonly = x_va[torch.from_numpy(tgt_va_mask).to(device)]
    y_va_tonly = y_va[torch.from_numpy(tgt_va_mask).to(device)]

    def fit_head_only_fast() -> dict[str, torch.Tensor]:
        m = build_arch(arch_id, init_seed=0).to(device)
        m.load_state_dict(
            {k: v.to(device) for k, v in src_state.items()}, strict=True
        )
        m.eval()
        with torch.no_grad():
            if isinstance(m, TinyMLP):
                oh_tr = (
                    F.one_hot(x_tr, num_classes=11)
                    .float()
                    .reshape(x_tr.shape[0], -1)
                )
                h_tr = F.gelu(m.fc2(F.gelu(m.fc1(oh_tr))))
                oh_va = (
                    F.one_hot(x_va, num_classes=11)
                    .float()
                    .reshape(x_va.shape[0], -1)
                )
                h_va = F.gelu(m.fc2(F.gelu(m.fc1(oh_va))))
            elif isinstance(m, TinyTransformer):
                ht = m.tok_emb(x_tr) + m.pos_emb[:, : x_tr.shape[1], :]
                hv = m.tok_emb(x_va) + m.pos_emb[:, : x_va.shape[1], :]
                for blk in m.blocks:
                    ht = blk(ht)
                    hv = blk(hv)
                h_tr = m.ln_f(ht.mean(dim=1))
                h_va = m.ln_f(hv.mean(dim=1))
            else:
                raise TypeError(f"Unsupported FT arch: {arch_id}")

        best_vl = 1e9
        best_hw = m.head.weight.detach().clone()
        best_hb = m.head.bias.detach().clone()
        for lr_v in (3e-3, 1e-2):
            head_cp = copy.deepcopy(m.head)
            opt = torch.optim.AdamW(
                head_cp.parameters(), lr=lr_v, weight_decay=1e-4
            )
            for ep in range(80):
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(head_cp(h_tr), y_tr)
                loss.backward()
                opt.step()
                if (ep + 1) % 16 == 0:
                    with torch.no_grad():
                        vl = float(
                            F.cross_entropy(head_cp(h_va), y_va).item()
                        )
                    if vl < best_vl:
                        best_vl = vl
                        best_hw = head_cp.weight.detach().clone()
                        best_hb = head_cp.bias.detach().clone()
        out_sd = {k: v.detach().cpu().clone() for k, v in src_state.items()}
        out_sd["head.weight"] = best_hw.cpu()
        out_sd["head.bias"] = best_hb.cpu()
        return out_sd

    def fit_full_ft_arm(target_only: bool) -> dict[str, torch.Tensor]:
        best_val_loss = 1e9
        best_sd = {k: v.detach().cpu().clone() for k, v in src_state.items()}
        torch.manual_seed(seed)
        m = build_arch(arch_id, init_seed=0).to(device)
        m.load_state_dict(
            {k: v.to(device) for k, v in src_state.items()}, strict=True
        )
        opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=80, eta_min=1e-4
        )
        xt = x_tr_tonly if target_only else x_tr
        yt = y_tr_tonly if target_only else y_tr
        xv = x_va_tonly if target_only else x_va
        yv = y_va_tonly if target_only else y_va

        for ep in range(80):
            m.train()
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(m(xt), yt)
            loss.backward()
            opt.step()
            sched.step()
            if (ep + 1) % 16 == 0:
                m.eval()
                with torch.no_grad():
                    v_loss = float(F.cross_entropy(m(xv), yv).item())
                if v_loss < best_val_loss:
                    best_val_loss = v_loss
                    best_sd = {
                        k: v.detach().cpu().clone()
                        for k, v in m.state_dict().items()
                    }
        return best_sd

    return {
        "frozen_backbone_readout": fit_head_only_fast(),
        "target_only_adamw_ft": fit_full_ft_arm(target_only=True),
        "replay_protected_adamw_ft": fit_full_ft_arm(target_only=False),
    }


def run_exp3_blackbox_kd(
    target_arch: str,
    kd_seqs: np.ndarray,
    source_kd_logits: np.ndarray,
    warm_start_state: dict[str, torch.Tensor] | None = None,
    n_train: int = 156,
    max_epochs: int = 150,
    seed: int = 202612,
    device: str = "cuda",
) -> dict[str, torch.Tensor]:
    """Black-Box Knowledge Distillation counting 100% of distinct source queries
    (e.g. `192`-KD splits `P_enc` internally into `156` train + `36` early-stop!).
    """
    n_tot = kd_seqs.shape[0]
    assert 0 < n_train < n_tot

    x_tr = torch.from_numpy(kd_seqs[:n_train]).long().to(device)
    x_va = torch.from_numpy(kd_seqs[n_train:]).long().to(device)
    t_logits = torch.from_numpy(source_kd_logits).float().to(device)
    p_tr = torch.softmax(t_logits[:n_train], dim=-1)
    y_tr = t_logits[:n_train].argmax(dim=-1)
    p_va = torch.softmax(t_logits[n_train:], dim=-1)

    best_va = 1e9
    best_sd: dict[str, torch.Tensor] | None = None

    # Equal-query 192-KD tests both (1e-3, 3e-3); higher-query uses cosine 3e-3
    lr_grid: tuple[float, ...] = (
        (1e-3, 3e-3) if n_train <= 200 else (3e-3,)
    )
    bsz = min(n_train, 2048)

    for lr_v in lr_grid:
        torch.manual_seed(seed)
        student = build_arch(target_arch, init_seed=seed).to(device)
        if warm_start_state is not None:
            student.load_state_dict(
                {k: v.to(device) for k, v in warm_start_state.items()},
                strict=True,
            )
        opt = torch.optim.AdamW(
            student.parameters(), lr=lr_v, weight_decay=1e-4
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max_epochs, eta_min=1e-4
        )
        for ep in range(max_epochs):
            student.train()
            for st in range(0, n_train, bsz):
                opt.zero_grad(set_to_none=True)
                s_log = student(x_tr[st : st + bsz])
                kl = -(p_tr[st : st + bsz] * F.log_softmax(s_log, dim=-1)).sum(
                    dim=-1
                ).mean()
                ce = F.cross_entropy(s_log, y_tr[st : st + bsz])
                loss = 0.5 * kl + 0.5 * ce
                loss.backward()
                opt.step()
            sched.step()
            if (ep + 1) % 15 == 0 or ep == max_epochs - 1:
                student.eval()
                with torch.no_grad():
                    sv = student(x_va)
                    v_kl = float(
                        -(p_va * F.log_softmax(sv, dim=-1))
                        .sum(dim=-1)
                        .mean()
                        .item()
                    )
                if v_kl < best_va:
                    best_va = v_kl
                    best_sd = {
                        k: v.detach().cpu().clone()
                        for k, v in student.state_dict().items()
                    }
    assert best_sd is not None
    return best_sd


def evaluate_repeng_runtime_hook_non_native(
    arch_id: str,
    src_state: dict[str, torch.Tensor],
    dm_state: dict[str, torch.Tensor],
    dp_state: dict[str, torch.Tensor],
    penc_seqs: np.ndarray,
    eval_seqs: np.ndarray,
    alpha: float = 1.0,
    device: str = "cuda",
) -> np.ndarray:
    """Non-native runtime RepEng activation-steering hook (`h + alpha*(h_+ - h_-)`),
    evaluated strictly in its separate non-native runtime-hook category.
    """
    m_src = build_arch(arch_id, init_seed=0).to(device)
    m_dm = build_arch(arch_id, init_seed=0).to(device)
    m_dp = build_arch(arch_id, init_seed=0).to(device)
    m_src.load_state_dict(
        {k: v.to(device) for k, v in src_state.items()}, strict=True
    )
    m_dm.load_state_dict(
        {k: v.to(device) for k, v in dm_state.items()}, strict=True
    )
    m_dp.load_state_dict(
        {k: v.to(device) for k, v in dp_state.items()}, strict=True
    )
    m_src.eval()
    m_dm.eval()
    m_dp.eval()

    x_p = torch.from_numpy(penc_seqs).long().to(device)
    x_e = torch.from_numpy(eval_seqs).long().to(device)

    def penultimate(m: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if isinstance(m, TinyMLP):
            oh = F.one_hot(x, num_classes=11).float().reshape(x.shape[0], -1)
            return F.gelu(m.fc2(F.gelu(m.fc1(oh))))
        if isinstance(m, TinyTransformer):
            h = m.tok_emb(x) + m.pos_emb[:, : x.shape[1], :]
            for blk in m.blocks:
                h = blk(h)
            return m.ln_f(h.mean(dim=1))
        raise ValueError(f"Unsupported RepEng arch: {arch_id}")

    with torch.no_grad():
        # Weight each probe by donor contrast difference so inactive probes cancel!
        p_dm = torch.softmax(m_dm(x_p), dim=-1)
        p_dp = torch.softmax(m_dp(x_p), dim=-1)
        w_p = 0.5 * (p_dp - p_dm).abs().sum(dim=-1, keepdim=True)  # (192, 1)
        w_sum = torch.clamp(w_p.sum(), min=1e-4)
        steer_vec = (
            (penultimate(m_dp, x_p) - penultimate(m_dm, x_p)) * w_p
        ).sum(dim=0, keepdim=True) / w_sum

        h_eval = penultimate(m_src, x_e) + alpha * steer_vec
        logits = m_src.head(h_eval)
        return logits.detach().cpu().numpy().astype(np.float32)


# ======================================================================
# Cluster Bootstrap Confidence Intervals (`B = 10,000`) & TOST Verdicts
# ======================================================================


def cluster_bootstrap_ci(
    values: list[float] | np.ndarray,
    cluster_ids: list[str],
    n_boot: int = 10000,
    seed: int = 202612,
) -> dict[str, float]:
    """Compute `10,000`-resample cluster-bootstrap mean and 95% `[lcb, ucb]`."""
    vals = np.asarray(values, dtype=np.float64)
    assert len(vals) == len(cluster_ids) and len(vals) > 0
    unique_clusters = sorted(set(cluster_ids))
    k_c = len(unique_clusters)
    c_means = np.array(
        [
            float(
                vals[[i for i, cid in enumerate(cluster_ids) if cid == uc]].mean()
            )
            for uc in unique_clusters
        ],
        dtype=np.float64,
    )
    point = float(vals.mean())
    if k_c <= 1:
        return {
            "mean": round(point, 5),
            "lcb_95": round(point, 5),
            "ucb_95": round(point, 5),
            "n_episodes": len(vals),
            "n_clusters": k_c,
        }
    rng = np.random.default_rng(seed)
    # Weight each cluster by its size so bootstrap targets episode mean
    c_sizes = np.array(
        [sum(1 for cid in cluster_ids if cid == uc) for uc in unique_clusters],
        dtype=np.float64,
    )
    c_sums = c_means * c_sizes
    picks = rng.integers(0, k_c, size=(n_boot, k_c))
    boot_means = c_sums[picks].sum(axis=1) / c_sizes[picks].sum(axis=1)
    lcb = float(np.percentile(boot_means, 2.5))
    ucb = float(np.percentile(boot_means, 97.5))
    return {
        "mean": round(point, 5),
        "lcb_95": round(lcb, 5),
        "ucb_95": round(ucb, 5),
        "n_episodes": len(vals),
        "n_clusters": k_c,
    }


def paired_tost_decision(
    muat_values: list[float] | np.ndarray,
    comp_values: list[float] | np.ndarray,
    cluster_ids: list[str],
    delta: float,
    n_boot: int = 10000,
    seed: int = 202612,
) -> dict[str, Any]:
    """Paired cluster-bootstrap difference `MUAT - Comparator` + TOST verdict."""
    diffs = np.asarray(muat_values, dtype=np.float64) - np.asarray(
        comp_values, dtype=np.float64
    )
    ci = cluster_bootstrap_ci(diffs, cluster_ids, n_boot=n_boot, seed=seed)
    lcb = ci["lcb_95"]
    ucb = ci["ucb_95"]
    if lcb >= delta:
        verdict = "SUPERIOR"
    elif ucb <= -delta:
        verdict = "INFERIOR"
    elif (lcb > -delta) and (ucb < delta):
        verdict = "TIE"
    else:
        verdict = "INCONCLUSIVE"
    return {
        "diff_mean": ci["mean"],
        "diff_lcb_95": lcb,
        "diff_ucb_95": ucb,
        "equivalence_margin_delta": delta,
        "verdict": verdict,
    }


def js_divergence_probs(p: np.ndarray, q: np.ndarray) -> float:
    """Mean Jensen-Shannon divergence (base e, in `[0, ln 2]`) across rows."""
    p_c = np.clip(p.astype(np.float64), 1e-8, 1.0)
    q_c = np.clip(q.astype(np.float64), 1e-8, 1.0)
    p_c = p_c / p_c.sum(axis=-1, keepdims=True)
    q_c = q_c / q_c.sum(axis=-1, keepdims=True)
    m = 0.5 * (p_c + q_c)
    kl_pm = np.sum(p_c * (np.log(p_c) - np.log(m)), axis=-1)
    kl_qm = np.sum(q_c * (np.log(q_c) - np.log(m)), axis=-1)
    return float(0.5 * (kl_pm + kl_qm).mean())
