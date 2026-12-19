"""Zero-SGD closed-form Mamba SSM to LlamaForCausalLM compiler (Rounds 1 and 2)."""

from __future__ import annotations

import gc
import math
import time
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

from .rope_ssm_kernels import build_layer_qk_parameters, compute_induction_subspaces


def solve_cholesky_ridge_with_bias(
    x: torch.Tensor,
    y: torch.Tensor,
    rel_ridge: float = 1e-2,
    w_prior: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve min_{W, b} ||X W^T + b - Y||_F^2 + lambda ||W - W_prior||_F^2 via GPU Gram + float64 Cholesky."""
    n_samples, p_dim = x.shape
    q_dim = y.shape[1]
    compute_dev = torch.device("cuda") if torch.cuda.is_available() else x.device

    gram = torch.zeros((p_dim + 1, p_dim + 1), dtype=torch.float64, device=compute_dev)
    rhs = torch.zeros((p_dim + 1, q_dim), dtype=torch.float64, device=compute_dev)

    w_prior_dev = (
        w_prior.to(device=compute_dev, dtype=torch.float32) if w_prior is not None else None
    )

    chunk = 4096
    with torch.no_grad():
        for start in range(0, n_samples, chunk):
            xb = x[start : start + chunk].to(device=compute_dev, dtype=torch.float32)
            yb = y[start : start + chunk].to(device=compute_dev, dtype=torch.float32)
            if w_prior_dev is not None:
                yb = yb - (xb @ w_prior_dev.T)
            ones = torch.ones((xb.shape[0], 1), dtype=torch.float32, device=compute_dev)
            xa = torch.cat([xb, ones], dim=1)
            gram.add_((xa.T @ xa).to(torch.float64))
            rhs.add_((xa.T @ yb).to(torch.float64))

        mean_diag = float(torch.diagonal(gram)[:p_dim].mean().item())
        lam = max(rel_ridge * mean_diag, 1e-6)
        reg = torch.zeros(p_dim + 1, dtype=torch.float64, device=compute_dev)
        reg[:p_dim] = lam
        reg[p_dim] = 1e-8 * max(mean_diag, 1.0)
        gram.diagonal().add_(reg)

        try:
            chol = torch.linalg.cholesky(gram)
            sol = torch.cholesky_solve(rhs, chol).cpu()
        except RuntimeError:
            sol = torch.linalg.lstsq(gram.cpu(), rhs.cpu()).solution

    del gram, rhs, w_prior_dev
    weight = sol[:p_dim].T.contiguous()
    if w_prior is not None:
        weight = weight + w_prior.detach().cpu().to(torch.float64)
    bias = sol[p_dim].contiguous()
    return weight, bias


def solve_cholesky_ridge_no_bias(
    x: torch.Tensor,
    y: torch.Tensor,
    rel_ridge: float = 5e-2,
) -> torch.Tensor:
    """Solve min_W ||X W^T - Y||_F^2 + lambda ||W||_F^2 via GPU Gram + float64 Cholesky; returns W [Q, P]."""
    n_samples, p_dim = x.shape
    q_dim = y.shape[1]
    compute_dev = torch.device("cuda") if torch.cuda.is_available() else x.device

    gram = torch.zeros((p_dim, p_dim), dtype=torch.float64, device=compute_dev)
    rhs = torch.zeros((p_dim, q_dim), dtype=torch.float64, device=compute_dev)

    chunk = 4096
    with torch.no_grad():
        for start in range(0, n_samples, chunk):
            xb = x[start : start + chunk].to(device=compute_dev, dtype=torch.float32)
            yb = y[start : start + chunk].to(device=compute_dev, dtype=torch.float32)
            gram.add_((xb.T @ xb).to(torch.float64))
            rhs.add_((xb.T @ yb).to(torch.float64))

        mean_diag = float(torch.diagonal(gram).mean().item())
        lam = max(rel_ridge * mean_diag, 1e-6)
        gram.diagonal().add_(lam)

        try:
            chol = torch.linalg.cholesky(gram)
            sol = torch.cholesky_solve(rhs, chol).cpu()
        except RuntimeError:
            sol = torch.linalg.lstsq(gram.cpu(), rhs.cpu()).solution

    del gram, rhs
    return sol.T.contiguous()


def build_causal_mask_4d(seq_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    mask = torch.zeros((1, 1, seq_len, seq_len), device=device, dtype=dtype)
    upper = torch.triu(torch.ones((seq_len, seq_len), device=device, dtype=torch.bool), diagonal=1)
    mask.masked_fill_(upper, torch.finfo(dtype).min)
    return mask


def init_round1_wv_from_mamba(
    mixer: Any,
    num_heads: int,
    head_dim: int,
    d_model: int,
) -> torch.Tensor:
    """Partition Mamba's in_proj (x-branch) across heads via per-group float64 SVD."""
    with torch.no_grad():
        d_inner = mixer.in_proj.weight.shape[0] // 2
        w_in_x = mixer.in_proj.weight[:d_inner].detach().cpu().to(torch.float64)
        w_conv_sum = mixer.conv1d.weight.detach().cpu().to(torch.float64).squeeze(1).abs().sum(dim=-1)
        weighted_x = w_conv_sum[:, None] * w_in_x

        wv = torch.zeros((num_heads * head_dim, d_model), dtype=torch.float64)
        group_size = max(head_dim, d_inner // num_heads)
        for h in range(num_heads):
            start = (h * (d_inner - group_size)) // max(1, num_heads - 1)
            sub = weighted_x[start : start + group_size]
            _, s, vt = torch.linalg.svd(sub, full_matrices=False)
            k = min(head_dim, vt.shape[0])
            s_scaled = (s[:k] / s[0].clamp(min=1e-6)).sqrt()
            wv[h * head_dim : h * head_dim + k] = s_scaled[:, None] * vt[:k]
        return wv


def extract_mamba_input_subspace(mixer: Any, rank: int = 192) -> torch.Tensor:
    """Orthonormal basis P [d_model, rank] spanning top singular directions of Mamba's in_proj."""
    with torch.no_grad():
        w_in = mixer.in_proj.weight.detach().cpu().to(torch.float64)
        r = min(rank, w_in.shape[1])
        # Fast Gram eigendecomposition on [d, d] instead of [2*d_inner, d] SVD
        gram = w_in.T @ w_in
        evals, evecs = torch.linalg.eigh(gram)
        top_vecs = evecs[:, -r:].flip(dims=[1]).contiguous()
        return top_vecs  # [d_model, r]


def compute_attn_value_features_batched(
    attn_mod: Any,
    rotary_cos: torch.Tensor,
    rotary_sin: torch.Tensor,
    u_normed_cpu: torch.Tensor,
    device: torch.device,
    batch_size: int = 64,
) -> torch.Tensor:
    """Compute concatenated pre-o_proj causal SDPA outputs [N*T, num_heads * head_dim] in fp16 on CUDA."""
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

    n_seqs, seq_len, _ = u_normed_cpu.shape
    num_heads = attn_mod.config.num_attention_heads
    head_dim = attn_mod.head_dim
    outs: list[torch.Tensor] = []

    with torch.no_grad():
        for start in range(0, n_seqs, batch_size):
            ub = u_normed_cpu[start : start + batch_size].to(device=device, dtype=torch.float16)
            bsz = ub.shape[0]
            q = attn_mod.q_proj(ub).view(bsz, seq_len, num_heads, head_dim).transpose(1, 2)
            k = attn_mod.k_proj(ub).view(bsz, seq_len, num_heads, head_dim).transpose(1, 2)
            v = attn_mod.v_proj(ub).view(bsz, seq_len, num_heads, head_dim).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, rotary_cos, rotary_sin)
            ctx = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            ctx = ctx.transpose(1, 2).reshape(bsz * seq_len, num_heads * head_dim)
            outs.append(ctx.to(torch.float32).cpu())
    return torch.cat(outs, dim=0)


def compute_projected_head_contexts_batched(
    attn_mod: Any,
    rotary_cos: torch.Tensor,
    rotary_sin: torch.Tensor,
    u_normed_cpu: torch.Tensor,
    basis_p: torch.Tensor,
    device: torch.device,
    batch_size: int = 64,
) -> list[torch.Tensor]:
    """Compute causal SDPA contexts in r-dim Mamba subspace [N*T, r] using 64-wide fused SDPA chunks."""
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

    n_seqs, seq_len, _ = u_normed_cpu.shape
    num_heads = attn_mod.config.num_attention_heads
    head_dim = attn_mod.head_dim
    r_dim = basis_p.shape[1]
    assert r_dim % head_dim == 0
    n_blocks = r_dim // head_dim
    p_dev = basis_p.to(device=device, dtype=torch.float16)
    head_chunks: list[list[torch.Tensor]] = [[] for _ in range(num_heads)]

    with torch.no_grad():
        for start in range(0, n_seqs, batch_size):
            ub = u_normed_cpu[start : start + batch_size].to(device=device, dtype=torch.float16)
            bsz = ub.shape[0]
            q = attn_mod.q_proj(ub).view(bsz, seq_len, num_heads, head_dim).transpose(1, 2)
            k = attn_mod.k_proj(ub).view(bsz, seq_len, num_heads, head_dim).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, rotary_cos, rotary_sin)
            proj_all = ub @ p_dev  # [bsz, T, r_dim]
            blk_outs: list[torch.Tensor] = []
            for b_i in range(n_blocks):
                v_blk = (
                    proj_all[:, :, b_i * head_dim : (b_i + 1) * head_dim]
                    .unsqueeze(1)
                    .expand(bsz, num_heads, seq_len, head_dim)
                    .contiguous()
                )
                blk_outs.append(F.scaled_dot_product_attention(q, k, v_blk, is_causal=True))
            ctx_sub = torch.cat(blk_outs, dim=-1)  # [bsz, H, T, r_dim]
            for h in range(num_heads):
                head_chunks[h].append(
                    ctx_sub[:, h].reshape(bsz * seq_len, r_dim).to(torch.float16).cpu()
                )
    del p_dev
    return [torch.cat(chunks, dim=0) for chunks in head_chunks]


def solve_block_reduced_rank_ov_subspace(
    head_contexts_sub: list[torch.Tensor],
    basis_p: torch.Tensor,
    target_delta: torch.Tensor,
    head_dim: int,
    reserve_head0_ranks: int = 0,
    rel_ridge: float = 0.16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Block Gauss-Seidel Reduced-Rank Regression in basis_p [d, r] subspace."""
    num_heads = len(head_contexts_sub)
    d_model = target_delta.shape[1]
    p_f64 = basis_p.to(torch.float64)  # [d, r]
    wv_all = torch.zeros((num_heads * head_dim, d_model), dtype=torch.float64)
    wo_all = torch.zeros((d_model, num_heads * head_dim), dtype=torch.float64)

    residual = target_delta.to(torch.float32).clone()

    # Fit induction heads (last 2 heads if present) and lag heads cleanly
    for h in range(num_heads):
        ctx_h = head_contexts_sub[h]  # [N_tok, r]
        offset = reserve_head0_ranks if h == 0 else 0
        avail_rank = head_dim - offset
        if avail_rank <= 0:
            continue

        m_sub = solve_cholesky_ridge_no_bias(ctx_h, residual, rel_ridge=rel_ridge)  # [d, r]
        u_svd, s_svd, vt_svd = torch.linalg.svd(m_sub, full_matrices=False)
        k = min(avail_rank, int(s_svd.numel()))
        s_root = s_svd[:k].clamp(min=0.0).sqrt()

        wo_h = u_svd[:, :k] * s_root.unsqueeze(0)  # [d, k]
        wv_sub_h = s_root.unsqueeze(1) * vt_svd[:k, :]  # [k, r]
        wv_h = wv_sub_h @ p_f64.T  # [k, d]

        r_slice = slice(h * head_dim + offset, h * head_dim + offset + k)
        wv_all[r_slice] = wv_h
        wo_all[:, r_slice] = wo_h

        pred_h = ctx_h.to(torch.float32) @ (wo_h @ wv_sub_h).to(torch.float32).T
        residual.sub_(pred_h)

    return wv_all, wo_all


def fit_data_calibrated_token_readers(
    u_in_cpu: torch.Tensor,
    fit_ids: torch.Tensor,
    embed_weight_cpu: torch.Tensor,
    v_tok: torch.Tensor,
    fit_lag1_key: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fit ridge readers mapping live layer RMSNorm states u_in[t] -> Z_tok(x_t) (and Z_tok(x_{t-1}))."""
    with torch.no_grad():
        n_seqs, seq_len, d_model = u_in_cpu.shape
        rank = v_tok.shape[1]
        # Build unit-normalized 24-dim token identity targets Z_tok(x)
        emb_proj = embed_weight_cpu.to(torch.float32) @ v_tok.to(torch.float32)  # [V, rank]
        emb_proj = emb_proj - emb_proj.mean(dim=0, keepdim=True)
        emb_proj = F.normalize(emb_proj, dim=-1)

        z_curr = emb_proj[fit_ids].reshape(n_seqs * seq_len, rank)
        u_flat = u_in_cpu.reshape(n_seqs * seq_len, d_model)
        q_reader = solve_cholesky_ridge_no_bias(u_flat, z_curr, rel_ridge=0.08)  # [rank, d]

        # Normalize rows so average projected norm is ~1.0
        q_pred = u_flat[:8192].to(torch.float64) @ q_reader.T
        q_rms = q_pred.pow(2).sum(dim=-1).mean().sqrt().clamp(min=1e-4)
        q_reader = q_reader / q_rms

        k_reader: torch.Tensor | None = None
        if fit_lag1_key:
            u_t = u_in_cpu[:, 1:, :].reshape(n_seqs * (seq_len - 1), d_model)
            z_prev = emb_proj[fit_ids[:, :-1]].reshape(n_seqs * (seq_len - 1), rank)
            k_reader = solve_cholesky_ridge_no_bias(u_t, z_prev, rel_ridge=0.08)  # [rank, d]
            k_pred = u_t[:8192].to(torch.float64) @ k_reader.T
            k_rms = k_pred.pow(2).sum(dim=-1).mean().sqrt().clamp(min=1e-4)
            k_reader = k_reader / k_rms

        return q_reader, k_reader


def apply_rmsnorm_cpu(
    h_cpu: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    h_f = h_cpu.to(torch.float32)
    rms = torch.rsqrt(h_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (h_f * rms) * weight.detach().cpu().to(torch.float32)


def compute_swiglu_hidden_batched(
    mlp_mod: Any,
    u_post_flat: torch.Tensor,
    device: torch.device,
    batch_tokens: int = 8192,
) -> torch.Tensor:
    """Compute silu(gate_proj(u)) * up_proj(u) [N_tok, inter_size] on CUDA fp16, returned as CPU fp32."""
    outs: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, u_post_flat.shape[0], batch_tokens):
            ub = u_post_flat[start : start + batch_tokens].to(device=device, dtype=torch.float16)
            g = F.silu(mlp_mod.gate_proj(ub))
            v = mlp_mod.up_proj(ub)
            outs.append((g * v).to(torch.float16).cpu())
    return torch.cat(outs, dim=0)


def calibrate_final_norm_temperature(
    student_model: LlamaForCausalLM,
    mamba_model: Any,
    oof_calib_ids: torch.Tensor,
    device: torch.device,
) -> tuple[float, float, float]:
    """Derivative-free 1D golden-section search on final RMSNorm scalar gain on OUT-OF-FOLD conditioning seqs."""
    sub_ids = oof_calib_ids.to(device)
    with torch.no_grad():
        t_logits = mamba_model(input_ids=sub_ids).logits[:, :-1, :].to(torch.float32)
        t_probs = F.softmax(t_logits, dim=-1)
        del t_logits

        raw_pre_norm: list[torch.Tensor] = []

        def _pre_hook(_mod: Any, inputs: tuple[torch.Tensor, ...]) -> None:
            raw_pre_norm.append(inputs[0].detach().to(torch.float32))

        handle = student_model.model.norm.register_forward_pre_hook(_pre_hook)
        try:
            _ = student_model.model(input_ids=sub_ids)
        finally:
            handle.remove()

        h_pre = raw_pre_norm[0][:, :-1, :]
        eps = float(student_model.config.rms_norm_eps)
        base_w = student_model.model.norm.weight.detach().to(torch.float32)
        h_unit = h_pre * torch.rsqrt(h_pre.pow(2).mean(dim=-1, keepdim=True) + eps) * base_w
        base_logits = F.linear(
            h_unit.to(torch.float16), student_model.lm_head.weight.detach().to(torch.float16)
        ).to(torch.float32)

        tgt = sub_ids[:, 1:]

        def eval_obj(tau: float) -> float:
            scaled_logp = F.log_softmax(base_logits * tau, dim=-1)
            kl_ce = -(t_probs * scaled_logp).sum(dim=-1).mean()
            tok_nll = F.nll_loss(scaled_logp.reshape(-1, scaled_logp.shape[-1]), tgt.reshape(-1))
            return float((0.5 * kl_ce + 0.5 * tok_nll).item())

        ce_unscaled = eval_obj(1.0)
        lo, hi = 0.15, 1.15
        gr = (math.sqrt(5.0) - 1.0) / 2.0
        c = hi - gr * (hi - lo)
        d = lo + gr * (hi - lo)
        fc, fd = eval_obj(c), eval_obj(d)
        for _ in range(18):
            if fc < fd:
                hi, d, fd = d, c, fc
                c = hi - gr * (hi - lo)
                fc = eval_obj(c)
            else:
                lo, c, fc = c, d, fd
                d = lo + gr * (hi - lo)
                fd = eval_obj(d)
        best_tau = 0.5 * (lo + hi)
        ce_best = eval_obj(best_tau)

        student_model.model.norm.weight.data.mul_(best_tau)
        return float(best_tau), float(ce_unscaled), float(ce_best)


def compile_mamba_to_llama_closed_form(
    mamba_source: str,
    compile_ids: torch.Tensor,
    device: torch.device,
    mode: str = "round1",
    num_student_layers: int | None = None,
    intermediate_mult_of_dinner: float = 2.0,
    batch_size: int = 32,
) -> tuple[LlamaForCausalLM, dict[str, Any]]:
    """Compile MambaForCausalLM into a standalone LlamaForCausalLM with 0 gradient steps."""
    t_start = time.monotonic()
    mamba = AutoModelForCausalLM.from_pretrained(
        mamba_source, dtype=torch.float16, trust_remote_code=False
    ).to(device).eval()

    d_model = int(mamba.config.hidden_size)
    d_inner = int(mamba.config.intermediate_size)
    n_mamba_layers = int(mamba.config.num_hidden_layers)
    vocab_size = int(mamba.config.vocab_size)
    head_dim = 64
    assert d_model % head_dim == 0
    num_heads = d_model // head_dim

    if num_student_layers is None:
        num_student_layers = n_mamba_layers if n_mamba_layers <= 24 else (n_mamba_layers // 2)
    assert n_mamba_layers % num_student_layers == 0
    blocks_per_layer = n_mamba_layers // num_student_layers

    inter_size = int(round(d_inner * intermediate_mult_of_dinner / 64.0)) * 64
    inter_size = max(d_inner, inter_size)

    llama_cfg = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=d_model,
        intermediate_size=inter_size,
        num_hidden_layers=num_student_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_heads,
        hidden_act="silu",
        max_position_embeddings=2048,
        rms_norm_eps=float(getattr(mamba.config, "layer_norm_epsilon", 1e-5)),
        bos_token_id=int(getattr(mamba.config, "bos_token_id", 0)),
        eos_token_id=int(getattr(mamba.config, "eos_token_id", 0)),
        pad_token_id=int(getattr(mamba.config, "pad_token_id", 0)),
        tie_word_embeddings=False,
        attention_bias=True,
        mlp_bias=True,
        rope_theta=10000.0,
        dtype="float16",
    )
    prev_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float16)
        student = LlamaForCausalLM(llama_cfg)
    finally:
        torch.set_default_dtype(prev_dtype)
    student.eval()

    with torch.no_grad():
        student.model.embed_tokens.weight.copy_(
            mamba.backbone.embeddings.weight.detach().to(torch.float16)
        )
        student.model.norm.weight.copy_(
            mamba.backbone.norm_f.weight.detach().to(torch.float16)
        )
        student.lm_head.weight.copy_(mamba.lm_head.weight.detach().to(torch.float16))

    # Split conditioning sequences strictly into Cholesky-fit fold and out-of-fold calibration split
    oof_count = 16 if compile_ids.shape[0] > 64 else 8
    fit_ids = compile_ids[:-oof_count].contiguous()
    oof_calib_ids = compile_ids[-oof_count:].contiguous()

    emb_cpu_full = mamba.backbone.embeddings.weight.detach().cpu().to(torch.float32)

    v_tok: torch.Tensor | None = None
    u_null: torch.Tensor | None = None
    carrier_strength = 4.0
    if mode == "round2":
        v_tok, u_null = compute_induction_subspaces(
            mamba.backbone.embeddings.weight,
            mamba.lm_head.weight,
            mamba.backbone.norm_f.weight,
            rank=24,
        )

    n_seqs, seq_len = fit_ids.shape
    n_tokens = n_seqs * seq_len

    with torch.no_grad():
        h_mamba_cpu = emb_cpu_full[fit_ids]
        h_student_cpu = h_mamba_cpu.clone()
        h_student_nocarr_cpu: torch.Tensor | None = None

    student.model.rotary_emb.to(device)
    dummy_pos = torch.arange(seq_len, device=device).unsqueeze(0)
    dummy_h = torch.zeros((1, seq_len, d_model), device=device, dtype=torch.float16)
    with torch.no_grad():
        rotary_cos, rotary_sin = student.model.rotary_emb(dummy_h, dummy_pos)
    causal_mask = build_causal_mask_4d(seq_len, device, torch.float16)

    layer_reports: list[dict[str, Any]] = []

    for s_idx in range(num_student_layers):
        m_start = s_idx * blocks_per_layer
        m_end = m_start + blocks_per_layer
        primary_mamba_blk = mamba.backbone.layers[m_start]
        last_mamba_blk = mamba.backbone.layers[m_end - 1]
        s_layer = student.model.layers[s_idx].to(device)

        h_mamba_next_chunks: list[torch.Tensor] = []
        gated_scan_chunks: list[torch.Tensor] = []

        def _capture_gated_scan(_mod: Any, inputs: tuple[torch.Tensor, ...]) -> None:
            gated_scan_chunks.append(inputs[0].detach().to(torch.float32).cpu())

        hook_handle = last_mamba_blk.mixer.out_proj.register_forward_pre_hook(_capture_gated_scan)
        try:
            with torch.no_grad():
                for start in range(0, n_seqs, batch_size):
                    hm = h_mamba_cpu[start : start + batch_size].to(device=device, dtype=torch.float16)
                    for m_idx in range(m_start, m_end):
                        hm = mamba.backbone.layers[m_idx](hm)
                    h_mamba_next_chunks.append(hm.to(torch.float32).cpu())
        finally:
            hook_handle.remove()

        h_mamba_next_cpu = torch.cat(h_mamba_next_chunks, dim=0)
        gated_scan_flat = torch.cat(gated_scan_chunks, dim=0).reshape(n_tokens, d_inner)
        del h_mamba_next_chunks, gated_scan_chunks

        # At final layer (L-1) in Round 2, preserve U_null carrier injected at L-2 by targeting
        # h_mamba_next - h_student_nocarr (so ridge does not subtract U_null!).
        base_student_for_target = (
            h_student_nocarr_cpu
            if (mode == "round2" and s_idx == num_student_layers - 1 and h_student_nocarr_cpu is not None)
            else h_student_cpu
        )
        target_delta_flat = (h_mamba_next_cpu - base_student_for_target).reshape(n_tokens, d_model)
        h_student_nocarr_cpu = None

        with torch.no_grad():
            s_layer.input_layernorm.weight.copy_(
                primary_mamba_blk.norm.weight.detach().to(torch.float16)
            )
            s_layer.post_attention_layernorm.weight.copy_(
                last_mamba_blk.norm.weight.detach().to(torch.float16)
            )

        u_in_cpu = apply_rmsnorm_cpu(
            h_student_cpu,
            primary_mamba_blk.norm.weight,
            eps=float(llama_cfg.rms_norm_eps),
        )

        # Data-calibrated Slow-RoPE Induction Q/K at final layer (L-1) reading L-2's Lag-1 carrier
        q_ind_proj: torch.Tensor | None = None
        k_ind_proj: torch.Tensor | None = None
        if mode == "round2" and s_idx == num_student_layers - 1 and v_tok is not None:
            q_ind_proj, k_ind_proj = fit_data_calibrated_token_readers(
                u_in_cpu, fit_ids, emb_cpu_full, v_tok, fit_lag1_key=True
            )

        wq, bq, wk, bk, head_roles = build_layer_qk_parameters(
            primary_mamba_blk.mixer,
            layer_idx=s_idx,
            num_student_layers=num_student_layers,
            num_heads=num_heads,
            head_dim=head_dim,
            d_model=d_model,
            mode=mode,
            q_ind_proj=q_ind_proj,
            k_ind_proj=k_ind_proj,
            rope_theta=10000.0,
        )
        with torch.no_grad():
            s_layer.self_attn.q_proj.weight.copy_(wq.to(torch.float16))
            s_layer.self_attn.q_proj.bias.copy_(bq.to(torch.float16))
            s_layer.self_attn.k_proj.weight.copy_(wk.to(torch.float16))
            s_layer.self_attn.k_proj.bias.copy_(bk.to(torch.float16))

        if mode == "round1":
            wv = init_round1_wv_from_mamba(primary_mamba_blk.mixer, num_heads, head_dim, d_model)
            with torch.no_grad():
                s_layer.self_attn.v_proj.weight.copy_(wv.to(torch.float16))
                s_layer.self_attn.v_proj.bias.zero_()

            z_attn = compute_attn_value_features_batched(
                s_layer.self_attn, rotary_cos, rotary_sin, u_in_cpu, device, batch_size=batch_size * 2
            )
            wo, bo = solve_cholesky_ridge_with_bias(z_attn, target_delta_flat, rel_ridge=5e-2)
            with torch.no_grad():
                s_layer.self_attn.o_proj.weight.copy_(wo.to(torch.float16))
                s_layer.self_attn.o_proj.bias.copy_(bo.to(torch.float16))
            a_pred_flat = (z_attn @ wo.to(torch.float32).T) + bo.to(torch.float32)

        else:
            is_carrier_writer = (s_idx == num_student_layers - 2 and v_tok is not None and u_null is not None)
            reserve_r = int(v_tok.shape[1]) if is_carrier_writer and v_tok is not None else 0

            sub_rank = min(256, d_model)
            basis_p = extract_mamba_input_subspace(primary_mamba_blk.mixer, rank=sub_rank)
            head_ctxs_sub = compute_projected_head_contexts_batched(
                s_layer.self_attn,
                rotary_cos,
                rotary_sin,
                u_in_cpu,
                basis_p,
                device,
                batch_size=batch_size * 2,
            )
            wv_rrr, _ = solve_block_reduced_rank_ov_subspace(
                head_ctxs_sub,
                basis_p,
                target_delta_flat,
                head_dim=head_dim,
                reserve_head0_ranks=reserve_r,
                rel_ridge=0.06,
            )
            del head_ctxs_sub, basis_p
            with torch.no_grad():
                s_layer.self_attn.v_proj.weight.copy_(wv_rrr.to(torch.float16))
                s_layer.self_attn.v_proj.bias.zero_()

            z_attn = compute_attn_value_features_batched(
                s_layer.self_attn, rotary_cos, rotary_sin, u_in_cpu, device, batch_size=batch_size * 2
            )
            wo, bo = solve_cholesky_ridge_with_bias(z_attn, target_delta_flat, rel_ridge=0.05)
            if reserve_r > 0:
                wo[:, :reserve_r] = 0.0
            with torch.no_grad():
                s_layer.self_attn.o_proj.weight.copy_(wo.to(torch.float16))
                s_layer.self_attn.o_proj.bias.copy_(bo.to(torch.float16))
            a_pred_flat = (z_attn @ wo.to(torch.float32).T) + bo.to(torch.float32)

        h_mid_cpu = h_student_cpu + a_pred_flat.view(n_seqs, seq_len, d_model)
        u_post_flat = apply_rmsnorm_cpu(
            h_mid_cpu,
            last_mamba_blk.norm.weight,
            eps=float(llama_cfg.rms_norm_eps),
        ).reshape(n_tokens, d_model)

        with torch.no_grad():
            last_mix = last_mamba_blk.mixer
            w_in_x = last_mix.in_proj.weight[:d_inner].detach().cpu().to(torch.float64)
            w_in_z = last_mix.in_proj.weight[d_inner : 2 * d_inner].detach().cpu().to(torch.float64)
            w_conv0 = last_mix.conv1d.weight.detach().cpu().to(torch.float64)[:, 0, -1]
            b_conv = last_mix.conv1d.bias.detach().cpu().to(torch.float64)
            w_out_mamba = last_mix.out_proj.weight.detach().cpu().to(torch.float64)  # [d, d_inner]

            w_gate = torch.zeros((inter_size, d_model), dtype=torch.float64)
            b_gate = torch.zeros((inter_size,), dtype=torch.float64)
            w_up = torch.zeros((inter_size, d_model), dtype=torch.float64)
            b_up = torch.zeros((inter_size,), dtype=torch.float64)
            w_down_prior = torch.zeros((d_model, inter_size), dtype=torch.float64)
            w_down_prior[:, :d_inner] = w_out_mamba

            w_gate[:d_inner] = w_in_z
            b_gate[:d_inner] = 0.0
            w_up[:d_inner] = w_conv0[:, None] * w_in_x
            b_up[:d_inner] = b_conv

            extra = inter_size - d_inner
            if extra > 0:
                if blocks_per_layer >= 2:
                    first_mix = primary_mamba_blk.mixer
                    fx = first_mix.in_proj.weight[:extra].detach().cpu().to(torch.float64)
                    fz = first_mix.in_proj.weight[d_inner : d_inner + extra].detach().cpu().to(torch.float64)
                    fc0 = first_mix.conv1d.weight.detach().cpu().to(torch.float64)[:extra, 0, -1]
                    fb = first_mix.conv1d.bias.detach().cpu().to(torch.float64)[:extra]
                    fo = first_mix.out_proj.weight[:, :extra].detach().cpu().to(torch.float64)
                    w_gate[d_inner:inter_size] = fz
                    b_gate[d_inner:inter_size] = 0.0
                    w_up[d_inner:inter_size] = fc0[:, None] * fx
                    b_up[d_inner:inter_size] = fb
                    w_down_prior[:, d_inner:inter_size] = 0.5 * fo
                else:
                    w_gate[d_inner:inter_size] = (w_conv0[:, None] * w_in_x)[:extra]
                    b_gate[d_inner:inter_size] = b_conv[:extra]
                    w_up[d_inner:inter_size] = w_in_z[:extra]
                    b_up[d_inner:inter_size] = 0.5

            s_layer.mlp.gate_proj.weight.copy_(w_gate.to(torch.float16))
            s_layer.mlp.gate_proj.bias.copy_(b_gate.to(torch.float16))
            s_layer.mlp.up_proj.weight.copy_(w_up.to(torch.float16))
            s_layer.mlp.up_proj.bias.copy_(b_up.to(torch.float16))

        if mode in ("round2", "round2_clean"):
            # Closed-Loop ALS Step A: Solve up_proj[:d_inner] with Mamba lag-0 prior
            with torch.no_grad():
                g1_chunks: list[torch.Tensor] = []
                for start in range(0, n_tokens, 8192):
                    ub = u_post_flat[start : start + 8192].to(device=device, dtype=torch.float16)
                    z1 = F.linear(
                        ub,
                        s_layer.mlp.gate_proj.weight[:d_inner],
                        s_layer.mlp.gate_proj.bias[:d_inner],
                    )
                    g1_chunks.append(F.silu(z1).to(torch.float32).cpu())
                g1 = torch.cat(g1_chunks, dim=0)
                del g1_chunks
                eps_g = 0.22
                pseudo_ssm = (g1 / (g1.pow(2) + eps_g * eps_g)) * gated_scan_flat
                del g1

            w_up1_als, b_up1_als = solve_cholesky_ridge_with_bias(
                u_post_flat,
                pseudo_ssm,
                rel_ridge=0.08,
                w_prior=w_up[:d_inner],
            )
            del pseudo_ssm
            with torch.no_grad():
                s_layer.mlp.up_proj.weight[:d_inner].copy_(w_up1_als.to(torch.float16))
                s_layer.mlp.up_proj.bias[:d_inner].copy_(b_up1_als.to(torch.float16))

        mlp_target_flat = target_delta_flat - a_pred_flat
        swiglu_h = compute_swiglu_hidden_batched(s_layer.mlp, u_post_flat, device)
        if mode == "round1":
            w_down, b_down = solve_cholesky_ridge_with_bias(
                swiglu_h, mlp_target_flat, rel_ridge=5e-2
            )
        else:
            # Bayesian shrinkage toward Mamba's exact analytic out_proj prior!
            w_down, b_down = solve_cholesky_ridge_with_bias(
                swiglu_h,
                mlp_target_flat,
                rel_ridge=0.08,
                w_prior=w_down_prior,
            )
        with torch.no_grad():
            s_layer.mlp.down_proj.weight.copy_(w_down.to(torch.float16))
            s_layer.mlp.down_proj.bias.copy_(b_down.to(torch.float16))

        if mode in ("round2", "round2_clean"):
            # Closed-Loop ALS Pass 2: Refine SelfAttn o_proj given SwiGLU, then re-solve SwiGLU down_proj
            m_pred_flat = (swiglu_h.to(torch.float32) @ w_down.to(torch.float32).T) + b_down.to(torch.float32)
            del swiglu_h
            attn_residual_target = target_delta_flat - m_pred_flat
            wo2, bo2 = solve_cholesky_ridge_with_bias(
                z_attn, attn_residual_target, rel_ridge=0.05
            )
            reserve_r = (
                int(v_tok.shape[1])
                if (s_idx == num_student_layers - 2 and v_tok is not None)
                else 0
            )
            if reserve_r > 0:
                wo2[:, :reserve_r] = 0.0
            with torch.no_grad():
                s_layer.self_attn.o_proj.weight.copy_(wo2.to(torch.float16))
                s_layer.self_attn.o_proj.bias.copy_(bo2.to(torch.float16))
            a_pred_flat = (z_attn @ wo2.to(torch.float32).T) + bo2.to(torch.float32)

            h_mid_cpu = h_student_cpu + a_pred_flat.view(n_seqs, seq_len, d_model)
            u_post_flat = apply_rmsnorm_cpu(
                h_mid_cpu,
                last_mamba_blk.norm.weight,
                eps=float(llama_cfg.rms_norm_eps),
            ).reshape(n_tokens, d_model)

            mlp_target_flat = target_delta_flat - a_pred_flat
            swiglu_h = compute_swiglu_hidden_batched(s_layer.mlp, u_post_flat, device)
            w_down, b_down = solve_cholesky_ridge_with_bias(
                swiglu_h,
                mlp_target_flat,
                rel_ridge=0.08,
                w_prior=w_down_prior,
            )
            with torch.no_grad():
                s_layer.mlp.down_proj.weight.copy_(w_down.to(torch.float16))
                s_layer.mlp.down_proj.bias.copy_(b_down.to(torch.float16))

        del swiglu_h, z_attn, u_post_flat, gated_scan_flat

        # Advance h_student_cpu BEFORE carrier injection if this is Layer L-2
        if mode == "round2" and s_idx == num_student_layers - 2 and v_tok is not None and u_null is not None:
            h_nocarr_chunks: list[torch.Tensor] = []
            with torch.no_grad():
                for start in range(0, n_seqs, batch_size):
                    hs = h_student_cpu[start : start + batch_size].to(device=device, dtype=torch.float16)
                    hs_out = s_layer(
                        hs,
                        attention_mask=causal_mask,
                        position_embeddings=(rotary_cos, rotary_sin),
                    )
                    h_nocarr_chunks.append(hs_out.to(torch.float32).cpu())
            h_student_nocarr_cpu = torch.cat(h_nocarr_chunks, dim=0)
            del h_nocarr_chunks

            # Now wire the data-calibrated Lag-1 token-identity carrier into reserved Head 0 channels!
            r_ind = v_tok.shape[1]
            r_reader, _ = fit_data_calibrated_token_readers(
                u_in_cpu, fit_ids, emb_cpu_full, v_tok, fit_lag1_key=False
            )
            with torch.no_grad():
                s_layer.self_attn.v_proj.weight[:r_ind].copy_(r_reader.to(torch.float16))
                s_layer.self_attn.o_proj.weight[:, :r_ind].copy_(
                    (carrier_strength * u_null).to(torch.float16)
                )

        # Also boost direct token-identity copy OV on final layer's long-horizon induction head
        if mode == "round2" and s_idx == num_student_layers - 1 and v_tok is not None:
            r_copy = min(32, head_dim)
            _, _, vt_copy = torch.linalg.svd(emb_cpu_full[::4].to(torch.float64), full_matrices=False)
            v_copy_basis = vt_copy[:r_copy]  # [r_copy, d] float64
            u_flat_last = u_in_cpu.reshape(n_tokens, d_model)
            emb_targets = emb_cpu_full[fit_ids].reshape(n_tokens, d_model) @ v_copy_basis.to(torch.float32).T
            wv_copy = solve_cholesky_ridge_no_bias(u_flat_last, emb_targets, rel_ridge=0.10)  # [r_copy, d]
            wo_copy = 1.85 * v_copy_basis.T  # [d, r_copy]
            last_h_start = (num_heads - 1) * head_dim
            with torch.no_grad():
                s_layer.self_attn.v_proj.weight[last_h_start : last_h_start + r_copy].add_(
                    0.55 * wv_copy.to(device=device, dtype=torch.float16)
                )
                s_layer.self_attn.o_proj.weight[:, last_h_start : last_h_start + r_copy].add_(
                    0.55 * wo_copy.to(device=device, dtype=torch.float16)
                )

        del u_in_cpu

        h_student_next_chunks: list[torch.Tensor] = []
        with torch.no_grad():
            for start in range(0, n_seqs, batch_size):
                hs = h_student_cpu[start : start + batch_size].to(device=device, dtype=torch.float16)
                hs_out = s_layer(
                    hs,
                    attention_mask=causal_mask,
                    position_embeddings=(rotary_cos, rotary_sin),
                )
                h_student_next_chunks.append(hs_out.to(torch.float32).cpu())
        h_student_next_cpu = torch.cat(h_student_next_chunks, dim=0)
        del h_student_next_chunks

        with torch.no_grad():
            err_norm = float(torch.linalg.norm(h_mamba_next_cpu - h_student_next_cpu).item())
            ref_norm = float(torch.linalg.norm(h_mamba_next_cpu).item())
            delta_err = float(
                torch.linalg.norm(
                    target_delta_flat
                    - (h_student_next_cpu - h_student_cpu).reshape(n_tokens, d_model)
                ).item()
            )
            delta_ref = float(torch.linalg.norm(target_delta_flat).item())
            cos_state = float(
                F.cosine_similarity(
                    h_mamba_next_cpu.reshape(-1, d_model),
                    h_student_next_cpu.reshape(-1, d_model),
                    dim=-1,
                )
                .mean()
                .item()
            )
            r2_delta = 1.0 - (delta_err / max(delta_ref, 1e-8)) ** 2

        layer_reports.append(
            {
                "student_layer": s_idx,
                "mamba_blocks": [m_start, m_end - 1],
                "delta_r2": round(r2_delta, 4),
                "state_cosine": round(cos_state, 5),
                "rel_state_err": round(err_norm / max(ref_norm, 1e-8), 5),
                "head_roles": head_roles,
            }
        )
        print(
            f"[{mode}] layer {s_idx:02d}/{num_student_layers:02d} (mamba {m_start}..{m_end-1}) "
            f"delta_R2={r2_delta:.4f} state_cos={cos_state:.5f} rel_err={err_norm/max(ref_norm,1e-8):.4f}",
            flush=True,
        )

        h_mamba_cpu = h_mamba_next_cpu
        h_student_cpu = h_student_next_cpu
        del target_delta_flat, a_pred_flat, h_mid_cpu
        s_layer.cpu()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del h_mamba_cpu, h_student_cpu, emb_cpu_full
    gc.collect()

    student.to(device)
    tau_norm = 1.0
    ce_before_cal = 0.0
    ce_after_cal = 0.0
    if mode in ("round2", "round2_clean"):
        tau_norm, ce_before_cal, ce_after_cal = calibrate_final_norm_temperature(
            student, mamba, oof_calib_ids, device
        )
        print(
            f"[round2] Out-of-fold RMSNorm temperature tau={tau_norm:.4f} "
            f"(OOF obj {ce_before_cal:.4f} -> {ce_after_cal:.4f})",
            flush=True,
        )

    del mamba
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    elapsed = round(time.monotonic() - t_start, 3)
    summary = {
        "mode": mode,
        "mamba_source": mamba_source,
        "num_student_layers": num_student_layers,
        "blocks_per_layer": blocks_per_layer,
        "hidden_size": d_model,
        "intermediate_size": inter_size,
        "num_attention_heads": num_heads,
        "compile_wall_clock_sec": elapsed,
        "post_compile_gradient_steps": 0,
        "norm_temperature_tau": round(tau_norm, 5),
        "oof_calib_obj_before_tau": round(ce_before_cal, 5),
        "oof_calib_obj_after_tau": round(ce_after_cal, 5),
        "final_layer_state_cosine": layer_reports[-1]["state_cosine"],
        "mean_layer_delta_r2": round(
            sum(r["delta_r2"] for r in layer_reports) / len(layer_reports), 4
        ),
        "layers": layer_reports,
    }
    return student, summary
