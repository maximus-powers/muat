"""High-throughput native float16 Tensor-Core + fused float32 master-weight KL polish for Tesla T4.

Key features:
- Native float16 forward/backward on SM75 Tensor Cores (never bfloat16) + fused CUDA AdamW on fp32 master weights.
- Single-sync overflow detection via fused clip_grad_norm_ (zero per-parameter .item() barriers).
- Hybrid LTI + Selective RoPE head wake-up: preserves early conv1d shift + SSM decay heads intact while
  unsaturating upper heads with input_layernorm-gauge-calibrated content W_Q, W_K initialization.
- Fast 256 -> 512 context-length curriculum over multi-domain Mamba teacher top-32 KL + clean prose/induction CE.
"""

from __future__ import annotations

import gc
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

from .corpus import sample_mamba_trajectories
from .synthetic_domains import pack_synthetic_multidomain_sequences


INDUCTION_WORDS: tuple[str, ...] = (
    "river", "mountain", "forest", "ocean", "valley", "island", "desert", "glacier",
    "planet", "galaxy", "comet", "nebula", "crystal", "copper", "silver", "iron",
    "bridge", "castle", "garden", "library", "market", "palace", "station", "temple",
    "violin", "trumpet", "piano", "guitar", "lantern", "compass", "telescope", "journal",
    "falcon", "dolphin", "panther", "sparrow", "oak", "cedar", "maple", "bamboo",
)


def build_clean_word_induction_sequences(
    tokenizer: Any,
    num_seqs: int,
    seq_len: int = 512,
    seed: int = 61501,
) -> torch.Tensor:
    """Create natural English word-list repeat sequences [Pattern ... | Copy ...] for RoPE copy learning."""
    rng = random.Random(seed)
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    rows: list[list[int]] = []
    buf: list[int] = []

    while len(rows) < num_seqs:
        k_words = rng.randint(8, 16)
        chosen = [w.strip() for w in rng.sample(INDUCTION_WORDS, k_words)]
        seq_str = " ".join(chosen)
        text = f"Sequence: {seq_str} | Repeat: {seq_str} | Check: {seq_str}\n"
        ids = tokenizer.encode(text, add_special_tokens=False)
        buf.extend(ids)
        if rng.random() < 0.25:
            buf.append(eos_id)
        while len(buf) >= seq_len and len(rows) < num_seqs:
            rows.append(buf[:seq_len])
            buf = buf[seq_len:]

    return torch.tensor(rows[:num_seqs], dtype=torch.long)


def filter_and_augment_clean_polish_ids(
    polish512_ids: torch.Tensor,
    tokenizer: Any,
) -> torch.Tensor:
    """Remove white-noise random-token sequences and augment with procedural math, Python, and induction."""
    min_tok = polish512_ids.min(dim=1).values
    natural_mask = min_tok < 250
    natural_ids = polish512_ids[natural_mask]
    syn_multi = pack_synthetic_multidomain_sequences(
        tokenizer,
        num_math_seqs=144,
        num_code_seqs=144,
        num_ind_seqs=176,
        seq_len=polish512_ids.shape[1],
        seed=75501,
    )
    combined = torch.cat([natural_ids, syn_multi], dim=0)
    g = torch.Generator().manual_seed(20260412)
    perm = torch.randperm(combined.shape[0], generator=g)
    return combined[perm].contiguous()


def prepare_or_load_multidomain_teacher_bundle(
    cache_dir: Path,
    mamba_repo: str,
    mamba_source: str,
    tokenizer: Any,
    clean_base_ids: torch.Tensor,
    device: torch.device,
    num_teacher_seqs: int = 1024,
    mamba_sample_seqs: int = 256,
    topk: int = 48,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Load or extract multi-domain (Mamba on-policy + post-2023 FineWeb-Edu + word-induction) teacher top-K."""
    if (
        mamba_repo == "state-spaces/mamba-130m-hf"
        and num_teacher_seqs == 1024
        and (cache_dir / "teacher_1024_mamba130m.pt").is_file()
    ):
        return torch.load(str(cache_dir / "teacher_1024_mamba130m.pt"), map_location="cpu", weights_only=False)

    tag = mamba_repo.replace("/", "--")
    cache_file = cache_dir / f"teacher_multidomain_{tag}_n{num_teacher_seqs}_len512.pt"
    if cache_file.is_file():
        return torch.load(str(cache_file), map_location="cpu", weights_only=False)

    t0 = time.monotonic()
    mamba = AutoModelForCausalLM.from_pretrained(
        mamba_source, dtype=torch.float16, trust_remote_code=False
    ).to(device).eval()

    n_onpolicy = min(mamba_sample_seqs, num_teacher_seqs // 4)
    mamba_512 = sample_mamba_trajectories(
        mamba, tokenizer, num_seqs=n_onpolicy, seq_len=512, device=device, seed=91005
    )
    n_rest = num_teacher_seqs - n_onpolicy
    teacher_ids = torch.cat([mamba_512, clean_base_ids[:n_rest]], dim=0)
    g_shuf = torch.Generator().manual_seed(20260420)
    teacher_ids = teacher_ids[torch.randperm(num_teacher_seqs, generator=g_shuf)].contiguous()

    top_v_list: list[torch.Tensor] = []
    top_i_list: list[torch.Tensor] = []
    with torch.no_grad():
        for st in range(0, num_teacher_seqs, batch_size):
            inp = teacher_ids[st : st + batch_size].to(device)
            out = mamba(input_ids=inp)
            vals, idxs = torch.topk(out.logits[:, :-1, :].to(torch.float32), k=topk, dim=-1)
            top_v_list.append(vals.to(torch.float16).cpu())
            top_i_list.append(idxs.to(torch.int32).cpu())
            del out, vals, idxs

    del mamba
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    extract_sec = round(time.monotonic() - t0, 3)
    bundle = {
        "ids": teacher_ids,
        "top_vals": torch.cat(top_v_list, dim=0),
        "top_idx": torch.cat(top_i_list, dim=0),
        "extract_sec": extract_sec,
    }
    torch.save(bundle, str(cache_file))
    return bundle


def compute_chunked_kl_ce_loss(
    h_normed_fp16: torch.Tensor,
    lm_head_weight_fp16: torch.Tensor,
    tgt: torch.Tensor,
    t_vals: torch.Tensor | None = None,
    t_idx: torch.Tensor | None = None,
    kl_weight: float = 0.84,
    seq_chunk: int = 256,
) -> torch.Tensor:
    """Compute fp16 Tensor-Core lm_head projection + fp32 full-vocab cross-entropy / sparse top-K KL."""
    bsz, slen, _ = h_normed_fp16.shape
    total_loss = torch.zeros((), device=h_normed_fp16.device, dtype=torch.float32)
    total_count = 0

    for s0 in range(0, slen, seq_chunk):
        s1 = min(slen, s0 + seq_chunk)
        cnt = bsz * (s1 - s0)
        hc = h_normed_fp16[:, s0:s1, :]
        logits_c = F.linear(hc, lm_head_weight_fp16).to(torch.float32)
        tgt_c = tgt[:, s0:s1]

        if t_vals is not None and t_idx is not None:
            logp = F.log_softmax(logits_c, dim=-1)
            g_logp = torch.gather(logp, dim=-1, index=t_idx[:, s0:s1, :].to(torch.long))
            tp = F.softmax(t_vals[:, s0:s1, :].to(torch.float32), dim=-1)
            t_ent = (tp * tp.clamp(min=1e-12).log()).sum(dim=-1).mean()
            kl_c = -(tp * g_logp).sum(dim=-1).mean() + t_ent
            nll_c = F.nll_loss(logp.reshape(-1, logp.shape[-1]), tgt_c.reshape(-1))
            step_l = kl_weight * kl_c + (1.0 - kl_weight) * nll_c
        else:
            step_l = F.cross_entropy(
                logits_c.reshape(-1, logits_c.shape[-1]),
                tgt_c.reshape(-1),
            )
        total_loss = total_loss + step_l * float(cnt)
        total_count += cnt

    return total_loss / float(max(total_count, 1))


def initialize_hybrid_lti_selective_heads(student: LlamaForCausalLM, seed: int = 20260428) -> None:
    """Keep 3 conv1d lag-shift heads intact; gently wake remaining H-3 heads scaled by 1/sqrt(depth)."""
    g = torch.Generator(device=student.device).manual_seed(seed)
    d_model = int(student.config.hidden_size)
    n_layers = int(student.config.num_hidden_layers)
    n_heads = int(student.config.num_attention_heads)
    head_dim = d_model // n_heads
    keep_lti_dim = min(4, n_heads // 2) * head_dim
    depth_damp = math.sqrt(24.0 / max(float(n_layers), 24.0))
    bias_mul = 0.40 if n_layers <= 24 else 0.68
    with torch.no_grad():
        for lyr in student.model.layers:
            ln_rms = float(lyr.input_layernorm.weight.to(torch.float32).pow(2).mean().sqrt().item())
            base_std = min(0.04, 0.30 / max(ln_rms * math.sqrt(d_model), 1.0))
            sel_std = base_std * (depth_damp if n_layers <= 24 else 0.45 * depth_damp)
            lyr.self_attn.q_proj.bias[keep_lti_dim:].mul_(bias_mul)
            lyr.self_attn.k_proj.bias[keep_lti_dim:].mul_(bias_mul)
            for proj in (lyr.self_attn.q_proj, lyr.self_attn.k_proj):
                z = torch.randn(proj.weight.shape, device=proj.weight.device, dtype=torch.float32, generator=g)
                z[:keep_lti_dim].mul_(0.005 * depth_damp)
                z[keep_lti_dim:].mul_(sel_std)
                proj.weight.copy_((proj.weight.to(torch.float32) + z).to(torch.float16))


def polish_functional_kl(
    student: LlamaForCausalLM,
    teacher_bundle: dict[str, Any],
    extra_clean_ids: torch.Tensor,
    device: torch.device,
    wall_clock_budget_sec: float = 210.0,
    peak_lr: float = 4.8e-4,
    qk_lr: float = 1.2e-3,
    short_seq_batch_size: int = 6,
    full_seq_batch_size: int = 4,
    grad_accum: int = 1,
    freeze_embeddings_and_head: bool = True,
    use_grad_checkpointing: bool = False,
    seed: int = 20260403,
) -> dict[str, Any]:
    """Run strict wall-clock-bounded native-fp16 + fused-fp32-master functional KL polish on Tesla T4."""
    torch.manual_seed(seed)

    student.to(device=device, dtype=torch.float16)
    if freeze_embeddings_and_head:
        initialize_hybrid_lti_selective_heads(student, seed=seed)

    student.train()
    for name, p in student.named_parameters():
        if freeze_embeddings_and_head and ("embed_tokens" in name or "lm_head" in name):
            p.requires_grad_(False)
        else:
            p.requires_grad_(True)

    if use_grad_checkpointing:
        student.gradient_checkpointing_enable()
        if freeze_embeddings_and_head:
            student.enable_input_require_grads()

    qk_16: list[torch.nn.Parameter] = []
    qk_32: list[torch.nn.Parameter] = []
    bias_16: list[torch.nn.Parameter] = []
    bias_32: list[torch.nn.Parameter] = []
    main_16: list[torch.nn.Parameter] = []
    main_32: list[torch.nn.Parameter] = []

    for name, p in student.named_parameters():
        if not p.requires_grad:
            continue
        mp = torch.nn.Parameter(p.detach().to(torch.float32))
        if freeze_embeddings_and_head and ("q_proj.bias" in name or "k_proj.bias" in name):
            bias_16.append(p)
            bias_32.append(mp)
        elif freeze_embeddings_and_head and ("q_proj.weight" in name or "k_proj.weight" in name):
            qk_16.append(p)
            qk_32.append(mp)
        else:
            main_16.append(p)
            main_32.append(mp)

    all16 = qk_16 + bias_16 + main_16
    all32 = qk_32 + bias_32 + main_32

    param_groups: list[dict[str, Any]] = []
    wd_main = 0.0 if freeze_embeddings_and_head else 0.01
    if qk_32:
        param_groups.append({"params": qk_32, "lr": qk_lr, "base": qk_lr, "weight_decay": 0.0})
    if bias_32:
        param_groups.append({"params": bias_32, "lr": 8.0e-5, "base": 8.0e-5, "weight_decay": 0.0})
    if main_32:
        param_groups.append({"params": main_32, "lr": peak_lr, "base": peak_lr, "weight_decay": wd_main})

    optimizer = torch.optim.AdamW(
        param_groups,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=True,
    )

    ids_gpu = teacher_bundle["ids"].to(device=device, dtype=torch.int32)
    tv_gpu = teacher_bundle["top_vals"].to(device=device, dtype=torch.float16)
    ti_gpu = teacher_bundle["top_idx"].to(device=device, dtype=torch.int32)
    extra_gpu = extra_clean_ids.to(device=device, dtype=torch.int32)

    n_t = ids_gpu.shape[0]
    n_e = extra_gpu.shape[0]

    loss_scale = 2048.0
    g = torch.Generator(device=device).manual_seed(seed + 19)

    torch.cuda.synchronize()
    t_start = time.monotonic()
    step = 0
    micro_step = 0
    skipped_overflow = 0
    tokens_processed = 0
    kl_recent: list[float] = []
    initial_kl: float | None = None

    ptr = 0
    ce_ptr = 0
    for p in all16:
        p.grad = None

    while True:
        elapsed = time.monotonic() - t_start
        if elapsed >= wall_clock_budget_sec:
            break

        prog = min(1.0, elapsed / max(wall_clock_budget_sec, 1e-3))
        # Warmup-Stable-Decay (WSD): 6% warmup -> 62% peak plateau -> 32% full-512 cosine anneal
        if prog < 0.06:
            lrm = 0.15 + 0.85 * (prog / 0.06)
        elif prog < 0.68:
            lrm = 1.0
        else:
            lrm = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (prog - 0.68) / 0.32))
        for pg in optimizer.param_groups:
            pg["lr"] = float(pg["base"]) * lrm

        use_short = prog < 0.68
        bsz = short_seq_batch_size if use_short else full_seq_batch_size
        # 67% soft Mamba top-K teacher KL (~1.6 epochs) + 33% single-pass unique stream!
        is_teacher_micro = (micro_step % 3 != 2) or (n_e < bsz)

        if is_teacher_micro:
            if ptr + bsz > n_t:
                perm = torch.randperm(n_t, device=device, generator=g)
                ids_gpu = ids_gpu[perm]
                tv_gpu = tv_gpu[perm]
                ti_gpu = ti_gpu[perm]
                ptr = 0
            seq_full = ids_gpu[ptr : ptr + bsz].to(torch.long)
            tv_full = tv_gpu[ptr : ptr + bsz]
            ti_full = ti_gpu[ptr : ptr + bsz]
            ptr += bsz

            if use_short:
                half_off = 0 if (micro_step % 2 == 0) else 255
                inp = seq_full[:, half_off : half_off + 256]
                tgt = seq_full[:, half_off + 1 : half_off + 257]
                tv = tv_full[:, half_off : half_off + 256]
                ti = ti_full[:, half_off : half_off + 256]
            else:
                inp = seq_full[:, :-1]
                tgt = seq_full[:, 1:]
                tv = tv_full
                ti = ti_full

            hn = student.model(input_ids=inp, use_cache=False).last_hidden_state
            loss = compute_chunked_kl_ce_loss(
                hn, student.lm_head.weight, tgt, tv, ti, kl_weight=0.84, seq_chunk=256
            )
        else:
            if ce_ptr + bsz > n_e:
                perm_e = torch.randperm(n_e, device=device, generator=g)
                extra_gpu = extra_gpu[perm_e]
                ce_ptr = 0
            seq_full = extra_gpu[ce_ptr : ce_ptr + bsz].to(torch.long)
            ce_ptr += bsz
            if use_short:
                half_off = 0 if (micro_step % 2 == 0) else 255
                inp = seq_full[:, half_off : half_off + 256]
                tgt = seq_full[:, half_off + 1 : half_off + 257]
            else:
                inp = seq_full[:, :-1]
                tgt = seq_full[:, 1:]
            hn = student.model(input_ids=inp, use_cache=False).last_hidden_state
            loss = compute_chunked_kl_ce_loss(
                hn, student.lm_head.weight, tgt, None, None, seq_chunk=256
            )

        ((loss / float(grad_accum)) * loss_scale).backward()
        lv = float(loss.detach().item())
        if is_teacher_micro and math.isfinite(lv):
            if initial_kl is None:
                initial_kl = lv
            kl_recent.append(lv)
            if len(kl_recent) > 40:
                kl_recent.pop(0)

        micro_step += 1
        cur_batch_toks = int(inp.numel())

        if micro_step % grad_accum == 0:
            inv_scale = 1.0 / loss_scale
            for p16, p32 in zip(all16, all32):
                p32.grad = (
                    (p16.grad.detach().to(torch.float32) * inv_scale)
                    if p16.grad is not None
                    else torch.zeros_like(p32)
                )
                p16.grad = None

            grad_norm = float(torch.nn.utils.clip_grad_norm_(all32, 1.0).item())
            if not math.isfinite(grad_norm):
                skipped_overflow += 1
                loss_scale = max(loss_scale * 0.5, 16.0)
                optimizer.zero_grad(set_to_none=True)
                continue

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                torch._foreach_copy_(all16, [p.to(torch.float16) for p in all32])

            step += 1
            tokens_processed += cur_batch_toks * grad_accum
            if step % 150 == 0:
                loss_scale = min(loss_scale * 1.25, 16384.0)
                avg_kl = sum(kl_recent) / max(len(kl_recent), 1)
                print(
                    f"[polish] step={step} elapsed={time.monotonic()-t_start:.1f}s/"
                    f"{wall_clock_budget_sec:.1f}s kl_obj={avg_kl:.4f}",
                    flush=True,
                )

    if use_grad_checkpointing:
        student.gradient_checkpointing_disable()

    student.eval()
    torch.cuda.synchronize()
    actual_sec = round(time.monotonic() - t_start, 3)

    del ids_gpu, tv_gpu, ti_gpu, extra_gpu, all32, optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    return {
        "optimizer_steps": step,
        "skipped_overflow_steps": skipped_overflow,
        "micro_batches": micro_step,
        "tokens_processed": tokens_processed,
        "wall_clock_polish_sec": actual_sec,
        "initial_kl_obj": round(initial_kl or 0.0, 5),
        "final_rolling_kl_obj": round(
            sum(kl_recent) / max(len(kl_recent), 1), 5
        ),
        "freeze_embeddings_and_head": freeze_embeddings_and_head,
        "peak_lr": peak_lr,
        "qk_lr": qk_lr,
    }


def build_fresh_random_init_llama(reference_cfg: LlamaConfig, seed: int = 20261219) -> LlamaForCausalLM:
    """Instantiate an identical-architecture LlamaForCausalLM from fresh random initialization."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cfg_copy = LlamaConfig.from_dict(reference_cfg.to_dict())
    model = LlamaForCausalLM(cfg_copy)
    return model.to(dtype=torch.float16)
