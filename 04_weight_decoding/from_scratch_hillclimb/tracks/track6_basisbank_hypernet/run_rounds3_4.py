"""Rounds 3 and 4 multi-coordinate tomographic BasisBank runner for Track 6.

Implements:
- 65,536-position Black-Box Streaming Logit PCA (zero teacher weights accessed) to identify
  the variance-whitened 511-dimensional lexical factor W_lex_511 + exact unigram log-prior
  with bias-free constant intercept carrier inside LlamaForCausalLM.
- GPU-VRAM-resident int8 511-dimensional multi-teacher logit coordinate sketches across
  4,608 x 512 disjoint sequences (2.36M tokens across z_1, z_2, z_3, and Pareto ensemble).
- Unbiased Horvitz-Thompson importance-sampled full-vocabulary functional KL + sliding-window
  fresh stream regularization + exact 49,152-vocabulary softmax calibration polish.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

TRACK_DIR = Path(__file__).resolve().parent
HILLCLIMB_DIR = TRACK_DIR.parent.parent
VERIFIER_SCRIPT = HILLCLIMB_DIR / "verifier" / "verify_from_scratch_external.py"
RUNTIME_ROOT = Path(os.environ.get("MUAT_FS_RUNTIME_ROOT", "/private/tmp/muat-fs-hillclimb"))
EVAL_SLOT_DIR = RUNTIME_ROOT / "eval_slot" / "track6"
WORK_DIR = Path("/content/track6_work")

if str(TRACK_DIR) not in sys.path:
    sys.path.insert(0, str(TRACK_DIR))

from basisbank.disjoint_data import (
    DisjointCorpusPool,
    _generate_parametric_math_items,
    _generate_parametric_python_and_induction_items,
)
from basisbank.export_and_verify import export_hypernet_emission_and_verify
from basisbank.model import BasisBankConfig, BasisBankHypernetwork
from basisbank.optim import HybridMuonAdamW, set_cosine_lr_multiplier
from basisbank.teacher_zoo import BlackBoxTeacherZoo


@torch.no_grad()
def build_or_load_tomographic_lexicon_and_int8_sketches(
    device: torch.device,
    pool: DisjointCorpusPool,
) -> dict[str, Any]:
    """Extract 511-dim whitened black-box lexical basis + 4,608x512 int8 multi-teacher sketches."""
    cache_path = WORK_DIR / "tomo_r512_int8_len512.pt"
    if cache_path.is_file():
        print(f"[track6] Loading cached tomographic basis & int8 sketches from {cache_path}", flush=True)
        return torch.load(str(cache_path), map_location="cpu", weights_only=False)

    t0 = time.monotonic()
    zoo = BlackBoxTeacherZoo(device=device)
    try:
        prose = pool.prose_blocks
        # Reserve prose[0:65536] strictly as P_cond_tomo conditioning probes (excluded from X_fresh training!)
        q_sketch = 528
        gen = torch.Generator(device=device).manual_seed(4242)
        y_sk = torch.zeros((49152, q_sketch), device=device, dtype=torch.float32)
        mean_acc = torch.zeros(49152, device=device, dtype=torch.float64)
        total_pos = 0

        print("[track6] Running 65,536-position Black-Box Streaming Logit PCA (0 weights read)...", flush=True)
        for b_idx in range(32):
            chunk = prose[b_idx * 2048 : (b_idx + 1) * 2048].view(16, 128).to(device)
            lg = zoo.query_ensemble(
                {"z1_prose_base": 0.50, "z2_math_instruct": 0.30, "z3_code_v1_instruct": 0.20},
                chunk,
            )
            l_mat = lg.reshape(-1, 49152).to(torch.float32)
            l_mat = l_mat - l_mat.mean(dim=-1, keepdim=True)
            mean_acc += l_mat.to(torch.float64).sum(dim=0)
            total_pos += int(l_mat.shape[0])
            omega = torch.randn(
                (l_mat.shape[0], q_sketch), device=device, generator=gen, dtype=torch.float32
            )
            y_sk.addmm_(l_mat.T, omega)

        mean_prior = (mean_acc / float(total_pos)).to(torch.float32)
        y_sk = y_sk - torch.outer(
            mean_prior, (mean_prior @ y_sk) / (mean_prior.dot(mean_prior) + 1e-8)
        )
        q_range, _ = torch.linalg.qr(y_sk, mode="reduced")

        b_cov = torch.zeros((q_sketch, q_sketch), device=device, dtype=torch.float32)
        for b_idx in range(32):
            chunk = prose[b_idx * 2048 : (b_idx + 1) * 2048].view(16, 128).to(device)
            lg = zoo.query_ensemble(
                {"z1_prose_base": 0.50, "z2_math_instruct": 0.30, "z3_code_v1_instruct": 0.20},
                chunk,
            )
            l_mat = lg.reshape(-1, 49152).to(torch.float32)
            l_mat = l_mat - l_mat.mean(dim=-1, keepdim=True) - mean_prior.unsqueeze(0)
            proj = l_mat @ q_range
            b_cov.addmm_(proj.T, proj)

        eigvals, eigvecs = torch.linalg.eigh(b_cov)
        idx_desc = torch.argsort(eigvals, descending=True)
        u_511 = (q_range @ eigvecs[:, idx_desc[:511]]).contiguous()
        sigma_511 = torch.sqrt(torch.clamp(eigvals[idx_desc[:511]] / float(total_pos), min=1e-6))
        w_lex_511 = (u_511 * sigma_511.unsqueeze(0)).contiguous()
        del y_sk, q_range, b_cov
        torch.cuda.empty_cache()
        print(
            f"[track6] Tomographic W_lex_511 ready in {time.monotonic() - t0:.1f}s "
            f"(freq_norm={w_lex_511[:4000].norm(dim=-1).mean().item():.2f}, "
            f"rare_norm={w_lex_511[4000:].norm(dim=-1).mean().item():.2f})",
            flush=True,
        )

        # Restrict X_fresh strictly to prose[65536:-32768] so X_fresh cap P_cond_tomo == empty!
        orig_prose = pool.prose_blocks
        pool.prose_blocks = orig_prose[65536 : int(orig_prose.numel()) - 32768]
        try:
            seq_len = 512
            rng = random.Random(304512)
            u_511_f16 = u_511.to(torch.float16)
            inv_sig_f16 = (24.0 / sigma_511).to(torch.float16)
            mp_f16 = mean_prior.to(torch.float16)

            plan: list[tuple[str, str, int, dict[str, float] | str]] = [
                ("prose_z1", "prose", 2432, "z1_prose_base"),
                ("math_z2", "math", 704, "z2_math_instruct"),
                ("code_z3", "code", 704, "z3_code_v1_instruct"),
                (
                    "pareto_ens",
                    "mixed",
                    768,
                    {
                        "z1_prose_base": 0.30,
                        "z2_math_instruct": 0.38,
                        "z3_code_v1_instruct": 0.32,
                    },
                ),
            ]
            splits: dict[str, dict[str, torch.Tensor]] = {}
            q_bsz = 16
            for sp_name, dom, n_seqs, spec in plan:
                ts = time.monotonic()
                ids_out = torch.empty((n_seqs, seq_len), dtype=torch.int32, device="cpu")
                qy_out = torch.empty((n_seqs, seq_len - 1, 511), dtype=torch.int8, device="cpu")
                for st in range(0, n_seqs, q_bsz):
                    cb = min(q_bsz, n_seqs - st)
                    b_ids = pool.sample_batch(dom, cb, seq_len, rng, device)
                    lg = (
                        zoo.query(spec, b_ids)
                        if isinstance(spec, str)
                        else zoo.query_ensemble(spec, b_ids)
                    )[:, :-1, :]
                    lm = lg.to(torch.float32).mean(dim=-1, keepdim=True).to(torch.float16)
                    yc = ((lg - lm - mp_f16) @ u_511_f16) * inv_sig_f16
                    ids_out[st : st + cb] = b_ids.to(torch.int32).cpu()
                    qy_out[st : st + cb] = yc.round().clamp(-127, 127).to(torch.int8).cpu()
                splits[sp_name] = {"ids": ids_out, "q_y": qy_out}
                print(
                    f"  sketched {sp_name}: {n_seqs}x{seq_len} in {time.monotonic() - ts:.1f}s",
                    flush=True,
                )
            t_audit = zoo.audit_summary()
        finally:
            pool.prose_blocks = orig_prose

        bundle = {
            "w_lex_511": w_lex_511.cpu(),
            "mean_prior": mean_prior.cpu(),
            "splits": splits,
            "teacher_audit": t_audit,
        }
        torch.save(bundle, str(cache_path))
        print(
            f"[track6] Saved {cache_path} ({cache_path.stat().st_size / 1e6:.1f} MB) "
            f"in {time.monotonic() - t0:.1f}s.",
            flush=True,
        )
        return bundle
    finally:
        zoo.release_all()
        torch.cuda.empty_cache()
        gc.collect()


def init_tomographic_hypernet(
    cfg: BasisBankConfig,
    w_lex_511: torch.Tensor,
    mean_prior: torch.Tensor,
    device: torch.device,
) -> BasisBankHypernetwork:
    hyper = BasisBankHypernetwork(cfg).to(device)
    with torch.no_grad():
        w_dev = w_lex_511.to(device, dtype=torch.float32)
        mp_dev = mean_prior.to(device, dtype=torch.float32)
        const_col = torch.ones((cfg.vocab_size, 1), device=device, dtype=torch.float32)
        u_init = torch.cat([w_dev, const_col], dim=1).contiguous()
        hyper.lexical_bank.u_vocab.copy_(u_init)

        in_scale = 0.60 / max(1e-4, float(w_dev.norm(dim=-1).mean().item()))
        hyper.lexical_bank.v_in.mul_(in_scale * 2.0)
        hyper.lexical_bank.v_in[:, 0].zero_()
        hyper.lexical_bank.v_in[511, :] = 0.0
        hyper.lexical_bank.v_in[511, 0] = 1.50

        hyper.lexical_bank.v_out.mul_(2.0 / math.sqrt(float(cfg.hidden_size)))
        hyper.lexical_bank.v_out[:, 0].zero_()
        hyper.lexical_bank.v_out[511, :].zero_()
        hyper.lexical_bank.log_output_gain.zero_()

        # Coordinate 0 of final_norm(h_L) carries positive intercept ~ +21.0
        hyper.lexical_bank.freq_dir.zero_()
        hyper.lexical_bank.freq_dir[0] = 1.0 / 21.0
        hyper.lexical_bank.vocab_freq_scale.copy_(mp_dev)
    return hyper


def horvitz_thompson_sampled_kl_and_ce(
    hyper: BasisBankHypernetwork,
    s_hid_3d: torch.Tensor,
    z_cur: torch.Tensor,
    qy_3d: torch.Tensor | None,
    b_ids: torch.Tensor,
    w_lex_div24_f16: torch.Tensor,
    mp_f16: torch.Tensor,
    in_mask_buf: torch.Tensor,
    inv_map_buf: torch.Tensor,
    core_k: int = 2560,
    tail_m: int = 2560,
    kl_weight: float = 0.85,
) -> tuple[torch.Tensor, float, float]:
    """Unbiased Horvitz-Thompson full-vocabulary sampled softmax KL + CE on T4 FP16 Tensor Cores."""
    s_hid = s_hid_3d[:, :-1, :].reshape(-1, s_hid_3d.shape[-1])
    tg_flat = b_ids[:, 1:].reshape(-1)

    in_mask_buf.zero_()
    in_mask_buf[:core_k] = True
    in_mask_buf[tg_flat] = True
    det_ids = torch.nonzero(in_mask_buf, as_tuple=False).squeeze(-1)
    rem_ids = torch.nonzero(~in_mask_buf, as_tuple=False).squeeze(-1)
    perm_r = torch.randperm(rem_ids.numel(), device=s_hid.device)[:tail_m]
    tail_ids = rem_ids[perm_r]
    s_ids = torch.cat([det_ids, tail_ids], dim=0)

    ht_corr = torch.zeros(s_ids.numel(), device=s_hid.device, dtype=torch.float32)
    ht_corr[det_ids.numel() :] = math.log(float(rem_ids.numel()) / float(tail_m))

    inv_map_buf[s_ids] = torch.arange(s_ids.numel(), device=s_hid.device, dtype=torch.long)
    local_tg = inv_map_buf[tg_flat]

    with torch.amp.autocast("cuda", dtype=torch.float16):
        z_vec = z_cur.to(device=s_hid.device, dtype=torch.float32).view(-1)
        g_out = hyper.lexical_bank._output_gain() * (1.0 + hyper.lexical_bank.z_gate_out(z_vec))
        p_out = (g_out.unsqueeze(1) * hyper.lexical_bank.v_out).to(torch.float16)
        low_h = F.linear(s_hid, p_out)
        u_sub = hyper.lexical_bank.u_vocab[s_ids].to(torch.float16)
        f_proj = (s_hid * hyper.lexical_bank.freq_dir.to(torch.float16)).sum(dim=-1, keepdim=True)
        s_sub_lg = F.linear(low_h, u_sub) + f_proj * hyper.lexical_bank.vocab_freq_scale[
            s_ids
        ].to(torch.float16).unsqueeze(0)

        if qy_3d is not None:
            w_sub = w_lex_div24_f16[s_ids]
            t_sub_lg = F.linear(qy_3d.reshape(-1, 511).to(torch.float16), w_sub) + mp_f16[
                s_ids
            ].unsqueeze(0)
        else:
            t_sub_lg = None

    s_lp = F.log_softmax(s_sub_lg.to(torch.float32) + ht_corr.unsqueeze(0), dim=-1)
    nll = -s_lp.gather(-1, local_tg.unsqueeze(-1)).squeeze(-1).mean()
    if t_sub_lg is None:
        return nll, 0.0, float(nll.detach().item())

    with torch.no_grad():
        t_lp = F.log_softmax(t_sub_lg.to(torch.float32) + ht_corr.unsqueeze(0), dim=-1)
    kl = F.kl_div(s_lp, t_lp, log_target=True, reduction="batchmean")
    loss = kl_weight * kl + (1.0 - kl_weight) * nll
    return loss, float(kl.detach().item()), float(nll.detach().item())


def exact_full_vocab_kl_step(
    hyper: BasisBankHypernetwork,
    s_hid_3d: torch.Tensor,
    z_cur: torch.Tensor,
    qy_3d: torch.Tensor,
    b_ids: torch.Tensor,
    w_lex_div24_T_f16: torch.Tensor,
    mp_f16: torch.Tensor,
    kl_weight: float = 0.85,
    chunk_tokens: int = 1536,
) -> tuple[torch.Tensor, float, float]:
    """Exact 49,152-way full-vocabulary functional KL step for final partition calibration."""
    s_hid = s_hid_3d[:, :-1, :].reshape(-1, s_hid_3d.shape[-1])
    qy_flat = qy_3d.reshape(-1, 511)
    tg_flat = b_ids[:, 1:].reshape(-1)
    n_tok = int(tg_flat.numel())
    loss_tot = torch.zeros((), device=s_hid.device, dtype=torch.float32)
    kl_acc = 0.0
    ce_acc = 0.0

    for cs in range(0, n_tok, chunk_tokens):
        ce_i = min(n_tok, cs + chunk_tokens)
        fr = float(ce_i - cs) / float(n_tok)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            slg = hyper.lexical_bank.lm_head_fast(s_hid[cs:ce_i], z_cur)
            tlg = qy_flat[cs:ce_i].to(torch.float16) @ w_lex_div24_T_f16 + mp_f16
        s_lp = F.log_softmax(slg.to(torch.float32), dim=-1)
        with torch.no_grad():
            t_lp = F.log_softmax(tlg.to(torch.float32), dim=-1)
        kl = F.kl_div(s_lp, t_lp, log_target=True, reduction="batchmean")
        nll = -s_lp.gather(-1, tg_flat[cs:ce_i].unsqueeze(-1)).squeeze(-1).mean()
        loss_tot = loss_tot + fr * (kl_weight * kl + (1.0 - kl_weight) * nll)
        kl_acc += fr * float(kl.detach().item())
        ce_acc += fr * float(nll.detach().item())
    return loss_tot, kl_acc, ce_acc


@torch.no_grad()
def eval_true_fineweb_dev_ppl(
    hyper: BasisBankHypernetwork,
    z: torch.Tensor,
    fineweb_dev_tokens: torch.Tensor,
    device: torch.device,
    seq_len: int = 512,
) -> tuple[float, float, float]:
    """Evaluate total, freq(<4k), and rare(>=4k) PPL on unseen FineWeb-Edu slice."""
    hyper.eval()
    nll, cnt, fn, fc, rn, rc = 0.0, 0, 0.0, 0, 0.0, 0
    for s in range(0, int(fineweb_dev_tokens.numel()) - 1, seq_len):
        ch = fineweb_dev_tokens[s : s + seq_len + 1].to(device)
        if ch.numel() < 2:
            continue
        with torch.amp.autocast("cuda", dtype=torch.float16):
            h = hyper.forward_hidden(ch[:-1].unsqueeze(0), z, use_checkpoint=False)
            lg = hyper.lexical_bank.lm_head_fast(h[0], z).to(torch.float32)
        ls = F.cross_entropy(lg, ch[1:], reduction="none")
        nll += float(ls.sum().item())
        cnt += int(ls.numel())
        mf = ch[1:] < 4000
        fn += float(ls[mf].sum().item())
        fc += int(mf.sum().item())
        rn += float(ls[~mf].sum().item())
        rc += int((~mf).sum().item())
    hyper.train()
    return (
        math.exp(min(20.0, nll / max(1, cnt))),
        math.exp(min(20.0, fn / max(1, fc))),
        math.exp(min(20.0, rn / max(1, rc))),
    )


def build_optimizer(
    hyper: BasisBankHypernetwork,
    muon_lr: float,
    lexical_lr: float,
    ctrl_lr: float,
    train_u_vocab: bool,
) -> HybridMuonAdamW:
    hyper.lexical_bank.u_vocab.requires_grad_(train_u_vocab)
    muon_p, lex_p, ctrl_p = [], [], []
    for n, p in hyper.named_parameters():
        if not p.requires_grad:
            continue
        if "u_vocab" in n:
            lex_p.append(p)
        elif p.ndim == 2 and any(k in n for k in ("u_bank", "v_bank", "v_in", "v_out")):
            muon_p.append(p)
        else:
            ctrl_p.append(p)
    return HybridMuonAdamW(
        muon_params=muon_p,
        lexical_params=lex_p,
        ctrl_params=ctrl_p,
        muon_lr=muon_lr,
        lexical_lr=lexical_lr,
        ctrl_lr=ctrl_lr,
        weight_decay=0.002,
    )


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["round3", "round4", "both"], default="both")
    p.add_argument("--r3-sec", type=float, default=840.0)
    p.add_argument("--r4-sec", type=float, default=420.0)
    args = p.parse_args()

    dev = torch.device("cuda")
    pool_b = torch.load(
        str(WORK_DIR / "disjoint_pool_and_coords.pt"), map_location="cpu", weights_only=False
    )
    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M", trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id or 0

    pool = DisjointCorpusPool(
        prose_blocks=pool_b["prose_blocks"],
        math_blocks=pool_b["math_blocks"],
        code_blocks=pool_b["code_blocks"],
        audit=pool_b["audit"],
    )
    coords: dict[str, torch.Tensor] = pool_b["coords"]
    sig_hashes: dict[str, str] = pool_b["sig_hashes"]

    tomo = build_or_load_tomographic_lexicon_and_int8_sketches(dev, pool)
    w_lex_511: torch.Tensor = tomo["w_lex_511"].to(dev)
    mean_prior: torch.Tensor = tomo["mean_prior"].to(dev)
    teacher_audit = tomo["teacher_audit"]

    # Move ALL 1.20 GB of int8 multi-teacher sketches directly into T4 GPU VRAM for 0-ms gather!
    gpu_splits: dict[str, dict[str, torch.Tensor]] = {}
    for k, sp in tomo["splits"].items():
        gpu_splits[k] = {
            "ids": sp["ids"].to(dev, non_blocking=True),
            "q_y": sp["q_y"].to(dev, non_blocking=True),
        }
    del tomo
    torch.cuda.empty_cache()

    # Reserve FineWeb-Edu slice [2,400,000 : 2,416,384] strictly as disjoint FineWeb-Edu dev monitor
    # and restrict training prose_blocks to [65536 : 2,400,000] so dev monitor is 100% unseen!
    orig_prose = pool.prose_blocks
    fw_dev_slice = orig_prose[2_400_000 : 2_416_384].clone()
    pool.prose_blocks = orig_prose[65536:2_400_000]

    z1 = coords["z1_prose_base"].to(dev)
    z2 = coords["z2_math_instruct"].to(dev)
    z3 = coords["z3_code_v1_instruct"].to(dev)
    z_bary = (z1 + z2 + z3) / math.sqrt(3.0)
    z_star = -0.20 * z1 + 0.65 * z2 + 0.65 * z3

    w_lex_div24_f16 = (w_lex_511 / 24.0).to(torch.float16).contiguous()
    w_lex_div24_T_f16 = w_lex_div24_f16.T.contiguous()
    mp_f16 = mean_prior.to(torch.float16).contiguous()
    in_mask_buf = torch.zeros(49152, device=dev, dtype=torch.bool)
    inv_map_buf = torch.empty(49152, device=dev, dtype=torch.long)

    r3_ckpt = WORK_DIR / "round3_tomo_r512_phi.pt"
    r3_rec = TRACK_DIR / "receipts" / "round_003_multicoord_longctx_basisbank_seq384.json"

    if args.stage in ("round3", "both") and not (r3_ckpt.is_file() and r3_rec.is_file()):
        cfg3 = BasisBankConfig(
            hidden_size=512,
            intermediate_size=1536,
            num_hidden_layers=12,
            num_attention_heads=8,
            num_key_value_heads=4,
            lexical_rank=512,
            num_templates=16,
            template_subrank=32,
            coord_dim=32,
            controller_dim=256,
            checkpoint_segment_size=6,
            init_seed=20261203,
        )
        hyper3 = init_tomographic_hypernet(cfg3, w_lex_511, mean_prior, dev)
        print(
            f"\n=== ROUND 3: Multi-Coordinate Tomographic BasisBank r_v=512, B=16, seq_len=384 "
            f"(|phi|={hyper3.num_hypernet_parameters():,} params, budget={args.r3_sec:.0f}s) ===",
            flush=True,
        )
        # True-scale Muon LR = 0.095 (* 0.2 inside optim = 0.019 standard Muon step!)
        opt3 = build_optimizer(
            hyper3, muon_lr=0.095, lexical_lr=1.5e-4, ctrl_lr=3.5e-3, train_u_vocab=False
        )
        scaler3 = torch.amp.GradScaler("cuda")
        rng3 = random.Random(33303)

        bsz = 12
        slen = 384
        est_steps = max(2000, int(args.r3_sec * 5.2))
        t_start = time.monotonic()
        step3 = 0
        tok3 = 0
        hyper3.train()

        while (time.monotonic() - t_start) < args.r3_sec:
            el = time.monotonic() - t_start
            set_cosine_lr_multiplier(opt3, step3, est_steps, warmup_steps=50, min_lr_ratio=0.16)
            mode = step3 % 8
            opt3.zero_grad(set_to_none=True)

            # Final 75s: interleave exact 49,152-way full-vocab KL every 3rd step for sharp partition calibration!
            use_exact_full = (args.r3_sec - el < 75.0) and (step3 % 3 == 0)

            if mode == 7 and not use_exact_full:
                z_cur = z_bary if (step3 % 2 == 0) else z_star
                b_ids = pool.sample_batch("prose" if (step3 % 4 == 0) else "mixed", bsz, slen, rng3, dev)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    s_hid = hyper3.forward_hidden(b_ids, z_cur, use_checkpoint=False)
                loss, kl_v, ce_v = horvitz_thompson_sampled_kl_and_ce(
                    hyper3, s_hid, z_cur, None, b_ids, w_lex_div24_f16, mp_f16, in_mask_buf, inv_map_buf
                )
            else:
                if mode in (0, 1, 2):
                    z_cur, sp_key = z1, "prose_z1"
                elif mode == 3:
                    z_cur, sp_key = z2, "math_z2"
                elif mode == 4:
                    z_cur, sp_key = z3, "code_z3"
                elif mode == 5:
                    z_cur, sp_key = z_bary, "prose_z1"
                else:
                    z_cur, sp_key = z_star, "pareto_ens"

                sp = gpu_splits[sp_key]
                n_sp = int(sp["ids"].shape[0])
                off = rng3.randint(0, 512 - slen)
                ix = torch.tensor([rng3.randrange(n_sp) for _ in range(bsz)], device=dev, dtype=torch.long)
                b_ids = sp["ids"][ix, off : off + slen].to(torch.long)
                qy = sp["q_y"][ix, off : off + slen - 1, :]

                with torch.amp.autocast("cuda", dtype=torch.float16):
                    s_hid = hyper3.forward_hidden(b_ids, z_cur, use_checkpoint=False)

                if use_exact_full:
                    loss, kl_v, ce_v = exact_full_vocab_kl_step(
                        hyper3, s_hid, z_cur, qy, b_ids, w_lex_div24_T_f16, mp_f16
                    )
                else:
                    loss, kl_v, ce_v = horvitz_thompson_sampled_kl_and_ce(
                        hyper3,
                        s_hid,
                        z_cur,
                        qy,
                        b_ids,
                        w_lex_div24_f16,
                        mp_f16,
                        in_mask_buf,
                        inv_map_buf,
                    )

            scaler3.scale(loss).backward()
            scaler3.unscale_(opt3)
            torch.nn.utils.clip_grad_norm_(hyper3.parameters(), 1.0)
            scaler3.step(opt3)
            scaler3.update()

            step3 += 1
            tok3 += int(b_ids.numel())
            if step3 % 300 == 0:
                pt, pft, prt = eval_true_fineweb_dev_ppl(hyper3, z_bary, fw_dev_slice, dev)
                print(
                    f"  [R3] step={step3} el={el:.1f}s/{args.r3_sec:.0f}s ({tok3/el:.0f} tok/s) "
                    f"kl={kl_v:.3f} ce={ce_v:.3f} | UNSEEN_FW total={pt:.2f} freq={pft:.2f} rare={prt:.2f}",
                    flush=True,
                )

        r3_sec_actual = round(time.monotonic() - t_start, 3)
        pt, pft, prt = eval_true_fineweb_dev_ppl(hyper3, z_bary, fw_dev_slice, dev)
        print(
            f"[R3-DONE] {step3} steps in {r3_sec_actual:.1f}s: UNSEEN_FW total={pt:.2f} freq={pft:.2f} rare={prt:.2f}",
            flush=True,
        )
        torch.save(
            {
                "cfg": cfg3.to_dict(),
                "state_dict": hyper3.state_dict(),
                "wall_clock_sec": r3_sec_actual,
                "steps": step3,
                "tokens": tok3,
            },
            str(r3_ckpt),
        )
        if not r3_rec.is_file():
            export_hypernet_emission_and_verify(
                hypernet=hyper3,
                z=z_bary,
                tokenizer=tok,
                eval_slot_dir=EVAL_SLOT_DIR,
                verifier_script=VERIFIER_SCRIPT,
                round_num=3,
                run_id="multicoord_longctx_basisbank_seq384",
                provenance_extra={
                    "wall_clock_train_sec": r3_sec_actual,
                    "matched_wall_clock_random_init_receipt": (
                        "04_weight_decoding/from_scratch_hillclimb/tracks/"
                        "track6_basisbank_hypernet/receipts/round_001_matched_wallclock_random_init_control.json"
                    ),
                    "gradient_steps": step3,
                    "trained_tokens": tok3,
                    "seq_len": slen,
                    "lexical_synthesis": "65536_pos_blackbox_logit_pca_whitened_r512_plus_intercept",
                    "kl_formulation": "horvitz_thompson_unbiased_sampled_kl_plus_exact_fullvocab_calibration",
                    "behavioral_coordinate_id": "z_simplex_barycenter",
                    "behavioral_coordinates_conditioned": list(coords.keys()),
                    "behavioral_signature_sha256": sig_hashes,
                    "teacher_oracles": [
                        "HuggingFaceTB/SmolLM2-360M",
                        "HuggingFaceTB/SmolLM2-360M-Instruct",
                        "HuggingFaceTB/SmolLM-360M-Instruct",
                    ],
                    "teacher_audit": teacher_audit,
                    "disjoint_corpus_audit": {
                        **pool.audit,
                        "tomography_probe_tokens_excluded_from_x_fresh": 65536,
                    },
                },
            )
        del hyper3, opt3, scaler3
        torch.cuda.empty_cache()
        gc.collect()

    if args.stage in ("round4", "both"):
        r3_b = torch.load(str(r3_ckpt), map_location="cpu", weights_only=False)
        cfg4 = BasisBankConfig(**r3_b["cfg"])
        hyper4 = BasisBankHypernetwork(cfg4).to(dev)
        hyper4.load_state_dict(r3_b["state_dict"], strict=True)

        r4_ckpt = WORK_DIR / "round4_pareto_r512_phi.pt"
        if r4_ckpt.is_file():
            b4 = torch.load(str(r4_ckpt), map_location="cpu", weights_only=False)
            hyper4.load_state_dict(b4["state_dict"], strict=True)
            cum_sec = float(b4["wall_clock_sec"])
            cum_steps = int(b4["steps"])
            cum_tok = int(b4["tokens"])
        else:
            print(
                f"\n=== ROUND 4: Specialist Differentiation & Extrapolated Pareto z* at seq_len=512 "
                f"(budget={args.r4_sec:.0f}s) ===",
                flush=True,
            )
            opt4 = build_optimizer(
                hyper4, muon_lr=0.042, lexical_lr=1.5e-4, ctrl_lr=2.0e-3, train_u_vocab=False
            )
            scaler4 = torch.amp.GradScaler("cuda")
            rng4 = random.Random(44404)

            bsz4 = 8
            slen4 = 512
            est4 = max(1400, int(args.r4_sec * 4.2))
            eos_id = int(tok.eos_token_id if tok.eos_token_id is not None else 0)
            py_aligned = [
                x
                for x in _generate_parametric_python_and_induction_items(rng4, 900)
                if x.startswith("def ")
            ]
            math_aligned = _generate_parametric_math_items(rng4, 900)

            def pack_aligned_items(items_pool: list[str]) -> torch.Tensor:
                rows_p: list[torch.Tensor] = []
                for _ in range(bsz4):
                    cur_ids: list[int] = []
                    while len(cur_ids) < slen4:
                        cur_ids.extend(
                            tok.encode(rng4.choice(items_pool), add_special_tokens=False)
                            + [eos_id]
                        )
                    rows_p.append(torch.tensor(cur_ids[:slen4], dtype=torch.long))
                return torch.stack(rows_p, dim=0).to(dev)

            t_start = time.monotonic()
            step4 = 0
            tok4 = 0
            hyper4.train()

            while (time.monotonic() - t_start) < args.r4_sec:
                el = time.monotonic() - t_start
                set_cosine_lr_multiplier(opt4, step4, est4, warmup_steps=30, min_lr_ratio=0.15)
                slot = step4 % 7
                opt4.zero_grad(set_to_none=True)
                # Final 180s: 100% consecutive exact 49,152-way full-vocabulary KL calibration!
                in_exact_polish = (args.r4_sec - el) <= 180.0

                if not in_exact_polish and slot in (5, 6):
                    if slot == 5:
                        z_cur = z2 if (step4 % 2 == 0) else z_star
                        b_ids = pack_aligned_items(math_aligned)
                    else:
                        z_cur = z3 if (step4 % 2 == 0) else z_star
                        b_ids = pack_aligned_items(py_aligned)
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        s_hid = hyper4.forward_hidden(b_ids, z_cur, use_checkpoint=False)
                    loss, kl_v, ce_v = horvitz_thompson_sampled_kl_and_ce(
                        hyper4, s_hid, z_cur, None, b_ids, w_lex_div24_f16, mp_f16, in_mask_buf, inv_map_buf
                    )
                else:
                    p_slot = step4 % 5
                    if p_slot == 0:
                        z_cur, sp_key = z1, "prose_z1"
                    elif p_slot == 1:
                        z_cur, sp_key = z2, "math_z2"
                    elif p_slot == 2:
                        z_cur, sp_key = z3, "code_z3"
                    elif p_slot == 3:
                        z_cur, sp_key = z_star, "pareto_ens"
                    else:
                        z_cur, sp_key = z_star, "prose_z1"

                    sp = gpu_splits[sp_key]
                    n_sp = int(sp["ids"].shape[0])
                    ix = torch.tensor(
                        [rng4.randrange(n_sp) for _ in range(bsz4)], device=dev, dtype=torch.long
                    )
                    b_ids = sp["ids"][ix, :slen4].to(torch.long)
                    qy = sp["q_y"][ix, : slen4 - 1, :]

                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        s_hid = hyper4.forward_hidden(b_ids, z_cur, use_checkpoint=False)

                    if in_exact_polish:
                        loss, kl_v, ce_v = exact_full_vocab_kl_step(
                            hyper4, s_hid, z_cur, qy, b_ids, w_lex_div24_T_f16, mp_f16
                        )
                    else:
                        loss, kl_v, ce_v = horvitz_thompson_sampled_kl_and_ce(
                            hyper4,
                            s_hid,
                            z_cur,
                            qy,
                            b_ids,
                            w_lex_div24_f16,
                            mp_f16,
                            in_mask_buf,
                            inv_map_buf,
                        )

                scaler4.scale(loss).backward()
                scaler4.unscale_(opt4)
                torch.nn.utils.clip_grad_norm_(hyper4.parameters(), 1.0)
                scaler4.step(opt4)
                scaler4.update()

                step4 += 1
                tok4 += int(b_ids.numel())
                if step4 % 250 == 0:
                    pt, pft, prt = eval_true_fineweb_dev_ppl(hyper4, z_star, fw_dev_slice, dev)
                    print(
                        f"  [R4] step={step4} el={el:.1f}s/{args.r4_sec:.0f}s "
                        f"kl={kl_v:.3f} ce={ce_v:.3f} | UNSEEN_FW(z*) total={pt:.2f} freq={pft:.2f} rare={prt:.2f}",
                        flush=True,
                    )

            cum_sec = round(float(r3_b["wall_clock_sec"]) + (time.monotonic() - t_start), 3)
            cum_steps = int(r3_b["steps"]) + step4
            cum_tok = int(r3_b["tokens"]) + tok4
            torch.save(
                {
                    "cfg": cfg4.to_dict(),
                    "state_dict": hyper4.state_dict(),
                    "wall_clock_sec": cum_sec,
                    "steps": cum_steps,
                    "tokens": cum_tok,
                },
                str(r4_ckpt),
            )
            del opt4, scaler4
            torch.cuda.empty_cache()

        base_prov = {
            "wall_clock_train_sec": cum_sec,
            "matched_wall_clock_random_init_receipt": (
                "04_weight_decoding/from_scratch_hillclimb/tracks/"
                "track6_basisbank_hypernet/receipts/round_001_matched_wallclock_random_init_control.json"
            ),
            "gradient_steps": cum_steps,
            "trained_tokens": cum_tok,
            "seq_len": 512,
            "lexical_synthesis": "65536_pos_blackbox_logit_pca_whitened_r512_plus_intercept",
            "kl_formulation": "horvitz_thompson_unbiased_sampled_kl_plus_exact_fullvocab_calibration",
            "behavioral_signature_sha256": sig_hashes,
            "teacher_oracles": [
                "HuggingFaceTB/SmolLM2-360M",
                "HuggingFaceTB/SmolLM2-360M-Instruct",
                "HuggingFaceTB/SmolLM-360M-Instruct",
            ],
            "teacher_audit": teacher_audit,
            "disjoint_corpus_audit": {
                **pool.audit,
                "tomography_probe_tokens_excluded_from_x_fresh": 65536,
            },
        }

        specialist_specs = [
            ("specialist_z1_prose", z1, "z1_prose_base"),
            ("specialist_z2_math_reasoning", z2, "z2_math_instruct"),
            ("specialist_z3_python_code", z3, "z3_code_v1_instruct"),
        ]
        specialist_entries: list[dict[str, Any]] = []
        for slug, z_vec, coord_name in specialist_specs:
            rec_path = TRACK_DIR / "receipts" / f"round_004_{slug}.json"
            if rec_path.is_file():
                rec = json.loads(rec_path.read_text())
            else:
                rec = export_hypernet_emission_and_verify(
                    hypernet=hyper4,
                    z=z_vec,
                    tokenizer=tok,
                    eval_slot_dir=EVAL_SLOT_DIR,
                    verifier_script=VERIFIER_SCRIPT,
                    round_num=4,
                    run_id=slug,
                    provenance_extra={
                        **base_prov,
                        "behavioral_coordinate_id": coord_name,
                    },
                    force_rung2=True,
                )
            r2 = rec.get("rung2", {})
            specialist_entries.append(
                {
                    "specialist_id": slug,
                    "coordinate": coord_name,
                    "hypernet_phi_sha256": rec["provenance"]["hypernet_phi_sha256"],
                    "wikitext2_token_ppl": rec["rung1"]["wikitext2"]["token_ppl"],
                    "c4_token_ppl": rec["rung1"]["c4"]["token_ppl"],
                    "gsm8k_25_acc": r2.get("gsm8k_25_acc", 0.0),
                    "math_dev_20_acc": r2.get("math_dev_20_acc", 0.0),
                    "code_exec_20_pass_at_1": r2.get("code_exec_20_pass_at_1", 0.0),
                    "combined_math_plus_code": r2.get("combined_math_plus_code", 0.0),
                }
            )

        pareto_json = WORK_DIR / "pareto_specialists.json"
        pareto_json.write_text(json.dumps({"specialists": specialist_entries}, indent=2) + "\n")

        pareto_rec = TRACK_DIR / "receipts" / "round_004_pareto_extrapolated_z_star.json"
        if not pareto_rec.is_file():
            export_hypernet_emission_and_verify(
                hypernet=hyper4,
                z=z_star,
                tokenizer=tok,
                eval_slot_dir=EVAL_SLOT_DIR,
                verifier_script=VERIFIER_SCRIPT,
                round_num=4,
                run_id="pareto_extrapolated_z_star",
                provenance_extra={
                    **base_prov,
                    "behavioral_coordinate_id": "z_star_pareto_extrapolated",
                    "pareto_barycentric_weights": {
                        "z1_prose_base": -0.20,
                        "z2_math_instruct": 0.65,
                        "z3_code_v1_instruct": 0.65,
                    },
                },
                pareto_specialists_json=pareto_json,
                force_rung2=True,
            )

    pool.prose_blocks = orig_prose
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
