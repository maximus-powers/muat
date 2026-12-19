"""Multi-round hillclimb runner for Track 6: Factorized BasisBank Autoregressive Hypernetwork.

Strictly enforces Tesla T4 (SM75) dtype discipline:
- Master parameters phi in torch.float32
- Forward/backward compute under torch.amp.autocast('cuda', dtype=torch.float16) + GradScaler
- Zero bfloat16 usage anywhere
- Zero pretrained Transformer weight tensors read; pure black-box teacher logit KL + CE
  on strictly disjoint fresh sequences X_fresh (X_fresh cap P_cond = empty).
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
from torch.optim import AdamW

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
    build_disjoint_corpus_pool,
    build_p_cond_panel,
)
from basisbank.export_and_verify import (
    export_direct_control_and_verify,
    export_hypernet_emission_and_verify,
)
from basisbank.model import (
    BasisBankConfig,
    BasisBankHypernetwork,
    DirectRandomInitControlModel,
)
from basisbank.optim import build_basisbank_optimizer, set_cosine_lr_multiplier
from basisbank.teacher_zoo import (
    BlackBoxTeacherZoo,
    chunked_functional_kl_and_ce_loss,
    partitioned_topk_functional_kl_and_ce_loss,
)


def check_cuda_t4() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Track 6 hillclimb.")
    dev = torch.device("cuda")
    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    st = os.statvfs("/")
    free_gib = (st.f_bavail * st.f_frsize) / (1024**3)
    print(
        f"[track6] GPU={name} capability={cap} free_disk_gib={free_gib:.2f}",
        flush=True,
    )
    if free_gib < 20.0:
        raise RuntimeError(f"Free disk {free_gib:.2f} GiB too close to 15 GiB verifier floor.")
    return dev


def load_or_prepare_data_and_coords(
    device: torch.device,
    target_prose_tokens: int = 3_600_000,
) -> tuple[Any, DisjointCorpusPool, dict[str, torch.Tensor], dict[str, str], list[dict[str, object]]]:
    """Load cached disjoint X_fresh + black-box coordinates, or build via BlackBoxTeacherZoo."""
    from transformers import AutoTokenizer

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = WORK_DIR / "disjoint_pool_and_coords.pt"

    if cache_path.is_file():
        print(f"[track6] Loading cached disjoint corpus & behavioral coordinates from {cache_path}", flush=True)
        bundle = torch.load(str(cache_path), map_location="cpu", weights_only=False)
        tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M", trust_remote_code=False)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id or 0
        pool = DisjointCorpusPool(
            prose_blocks=bundle["prose_blocks"],
            math_blocks=bundle["math_blocks"],
            code_blocks=bundle["code_blocks"],
            audit=bundle["audit"],
        )
        return (
            tok,
            pool,
            bundle["coords"],
            bundle["sig_hashes"],
            bundle.get("teacher_audit", []),
        )

    zoo = BlackBoxTeacherZoo(device=device)
    try:
        t0 = time.monotonic()
        p_cond = build_p_cond_panel()
        print("[track6] Extracting black-box behavioral coordinates z_1, z_2, z_3 on P_cond...", flush=True)
        coords, sig_hashes = zoo.extract_behavioral_coordinates(p_cond, coord_dim=32)
        for k, z_vec in coords.items():
            print(
                f"  coord {k}: norm={torch.linalg.norm(z_vec).item():.4f} sig={sig_hashes[k][:16]}...",
                flush=True,
            )

        print(
            f"[track6] Streaming strictly disjoint X_fresh corpus (target={target_prose_tokens} prose tokens)...",
            flush=True,
        )
        pool = build_disjoint_corpus_pool(
            tokenizer=zoo.tokenizer,
            p_cond_prompts=p_cond,
            target_prose_tokens=target_prose_tokens,
            synthetic_math_count=2600,
            synthetic_code_count=2600,
            seed=910421,
        )
        print(
            f"[track6] Prepared X_fresh in {time.monotonic() - t0:.1f}s: "
            f"prose={pool.prose_blocks.numel()} math={pool.math_blocks.numel()} code={pool.code_blocks.numel()}",
            flush=True,
        )
        t_audit = zoo.audit_summary()
        tok = zoo.tokenizer
        torch.save(
            {
                "prose_blocks": pool.prose_blocks,
                "math_blocks": pool.math_blocks,
                "code_blocks": pool.code_blocks,
                "audit": pool.audit,
                "coords": coords,
                "sig_hashes": sig_hashes,
                "teacher_audit": t_audit,
            },
            str(cache_path),
        )
        return tok, pool, coords, sig_hashes, t_audit
    finally:
        zoo.release_all()


@torch.no_grad()
def load_or_build_oracle_top32_cache(
    device: torch.device,
    pool: DisjointCorpusPool,
) -> tuple[dict[str, dict[str, torch.Tensor]], list[dict[str, object]]]:
    """Pre-query the 3 black-box teachers at tau=1.0 across 512-token disjoint sequences and free teacher VRAM."""
    cache_file = WORK_DIR / "oracle_top32_len512.pt"
    if cache_file.is_file():
        print(f"[track6] Loading pre-queried black-box top-32 logit sketches from {cache_file}", flush=True)
        b = torch.load(str(cache_file), map_location="cpu", weights_only=False)
        return b["splits"], b["teacher_audit"]

    print("[track6] Querying 3-model black-box teacher zoo for tau=1.0 top-32 probability sketches...", flush=True)
    t0 = time.monotonic()
    zoo = BlackBoxTeacherZoo(device=device)
    try:
        seq_len = 512
        k_top = 32
        rng = random.Random(512512)

        # Hold out the tail 32,768 tokens of prose_blocks strictly for local disjoint dev diagnosis
        orig_prose = pool.prose_blocks
        pool.prose_blocks = orig_prose[: int(orig_prose.numel()) - 32768]
        try:
            plan: list[tuple[str, str, int, dict[str, float] | str]] = [
                ("prose_z1", "prose", 3200, "z1_prose_base"),
                ("math_z2", "math", 960, "z2_math_instruct"),
                ("code_z3", "code", 960, "z3_code_v1_instruct"),
                (
                    "pareto_ens",
                    "mixed",
                    1280,
                    {
                        "z1_prose_base": 0.34,
                        "z2_math_instruct": 0.36,
                        "z3_code_v1_instruct": 0.30,
                    },
                ),
            ]
            splits: dict[str, dict[str, torch.Tensor]] = {}
            q_batch = 16  # [16, 512, 49152] = 0.8 GB in FP16
            for split_name, dom, n_seqs, target_spec in plan:
                ts = time.monotonic()
                all_ids: list[torch.Tensor] = []
                all_lp: list[torch.Tensor] = []
                all_ix: list[torch.Tensor] = []
                for st in range(0, n_seqs, q_batch):
                    cur_b = min(q_batch, n_seqs - st)
                    b_ids = pool.sample_batch(dom, cur_b, seq_len, rng, device)
                    if isinstance(target_spec, str):
                        lg = zoo.query(target_spec, b_ids)
                    else:
                        lg = zoo.query_ensemble(target_spec, b_ids)
                    # Compute exact tau=1.0 log_softmax in chunks of 4 rows to stay ultra-light on VRAM
                    lp_rows: list[torch.Tensor] = []
                    ix_rows: list[torch.Tensor] = []
                    for r0 in range(0, cur_b, 4):
                        r1 = min(cur_b, r0 + 4)
                        logp = F.log_softmax(lg[r0:r1, :-1, :].to(torch.float32), dim=-1)
                        top_lp, top_ix = torch.topk(logp, k=k_top, dim=-1)
                        lp_rows.append(top_lp.to(torch.float16).cpu())
                        ix_rows.append((top_ix - 32768).to(torch.int16).cpu())
                    all_ids.append(b_ids.to(torch.int32).cpu())
                    all_lp.append(torch.cat(lp_rows, dim=0))
                    all_ix.append(torch.cat(ix_rows, dim=0))
                splits[split_name] = {
                    "ids": torch.cat(all_ids, dim=0).contiguous(),
                    "top_logp_f16": torch.cat(all_lp, dim=0).contiguous(),
                    "top_idx_i16": torch.cat(all_ix, dim=0).contiguous(),
                }
                print(
                    f"  queried {split_name}: {n_seqs}x{seq_len} ({n_seqs * seq_len / 1e6:.2f}M tok) "
                    f"in {time.monotonic() - ts:.1f}s",
                    flush=True,
                )
            audit = zoo.audit_summary()
        finally:
            pool.prose_blocks = orig_prose

        torch.save({"splits": splits, "teacher_audit": audit}, str(cache_file))
        print(
            f"[track6] Cached 3-teacher top-32 sketches ({cache_file.stat().st_size / 1e6:.1f} MB) "
            f"in {time.monotonic() - t0:.1f}s total.",
            flush=True,
        )
        return splits, audit
    finally:
        zoo.release_all()
        torch.cuda.empty_cache()
        gc.collect()


def sample_cached_oracle_batch(
    split_dict: dict[str, torch.Tensor],
    batch_size: int,
    seq_len: int,
    rng: random.Random,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_total = int(split_dict["ids"].shape[0])
    max_len = int(split_dict["ids"].shape[1])
    # Also jitter start offset by random offset when seq_len < max_len for extra context diversity!
    max_offset = max(0, max_len - seq_len)
    offset = rng.randint(0, max_offset) if max_offset > 0 else 0
    indices = torch.tensor([rng.randrange(n_total) for _ in range(batch_size)], dtype=torch.long)
    ids = split_dict["ids"][indices, offset : offset + seq_len].to(device, dtype=torch.long, non_blocking=True)
    lp = split_dict["top_logp_f16"][indices, offset : offset + seq_len - 1, :].to(
        device, non_blocking=True
    )
    ix = split_dict["top_idx_i16"][indices, offset : offset + seq_len - 1, :].to(
        device, non_blocking=True
    )
    return ids, lp, ix


def fast_hard_ce_loss_fp16(
    student_hidden: torch.Tensor,
    lm_head_fn: Any,
    input_ids: torch.Tensor,
    chunk_tokens: int = 2048,
) -> tuple[torch.Tensor, float]:
    s_hid = student_hidden[:, :-1, :].reshape(-1, student_hidden.shape[-1])
    targets = input_ids[:, 1:].reshape(-1)
    n_tok = int(targets.numel())
    total_loss = torch.zeros((), device=student_hidden.device, dtype=torch.float32)
    ce_acc = 0.0
    for start in range(0, n_tok, chunk_tokens):
        end = min(start + chunk_tokens, n_tok)
        frac = float(end - start) / float(n_tok)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            s_logits_fp16 = lm_head_fn(s_hid[start:end])
        ce = F.cross_entropy(s_logits_fp16.to(torch.float32), targets[start:end], reduction="mean")
        total_loss = total_loss + frac * ce
        ce_acc += frac * float(ce.detach().item())
    return total_loss, ce_acc


@torch.no_grad()
def eval_disjoint_dev_ppl(
    hypernet: BasisBankHypernetwork,
    z: torch.Tensor,
    dev_tokens: torch.Tensor,
    device: torch.device,
    seq_len: int = 256,
) -> float:
    """Evaluate perplexity strictly on a disjoint slice of post-2023 FineWeb-Edu (never WikiText-2/C4)."""
    hypernet.eval()
    nll_sum = 0.0
    tok_count = 0
    limit = min(int(dev_tokens.numel()) - 1, 16384)
    for s in range(0, limit - seq_len, seq_len):
        chunk = dev_tokens[s : s + seq_len + 1].to(device)
        inp = chunk[:-1].unsqueeze(0)
        tgt = chunk[1:]
        with torch.amp.autocast("cuda", dtype=torch.float16):
            h = hypernet.forward_hidden(inp, z, use_checkpoint=False)
            logits_fp16 = hypernet.lexical_bank.lm_head_fast(h[0], z)
        loss = F.cross_entropy(logits_fp16.to(torch.float32), tgt, reduction="sum")
        nll_sum += float(loss.item())
        tok_count += int(tgt.numel())
    hypernet.train()
    return math.exp(min(20.0, nll_sum / max(1, tok_count)))


def run_round1(
    device: torch.device,
    tokenizer: Any,
    pool: DisjointCorpusPool,
    coords: dict[str, torch.Tensor],
    sig_hashes: dict[str, str],
    wall_sec: float = 180.0,
) -> None:
    """Round 1: Matched-Wall-Clock Direct Random-Init Control vs Small BasisBank (r_v=64, B=8)."""
    ctrl_receipt_abs = (
        TRACK_DIR / "receipts" / "round_001_matched_wallclock_random_init_control.json"
    )
    r1_bb_receipt = TRACK_DIR / "receipts" / "round_001_small_basisbank_r64.json"
    if ctrl_receipt_abs.is_file() and r1_bb_receipt.is_file():
        print("[track6] Both Round 1 receipts already verified; skipping Round 1.", flush=True)
        return

    zoo = BlackBoxTeacherZoo(device=device)
    try:
        base_cfg = BasisBankConfig(
            lexical_rank=64,
            num_templates=8,
            template_subrank=16,
            coord_dim=32,
            controller_dim=192,
            checkpoint_segment_size=4,
            init_seed=20261201,
        )
        batch_size = 16
        seq_len = 192
        est_steps = max(200, int(wall_sec * 4.5))
        ctrl_receipt_rel = (
            "04_weight_decoding/from_scratch_hillclimb/tracks/"
            "track6_basisbank_hypernet/receipts/round_001_matched_wallclock_random_init_control.json"
        )

        if not ctrl_receipt_abs.is_file():
            ctrl = DirectRandomInitControlModel(base_cfg, seed=20261220).to(device)
            ctrl.train()
            opt_c = AdamW(ctrl.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=0.01)
            scaler_c = torch.amp.GradScaler("cuda")
            rng_c = random.Random(10101)
            t_start = time.monotonic()
            step_c = 0
            tokens_c = 0
            while (time.monotonic() - t_start) < wall_sec:
                set_cosine_lr_multiplier(opt_c, step_c, est_steps, warmup_steps=30)
                batch_ids = pool.sample_batch("prose", batch_size, seq_len, rng_c, device)
                t_logits = zoo.query("z1_prose_base", batch_ids)
                opt_c.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out_h = ctrl.llama.model(input_ids=batch_ids, use_cache=False).last_hidden_state
                loss, _, _ = chunked_functional_kl_and_ce_loss(
                    student_hidden=out_h.to(torch.float32),
                    lm_head_fn=lambda h_slice: F.linear(
                        h_slice, ctrl.llama.lm_head.weight.to(torch.float32)
                    ),
                    teacher_logits=t_logits,
                    input_ids=batch_ids,
                    temperature=1.5,
                    kl_weight=0.80,
                    chunk_tokens=1024,
                )
                scaler_c.scale(loss).backward()
                scaler_c.unscale_(opt_c)
                torch.nn.utils.clip_grad_norm_(ctrl.parameters(), 1.0)
                scaler_c.step(opt_c)
                scaler_c.update()
                step_c += 1
                tokens_c += int(batch_ids.numel())

            export_direct_control_and_verify(
                control_model=ctrl,
                tokenizer=tokenizer,
                eval_slot_dir=EVAL_SLOT_DIR,
                verifier_script=VERIFIER_SCRIPT,
                round_num=1,
                run_id="matched_wallclock_random_init_control",
                provenance_extra={
                    "wall_clock_train_sec": round(time.monotonic() - t_start, 3),
                    "gradient_steps": step_c,
                    "trained_tokens": tokens_c,
                    "seq_len": seq_len,
                    "teacher_oracles": ["HuggingFaceTB/SmolLM2-360M"],
                    "teacher_audit": zoo.audit_summary(),
                    "disjoint_corpus_audit": pool.audit,
                },
            )
            del ctrl, opt_c, scaler_c
            torch.cuda.empty_cache()

        if not r1_bb_receipt.is_file():
            hyper1 = BasisBankHypernetwork(base_cfg).to(device)
            hyper1.train()
            opt1 = build_basisbank_optimizer(
                hyper1, use_muon=True, muon_lr=0.022, lexical_lr=5.0e-3, ctrl_lr=2.0e-3
            )
            scaler1 = torch.amp.GradScaler("cuda")
            rng1 = random.Random(10101)
            z1 = coords["z1_prose_base"].to(device)
            t_start = time.monotonic()
            step1 = 0
            tokens1 = 0
            while (time.monotonic() - t_start) < wall_sec:
                set_cosine_lr_multiplier(opt1, step1, est_steps, warmup_steps=30)
                batch_ids = pool.sample_batch("prose", batch_size, seq_len, rng1, device)
                t_logits = zoo.query("z1_prose_base", batch_ids)
                opt1.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    s_hid = hyper1.forward_hidden(batch_ids, z1, use_checkpoint=True)
                loss, _, _ = chunked_functional_kl_and_ce_loss(
                    student_hidden=s_hid.to(torch.float32),
                    lm_head_fn=lambda h_slice: hyper1.lexical_bank.lm_head_fast(h_slice, z1),
                    teacher_logits=t_logits,
                    input_ids=batch_ids,
                    temperature=1.5,
                    kl_weight=0.80,
                    chunk_tokens=1024,
                )
                scaler1.scale(loss).backward()
                scaler1.unscale_(opt1)
                torch.nn.utils.clip_grad_norm_(hyper1.parameters(), 1.0)
                scaler1.step(opt1)
                scaler1.update()
                step1 += 1
                tokens1 += int(batch_ids.numel())

            export_hypernet_emission_and_verify(
                hypernet=hyper1,
                z=z1,
                tokenizer=tokenizer,
                eval_slot_dir=EVAL_SLOT_DIR,
                verifier_script=VERIFIER_SCRIPT,
                round_num=1,
                run_id="small_basisbank_r64",
                provenance_extra={
                    "wall_clock_train_sec": round(time.monotonic() - t_start, 3),
                    "matched_wall_clock_random_init_receipt": ctrl_receipt_rel,
                    "gradient_steps": step1,
                    "trained_tokens": tokens1,
                    "seq_len": seq_len,
                    "behavioral_coordinate_id": "z1_prose_base",
                    "behavioral_signature_sha256": sig_hashes["z1_prose_base"],
                    "teacher_oracles": ["HuggingFaceTB/SmolLM2-360M"],
                    "teacher_audit": zoo.audit_summary(),
                    "disjoint_corpus_audit": pool.audit,
                },
            )
            del hyper1, opt1, scaler1
    finally:
        zoo.release_all()
        torch.cuda.empty_cache()
        gc.collect()


def run_round2(
    device: torch.device,
    tokenizer: Any,
    pool: DisjointCorpusPool,
    splits: dict[str, dict[str, torch.Tensor]],
    teacher_audit: list[dict[str, object]],
    coords: dict[str, torch.Tensor],
    sig_hashes: dict[str, str],
    wall_sec: float = 540.0,
) -> Path:
    """Round 2: High-Rank Lexical + Spectral BasisBank (r_v=256, B=16, r_b=32) + tau=1.0 Multi-Teacher KL."""
    ckpt_out = WORK_DIR / "round2_highrank_phi.pt"
    r2_receipt = TRACK_DIR / "receipts" / "round_002_highrank_spectral_basisbank_r256_b16.json"
    if ckpt_out.is_file() and r2_receipt.is_file():
        print("[track6] Round 2 checkpoint and receipt already exist; skipping.", flush=True)
        return ckpt_out

    cfg2 = BasisBankConfig(
        lexical_rank=256,
        num_templates=16,
        template_subrank=32,
        coord_dim=32,
        controller_dim=256,
        checkpoint_segment_size=4,
        init_seed=20261202,
    )
    hyper2 = BasisBankHypernetwork(cfg2).to(device)
    print(
        f"\n=== ROUND 2: High-Rank BasisBank r_v=256, B=16, r_b=32 "
        f"(|phi|={hyper2.num_hypernet_parameters():,} params, budget={wall_sec:.0f}s) ===",
        flush=True,
    )
    opt2 = build_basisbank_optimizer(
        hyper2, use_muon=True, muon_lr=0.030, lexical_lr=7.0e-3, ctrl_lr=2.5e-3
    )
    scaler2 = torch.amp.GradScaler("cuda")
    rng2 = random.Random(20202)

    z_mean = (
        coords["z1_prose_base"] + coords["z2_math_instruct"] + coords["z3_code_v1_instruct"]
    ) / math.sqrt(3.0)
    z_mean = z_mean.to(device)

    batch_size = 16
    seq_len = 256
    est_steps = max(1200, int(wall_sec * 8.5))
    dev_slice = pool.prose_blocks[-32768:].clone()
    orig_prose = pool.prose_blocks
    pool.prose_blocks = orig_prose[: int(orig_prose.numel()) - 32768]

    split_cycle = ["prose_z1", "prose_z1", "pareto_ens", "math_z2", "code_z3", "prose_z1"]
    t_start = time.monotonic()
    step2 = 0
    tokens2 = 0
    hyper2.train()

    try:
        while (time.monotonic() - t_start) < wall_sec:
            elapsed = time.monotonic() - t_start
            set_cosine_lr_multiplier(opt2, step2, est_steps, warmup_steps=80, min_lr_ratio=0.18)

            opt2.zero_grad(set_to_none=True)
            if step2 % 5 == 4:
                # 20% arbitrary sliding-window fresh stream step
                b_ids = pool.sample_batch("prose", batch_size, seq_len, rng2, device)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    s_hid = hyper2.forward_hidden(b_ids, z_mean, use_checkpoint=True)
                loss, ce_v = fast_hard_ce_loss_fp16(
                    s_hid,
                    lambda hs: hyper2.lexical_bank.lm_head_fast(hs, z_mean),
                    b_ids,
                )
                kl_v = 0.0
            else:
                sp_key = split_cycle[step2 % len(split_cycle)]
                b_ids, t_lp, t_ix = sample_cached_oracle_batch(
                    splits[sp_key], batch_size, seq_len, rng2, device
                )
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    s_hid = hyper2.forward_hidden(b_ids, z_mean, use_checkpoint=True)
                loss, kl_v, ce_v = partitioned_topk_functional_kl_and_ce_loss(
                    student_hidden=s_hid,
                    lm_head_fn=lambda hs: hyper2.lexical_bank.lm_head_fast(hs, z_mean),
                    teacher_top_logp_f16=t_lp,
                    teacher_top_idx_i16=t_ix,
                    input_ids=b_ids,
                    kl_weight=0.80,
                )

            scaler2.scale(loss).backward()
            scaler2.unscale_(opt2)
            torch.nn.utils.clip_grad_norm_(hyper2.parameters(), 1.0)
            scaler2.step(opt2)
            scaler2.update()

            step2 += 1
            tokens2 += int(b_ids.numel())
            if step2 % 250 == 0:
                dev_ppl = eval_disjoint_dev_ppl(hyper2, z_mean, dev_slice, device)
                gain_v = float(hyper2.lexical_bank._output_gain().item())
                print(
                    f"  [R2-HighRank] step={step2} elapsed={elapsed:.1f}s/{wall_sec:.0f}s "
                    f"kl={kl_v:.3f} ce={ce_v:.3f} gain={gain_v:.2f} disjoint_dev_ppl={dev_ppl:.2f}",
                    flush=True,
                )
    finally:
        pool.prose_blocks = orig_prose

    actual_r2_sec = round(time.monotonic() - t_start, 3)
    torch.save(
        {
            "cfg": cfg2.to_dict(),
            "state_dict": hyper2.state_dict(),
            "wall_clock_sec": actual_r2_sec,
            "steps": step2,
            "tokens": tokens2,
        },
        str(ckpt_out),
    )

    if not r2_receipt.is_file():
        export_hypernet_emission_and_verify(
            hypernet=hyper2,
            z=z_mean,
            tokenizer=tokenizer,
            eval_slot_dir=EVAL_SLOT_DIR,
            verifier_script=VERIFIER_SCRIPT,
            round_num=2,
            run_id="highrank_spectral_basisbank_r256_b16",
            provenance_extra={
                "wall_clock_train_sec": actual_r2_sec,
                "matched_wall_clock_random_init_receipt": (
                    "04_weight_decoding/from_scratch_hillclimb/tracks/"
                    "track6_basisbank_hypernet/receipts/round_001_matched_wallclock_random_init_control.json"
                ),
                "gradient_steps": step2,
                "trained_tokens": tokens2,
                "seq_len": seq_len,
                "optimizer": "HybridMuonAdamW_fp16_newton_schulz",
                "kl_formulation": "tau1p0_exact_33bucket_partitioned_kl_plus_ce",
                "behavioral_coordinate_id": "z_centroid_3teacher",
                "behavioral_signature_sha256": sig_hashes,
                "teacher_oracles": [
                    "HuggingFaceTB/SmolLM2-360M",
                    "HuggingFaceTB/SmolLM2-360M-Instruct",
                    "HuggingFaceTB/SmolLM-360M-Instruct",
                ],
                "teacher_audit": teacher_audit,
                "disjoint_corpus_audit": pool.audit,
            },
        )
    torch.cuda.empty_cache()
    gc.collect()
    return ckpt_out


def run_round3(
    device: torch.device,
    tokenizer: Any,
    pool: DisjointCorpusPool,
    splits: dict[str, dict[str, torch.Tensor]],
    teacher_audit: list[dict[str, object]],
    coords: dict[str, torch.Tensor],
    sig_hashes: dict[str, str],
    r2_ckpt_path: Path,
    wall_sec: float = 660.0,
) -> Path:
    """Round 3: Multi-Coordinate Behavioral Conditioning z in R^32 + Longer Context seq_len=384."""
    ckpt_out = WORK_DIR / "round3_multicoord_phi.pt"
    r3_receipt = TRACK_DIR / "receipts" / "round_003_multicoord_longctx_basisbank_seq384.json"
    if ckpt_out.is_file() and r3_receipt.is_file():
        print("[track6] Round 3 checkpoint and receipt already exist; skipping.", flush=True)
        return ckpt_out

    r2_bundle = torch.load(str(r2_ckpt_path), map_location="cpu", weights_only=False)
    cfg3 = BasisBankConfig(**r2_bundle["cfg"])
    hyper3 = BasisBankHypernetwork(cfg3).to(device)
    hyper3.load_state_dict(r2_bundle["state_dict"], strict=True)

    print(
        f"\n=== ROUND 3: Multi-Coordinate Behavioral Conditioning + seq_len=384 "
        f"(budget={wall_sec:.0f}s) ===",
        flush=True,
    )
    opt3 = build_basisbank_optimizer(
        hyper3, use_muon=True, muon_lr=0.020, lexical_lr=4.5e-3, ctrl_lr=2.0e-3
    )
    scaler3 = torch.amp.GradScaler("cuda")
    rng3 = random.Random(30303)

    z1 = coords["z1_prose_base"].to(device)
    z2 = coords["z2_math_instruct"].to(device)
    z3 = coords["z3_code_v1_instruct"].to(device)
    z_bary = (z1 + z2 + z3) / math.sqrt(3.0)
    z_star = -0.20 * z1 + 0.65 * z2 + 0.65 * z3

    batch_size = 12
    seq_len = 384
    est_steps = max(1200, int(wall_sec * 7.2))

    dev_slice = pool.prose_blocks[-32768:].clone()
    orig_prose = pool.prose_blocks
    pool.prose_blocks = orig_prose[: int(orig_prose.numel()) - 32768]

    t_start = time.monotonic()
    step3 = 0
    tokens3 = 0
    hyper3.train()

    try:
        while (time.monotonic() - t_start) < wall_sec:
            elapsed = time.monotonic() - t_start
            set_cosine_lr_multiplier(opt3, step3, est_steps, warmup_steps=60, min_lr_ratio=0.15)
            mode = step3 % 7
            opt3.zero_grad(set_to_none=True)

            if mode == 6:
                z_cur = z_bary if (step3 % 2 == 0) else z_star
                b_ids = pool.sample_batch("mixed", batch_size, seq_len, rng3, device)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    s_hid = hyper3.forward_hidden(b_ids, z_cur, use_checkpoint=True)
                loss, ce_v = fast_hard_ce_loss_fp16(
                    s_hid, lambda hs, zc=z_cur: hyper3.lexical_bank.lm_head_fast(hs, zc), b_ids
                )
                kl_v = 0.0
            else:
                if mode in (0, 1):
                    z_cur, sp_key = z1, "prose_z1"
                elif mode == 2:
                    z_cur, sp_key = z2, "math_z2"
                elif mode == 3:
                    z_cur, sp_key = z3, "code_z3"
                elif mode == 4:
                    z_cur, sp_key = z_bary, "prose_z1"
                else:
                    z_cur, sp_key = z_star, "pareto_ens"

                b_ids, t_lp, t_ix = sample_cached_oracle_batch(
                    splits[sp_key], batch_size, seq_len, rng3, device
                )
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    s_hid = hyper3.forward_hidden(b_ids, z_cur, use_checkpoint=True)
                loss, kl_v, ce_v = partitioned_topk_functional_kl_and_ce_loss(
                    student_hidden=s_hid,
                    lm_head_fn=lambda hs, zc=z_cur: hyper3.lexical_bank.lm_head_fast(hs, zc),
                    teacher_top_logp_f16=t_lp,
                    teacher_top_idx_i16=t_ix,
                    input_ids=b_ids,
                    kl_weight=0.78,
                )

            scaler3.scale(loss).backward()
            scaler3.unscale_(opt3)
            torch.nn.utils.clip_grad_norm_(hyper3.parameters(), 1.0)
            scaler3.step(opt3)
            scaler3.update()

            step3 += 1
            tokens3 += int(b_ids.numel())
            if step3 % 250 == 0:
                dev_ppl = eval_disjoint_dev_ppl(hyper3, z_bary, dev_slice, device)
                print(
                    f"  [R3-MultiCoord] step={step3} elapsed={elapsed:.1f}s/{wall_sec:.0f}s "
                    f"kl={kl_v:.3f} ce={ce_v:.3f} disjoint_dev_ppl(z_bary)={dev_ppl:.2f}",
                    flush=True,
                )
    finally:
        pool.prose_blocks = orig_prose

    stage_sec = round(time.monotonic() - t_start, 3)
    cum_sec = round(float(r2_bundle["wall_clock_sec"]) + stage_sec, 3)
    cum_steps = int(r2_bundle["steps"]) + step3
    cum_tokens = int(r2_bundle["tokens"]) + tokens3

    torch.save(
        {
            "cfg": cfg3.to_dict(),
            "state_dict": hyper3.state_dict(),
            "wall_clock_sec": cum_sec,
            "steps": cum_steps,
            "tokens": cum_tokens,
        },
        str(ckpt_out),
    )

    if not r3_receipt.is_file():
        export_hypernet_emission_and_verify(
            hypernet=hyper3,
            z=z_bary,
            tokenizer=tokenizer,
            eval_slot_dir=EVAL_SLOT_DIR,
            verifier_script=VERIFIER_SCRIPT,
            round_num=3,
            run_id="multicoord_longctx_basisbank_seq384",
            provenance_extra={
                "wall_clock_train_sec": cum_sec,
                "round3_stage_wall_clock_sec": stage_sec,
                "matched_wall_clock_random_init_receipt": (
                    "04_weight_decoding/from_scratch_hillclimb/tracks/"
                    "track6_basisbank_hypernet/receipts/round_001_matched_wallclock_random_init_control.json"
                ),
                "gradient_steps": cum_steps,
                "trained_tokens": cum_tokens,
                "seq_len": seq_len,
                "behavioral_coordinate_id": "z_simplex_barycenter",
                "behavioral_coordinates_conditioned": list(coords.keys()),
                "behavioral_signature_sha256": sig_hashes,
                "teacher_oracles": [
                    "HuggingFaceTB/SmolLM2-360M",
                    "HuggingFaceTB/SmolLM2-360M-Instruct",
                    "HuggingFaceTB/SmolLM-360M-Instruct",
                ],
                "teacher_audit": teacher_audit,
                "disjoint_corpus_audit": pool.audit,
            },
        )
    torch.cuda.empty_cache()
    gc.collect()
    return ckpt_out


def run_round4(
    device: torch.device,
    tokenizer: Any,
    pool: DisjointCorpusPool,
    splits: dict[str, dict[str, torch.Tensor]],
    teacher_audit: list[dict[str, object]],
    coords: dict[str, torch.Tensor],
    sig_hashes: dict[str, str],
    r3_ckpt_path: Path,
    wall_sec: float = 420.0,
) -> None:
    """Round 4: Specialist Differentiation + Extrapolated Pareto Coordinate z* + Rung-3 Verification."""
    r3_bundle = torch.load(str(r3_ckpt_path), map_location="cpu", weights_only=False)
    cfg4 = BasisBankConfig(**r3_bundle["cfg"])
    hyper4 = BasisBankHypernetwork(cfg4).to(device)
    hyper4.load_state_dict(r3_bundle["state_dict"], strict=True)

    z1 = coords["z1_prose_base"].to(device)
    z2 = coords["z2_math_instruct"].to(device)
    z3 = coords["z3_code_v1_instruct"].to(device)
    z_star = -0.20 * z1 + 0.65 * z2 + 0.65 * z3

    ckpt_r4 = WORK_DIR / "round4_pareto_phi.pt"
    if ckpt_r4.is_file():
        b4 = torch.load(str(ckpt_r4), map_location="cpu", weights_only=False)
        hyper4.load_state_dict(b4["state_dict"], strict=True)
        cum_sec = float(b4["wall_clock_sec"])
        cum_steps = int(b4["steps"])
        cum_tokens = int(b4["tokens"])
    else:
        print(
            f"\n=== ROUND 4: Specialist Subspace & Extrapolated Pareto z* Refinement "
            f"(budget={wall_sec:.0f}s, seq_len=512) ===",
            flush=True,
        )
        opt4 = build_basisbank_optimizer(
            hyper4, use_muon=True, muon_lr=0.012, lexical_lr=2.8e-3, ctrl_lr=1.8e-3
        )
        scaler4 = torch.amp.GradScaler("cuda")
        rng4 = random.Random(40404)

        batch_size = 8
        seq_len = 512
        est_steps = max(800, int(wall_sec * 6.5))
        dev_slice = pool.prose_blocks[-32768:].clone()
        orig_prose = pool.prose_blocks
        pool.prose_blocks = orig_prose[: int(orig_prose.numel()) - 32768]
        t_start = time.monotonic()
        step4 = 0
        tokens4 = 0
        hyper4.train()

        try:
            while (time.monotonic() - t_start) < wall_sec:
                set_cosine_lr_multiplier(opt4, step4, est_steps, warmup_steps=40, min_lr_ratio=0.18)
                slot = step4 % 6
                opt4.zero_grad(set_to_none=True)

                if slot == 5:
                    z_cur = z_star
                    b_ids = pool.sample_batch("mixed", batch_size, seq_len, rng4, device)
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        s_hid = hyper4.forward_hidden(b_ids, z_cur, use_checkpoint=True)
                    loss, ce_v = fast_hard_ce_loss_fp16(
                        s_hid, lambda hs: hyper4.lexical_bank.lm_head_fast(hs, z_star), b_ids
                    )
                    kl_v = 0.0
                else:
                    if slot == 0:
                        z_cur, sp_key = z1, "prose_z1"
                    elif slot == 1:
                        z_cur, sp_key = z2, "math_z2"
                    elif slot == 2:
                        z_cur, sp_key = z3, "code_z3"
                    elif slot == 3:
                        z_cur, sp_key = z_star, "pareto_ens"
                    else:
                        z_cur, sp_key = z_star, "prose_z1"

                    b_ids, t_lp, t_ix = sample_cached_oracle_batch(
                        splits[sp_key], batch_size, seq_len, rng4, device
                    )
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        s_hid = hyper4.forward_hidden(b_ids, z_cur, use_checkpoint=True)
                    loss, kl_v, ce_v = partitioned_topk_functional_kl_and_ce_loss(
                        student_hidden=s_hid,
                        lm_head_fn=lambda hs, zc=z_cur: hyper4.lexical_bank.lm_head_fast(hs, zc),
                        teacher_top_logp_f16=t_lp,
                        teacher_top_idx_i16=t_ix,
                        input_ids=b_ids,
                        kl_weight=0.75,
                    )

                scaler4.scale(loss).backward()
                scaler4.unscale_(opt4)
                torch.nn.utils.clip_grad_norm_(hyper4.parameters(), 1.0)
                scaler4.step(opt4)
                scaler4.update()

                step4 += 1
                tokens4 += int(b_ids.numel())
                if step4 % 200 == 0:
                    dev_ppl = eval_disjoint_dev_ppl(hyper4, z_star, dev_slice, device)
                    print(
                        f"  [R4-Pareto] step={step4} elapsed={time.monotonic() - t_start:.1f}s/{wall_sec:.0f}s "
                        f"kl={kl_v:.3f} ce={ce_v:.3f} disjoint_dev_ppl(z*)={dev_ppl:.2f}",
                        flush=True,
                    )
        finally:
            pool.prose_blocks = orig_prose

        cum_sec = round(float(r3_bundle["wall_clock_sec"]) + (time.monotonic() - t_start), 3)
        cum_steps = int(r3_bundle["steps"]) + step4
        cum_tokens = int(r3_bundle["tokens"]) + tokens4
        torch.save(
            {
                "cfg": cfg4.to_dict(),
                "state_dict": hyper4.state_dict(),
                "wall_clock_sec": cum_sec,
                "steps": cum_steps,
                "tokens": cum_tokens,
            },
            str(ckpt_r4),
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
        "trained_tokens": cum_tokens,
        "seq_len": 512,
        "behavioral_signature_sha256": sig_hashes,
        "teacher_oracles": [
            "HuggingFaceTB/SmolLM2-360M",
            "HuggingFaceTB/SmolLM2-360M-Instruct",
            "HuggingFaceTB/SmolLM-360M-Instruct",
        ],
        "teacher_audit": teacher_audit,
        "disjoint_corpus_audit": pool.audit,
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
                tokenizer=tokenizer,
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

    pareto_rec_path = TRACK_DIR / "receipts" / "round_004_pareto_extrapolated_z_star.json"
    if not pareto_rec_path.is_file():
        export_hypernet_emission_and_verify(
            hypernet=hyper4,
            z=z_star,
            tokenizer=tokenizer,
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


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--stage",
        choices=["prep", "round1", "round2", "round3", "round4", "all"],
        default="all",
    )
    p.add_argument("--prose-tokens", type=int, default=3_600_000)
    p.add_argument("--r1-sec", type=float, default=180.0)
    p.add_argument("--r2-sec", type=float, default=600.0)
    p.add_argument("--r3-sec", type=float, default=660.0)
    p.add_argument("--r4-sec", type=float, default=420.0)
    args = p.parse_args()

    device = check_cuda_t4()
    tok, pool, coords, sig_hashes, t_audit = load_or_prepare_data_and_coords(
        device, target_prose_tokens=args.prose_tokens
    )
    if args.stage == "prep":
        return 0
    if args.stage in ("round1", "all"):
        run_round1(device, tok, pool, coords, sig_hashes, wall_sec=args.r1_sec)
        if args.stage == "round1":
            return 0

    splits, oracle_audit = load_or_build_oracle_top32_cache(device, pool)
    merged_audit = oracle_audit or t_audit

    if args.stage in ("round2", "all"):
        r2_ckpt = run_round2(
            device, tok, pool, splits, merged_audit, coords, sig_hashes, wall_sec=args.r2_sec
        )
    else:
        r2_ckpt = WORK_DIR / "round2_highrank_phi.pt"

    if args.stage in ("round3", "all"):
        r3_ckpt = run_round3(
            device,
            tok,
            pool,
            splits,
            merged_audit,
            coords,
            sig_hashes,
            r2_ckpt,
            wall_sec=args.r3_sec,
        )
    else:
        r3_ckpt = WORK_DIR / "round3_multicoord_phi.pt"

    if args.stage in ("round4", "all"):
        run_round4(
            device,
            tok,
            pool,
            splits,
            merged_audit,
            coords,
            sig_hashes,
            r3_ckpt,
            wall_sec=args.r4_sec,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
