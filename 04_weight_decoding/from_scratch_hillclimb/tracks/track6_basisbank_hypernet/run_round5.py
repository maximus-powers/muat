"""Round 5: Zero-DC-Wire Tomographic BasisBank (r_v=512, B=16, seq_len=512) + Top-64 Exact tau=1.0 KL."""

from __future__ import annotations

import gc
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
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
    build_p_cond_panel,
    extract_8grams,
    is_clean_and_disjoint,
)
from basisbank.export_and_verify import export_hypernet_emission_and_verify
from basisbank.model import BasisBankConfig, BasisBankHypernetwork
from basisbank.optim import HybridMuonAdamW, set_cosine_lr_multiplier
from basisbank.teacher_zoo import (
    BlackBoxTeacherZoo,
    partitioned_topk_functional_kl_and_ce_loss,
)
from run_hillclimb import fast_hard_ce_loss_fp16


def stream_extra_fresh_prose(tokenizer, p_cond_prompts: list[str], target_tokens: int = 2_200_000) -> torch.Tensor:
    """Stream an additional 2.2M non-overlapping post-2023 FineWeb-Edu + Cosmopedia tokens."""
    cache_p = WORK_DIR / "extra_fresh_prose_2p2m.pt"
    if cache_p.is_file():
        return torch.load(str(cache_p), map_location="cpu", weights_only=True)

    import hashlib

    p_hashes = {hashlib.sha256(p.strip().encode("utf-8")).hexdigest() for p in p_cond_prompts}
    p_8g = set()
    for p in p_cond_prompts:
        p_8g.update(extract_8grams(tokenizer.encode(p, add_special_tokens=False)))

    toks: list[int] = []
    eos_id = int(tokenizer.eos_token_id or 0)
    ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
    for idx, row in enumerate(ds):
        # Skip first 30,000 rows so this stream is 100% disjoint from both pool.prose_blocks and dev offset 25,000!
        if idx < 30000:
            continue
        url = str(row.get("url", "")).lower()
        if "wikipedia" in url or "wikimedia" in url:
            continue
        dump = str(row.get("dump", ""))
        if dump and ("2023" not in dump and "2024" not in dump and "2025" not in dump):
            continue
        txt = str(row.get("text", "")).strip()
        if len(txt) < 150:
            continue
        if len(txt) > 3000:
            txt = txt[:3000]
        ok, ids = is_clean_and_disjoint(txt, tokenizer, p_8g, p_hashes)
        if not ok:
            continue
        toks.extend(ids)
        toks.append(eos_id)
        if len(toks) >= target_tokens:
            break

    out = torch.tensor(toks, dtype=torch.long)
    torch.save(out, str(cache_p))
    print(f"[round5] Streamed {out.numel():,} extra fresh FineWeb-Edu tokens.", flush=True)
    return out


@torch.no_grad()
def build_top64_multi_teacher_cache(device: torch.device, pool: DisjointCorpusPool):
    cache_p = WORK_DIR / "round5_top64_len512.pt"
    if cache_p.is_file():
        return torch.load(str(cache_p), map_location="cpu", weights_only=False)

    t0 = time.monotonic()
    zoo = BlackBoxTeacherZoo(device=device)
    try:
        orig_prose = pool.prose_blocks
        pool.prose_blocks = orig_prose[65536 : 2_400_000]
        try:
            rng = random.Random(505512)
            seq_len = 512
            k_top = 64
            plan = [
                ("prose_z1", "prose", 2304, "z1_prose_base"),
                ("math_z2", "math", 512, "z2_math_instruct"),
                ("code_z3", "code", 512, "z3_code_v1_instruct"),
                (
                    "pareto_ens",
                    "prose",
                    768,
                    {
                        "z1_prose_base": 0.45,
                        "z2_math_instruct": 0.30,
                        "z3_code_v1_instruct": 0.25,
                    },
                ),
            ]
            splits = {}
            q_bsz = 16
            for sp_name, dom, n_seqs, spec in plan:
                ts = time.monotonic()
                ids_out = torch.empty((n_seqs, seq_len), dtype=torch.int32)
                lp_out = torch.empty((n_seqs, seq_len - 1, k_top), dtype=torch.float16)
                ix_out = torch.empty((n_seqs, seq_len - 1, k_top), dtype=torch.int16)
                for st in range(0, n_seqs, q_bsz):
                    cb = min(q_bsz, n_seqs - st)
                    b_ids = pool.sample_batch(dom, cb, seq_len, rng, device)
                    lg = (
                        zoo.query(spec, b_ids)
                        if isinstance(spec, str)
                        else zoo.query_ensemble(spec, b_ids)
                    )[:, :-1, :]
                    for r0 in range(0, cb, 4):
                        r1 = min(cb, r0 + 4)
                        lp = F.log_softmax(lg[r0:r1].to(torch.float32), dim=-1)
                        vl, ix = torch.topk(lp, k=k_top, dim=-1)
                        lp_out[st + r0 : st + r1] = vl.to(torch.float16).cpu()
                        ix_out[st + r0 : st + r1] = (ix - 32768).to(torch.int16).cpu()
                    ids_out[st : st + cb] = b_ids.to(torch.int32).cpu()
                splits[sp_name] = {"ids": ids_out, "top_lp": lp_out, "top_ix": ix_out}
                print(
                    f"  [round5] queried {sp_name}: {n_seqs}x{seq_len} in {time.monotonic() - ts:.1f}s",
                    flush=True,
                )
            audit = zoo.audit_summary()
        finally:
            pool.prose_blocks = orig_prose
        bundle = {"splits": splits, "teacher_audit": audit}
        torch.save(bundle, str(cache_p))
        print(f"[round5] Saved top-64 cache in {time.monotonic() - t0:.1f}s.", flush=True)
        return bundle
    finally:
        zoo.release_all()
        torch.cuda.empty_cache()
        gc.collect()


def main() -> int:
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M", trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id or 0

    pool_b = torch.load(
        str(WORK_DIR / "disjoint_pool_and_coords.pt"), map_location="cpu", weights_only=False
    )
    pool = DisjointCorpusPool(
        prose_blocks=pool_b["prose_blocks"],
        math_blocks=pool_b["math_blocks"],
        code_blocks=pool_b["code_blocks"],
        audit=pool_b["audit"],
    )
    coords = pool_b["coords"]
    sig_hashes = pool_b["sig_hashes"]

    tomo = torch.load(
        str(WORK_DIR / "tomo_r512_int8_len512.pt"), map_location="cpu", weights_only=False
    )
    w_lex_511 = tomo["w_lex_511"].to(dev)
    mean_prior = tomo["mean_prior"].to(dev)
    # Free the 1.3 GB int8 file on disk now that we only needed w_lex_511 and mean_prior!
    del tomo
    (WORK_DIR / "tomo_r512_int8_len512.pt").unlink(missing_ok=True)
    torch.cuda.empty_cache()

    extra_prose = stream_extra_fresh_prose(tok, build_p_cond_panel(), target_tokens=2_200_000)
    top64_bundle = build_top64_multi_teacher_cache(dev, pool)
    splits = top64_bundle["splits"]
    teacher_audit = top64_bundle["teacher_audit"]

    fw_dev_slice = pool.prose_blocks[2_400_000 : 2_416_384].clone()

    cfg5 = BasisBankConfig(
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
        init_seed=20261205,
    )
    hyper5 = BasisBankHypernetwork(cfg5).to(dev)
    with torch.no_grad():
        w_normed = w_lex_511 / (w_lex_511.std() * math.sqrt(512.0))
        mp_normed = (mean_prior / (mean_prior.std() * math.sqrt(512.0))).unsqueeze(1)
        hyper5.lexical_bank.u_vocab.copy_(torch.cat([w_normed, mp_normed], dim=1))
        hyper5.lexical_bank.v_in[511, :].zero_()
        hyper5.lexical_bank.vocab_freq_scale.zero_()
        hyper5.lexical_bank.freq_dir.zero_()
    hyper5.lexical_bank.vocab_freq_scale.requires_grad_(False)
    hyper5.lexical_bank.freq_dir.requires_grad_(False)

    muon_p, lex_p, ctrl_p = [], [], []
    for n, p in hyper5.named_parameters():
        if not p.requires_grad:
            continue
        if "u_vocab" in n:
            lex_p.append(p)
        elif p.ndim == 2 and any(k in n for k in ("u_bank", "v_bank", "v_in", "v_out")):
            muon_p.append(p)
        else:
            ctrl_p.append(p)

    opt5 = HybridMuonAdamW(
        muon_params=muon_p,
        lexical_params=lex_p,
        ctrl_params=ctrl_p,
        muon_lr=0.068,
        lexical_lr=3.2e-4,
        ctrl_lr=3.0e-3,
        weight_decay=0.003,
    )
    scaler5 = torch.amp.GradScaler("cuda")

    z1 = coords["z1_prose_base"].to(dev)
    z2 = coords["z2_math_instruct"].to(dev)
    z3 = coords["z3_code_v1_instruct"].to(dev)
    z_star = -0.15 * z1 + 0.58 * z2 + 0.57 * z3

    wall_sec = 900.0
    print(
        f"\n=== ROUND 5: Zero-Wire Tomographic BasisBank r_v=512, B=16 + Top-64 Exact tau=1.0 KL "
        f"(budget={wall_sec:.0f}s) ===",
        flush=True,
    )
    rng5 = random.Random(50505)
    t_start = time.monotonic()
    step5 = 0
    tok5 = 0
    est_steps = 2600
    hyper5.train()

    while (time.monotonic() - t_start) < wall_sec:
        el = time.monotonic() - t_start
        prog = el / wall_sec
        set_cosine_lr_multiplier(opt5, step5, est_steps, warmup_steps=50, min_lr_ratio=0.14)
        # Curriculum seq_len: 320 for first 60% (fast circuit formation), full 512 for final 40%!
        slen = 320 if prog < 0.60 else 512
        bsz = 14 if slen == 320 else 9

        opt5.zero_grad(set_to_none=True)
        mode = step5 % 6
        if mode == 5:
            # Fresh non-repeating extra FineWeb-Edu stream
            max_s = int(extra_prose.numel()) - slen - 1
            starts = [rng5.randint(0, max_s) for _ in range(bsz)]
            b_ids = torch.stack([extra_prose[s : s + slen] for s in starts], dim=0).to(dev)
            z_cur = z_star if (step5 % 2 == 0) else z1
            with torch.amp.autocast("cuda", dtype=torch.float16):
                sh = hyper5.forward_hidden(b_ids, z_cur, use_checkpoint=False)
            loss, ce_v = fast_hard_ce_loss_fp16(
                sh, lambda hs, zc=z_cur: hyper5.lexical_bank.lm_head_fast(hs, zc), b_ids
            )
            kl_v = 0.0
        else:
            if mode == 0:
                z_cur, sp_k = z1, "prose_z1"
            elif mode == 1:
                z_cur, sp_k = z_star, "prose_z1"
            elif mode == 2:
                z_cur, sp_k = z_star, "pareto_ens"
            elif mode == 3:
                z_cur, sp_k = z2, "math_z2"
            else:
                z_cur, sp_k = z3, "code_z3"

            sp = splits[sp_k]
            n_sp = int(sp["ids"].shape[0])
            off = rng5.randint(0, 512 - slen) if slen < 512 else 0
            ix = torch.tensor([rng5.randrange(n_sp) for _ in range(bsz)], dtype=torch.long)
            b_ids = sp["ids"][ix, off : off + slen].to(dev, dtype=torch.long, non_blocking=True)
            tlp = sp["top_lp"][ix, off : off + slen - 1, :].to(dev, non_blocking=True)
            tix = sp["top_ix"][ix, off : off + slen - 1, :].to(dev, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.float16):
                sh = hyper5.forward_hidden(b_ids, z_cur, use_checkpoint=False)
            loss, kl_v, ce_v = partitioned_topk_functional_kl_and_ce_loss(
                sh,
                lambda hs, zc=z_cur: hyper5.lexical_bank.lm_head_fast(hs, zc),
                tlp,
                tix,
                b_ids,
                kl_weight=0.82,
            )

        scaler5.scale(loss).backward()
        scaler5.unscale_(opt5)
        torch.nn.utils.clip_grad_norm_(hyper5.parameters(), 1.0)
        scaler5.step(opt5)
        scaler5.update()

        step5 += 1
        tok5 += int(b_ids.numel())
        if step5 % 250 == 0:
            hyper5.eval()
            nll_d, cnt_d = 0.0, 0
            with torch.no_grad():
                for s in range(0, int(fw_dev_slice.numel()) - 1, 512):
                    ch = fw_dev_slice[s : s + 513].to(dev)
                    if ch.numel() < 2:
                        continue
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        hd = hyper5.forward_hidden(ch[:-1].unsqueeze(0), z_star, use_checkpoint=False)
                        lgd = hyper5.lexical_bank.lm_head_fast(hd[0], z_star).to(torch.float32)
                    nll_d += float(F.cross_entropy(lgd, ch[1:], reduction="sum").item())
                    cnt_d += int(ch[1:].numel())
            hyper5.train()
            print(
                f"  [R5] step={step5} el={el:.1f}s/{wall_sec:.0f}s (slen={slen}, {tok5/el:.0f} tok/s) "
                f"kl={kl_v:.3f} ce={ce_v:.3f} | UNSEEN_FW(z*)={math.exp(nll_d/cnt_d):.2f}",
                flush=True,
            )

    actual_sec = round(time.monotonic() - t_start, 3)
    export_hypernet_emission_and_verify(
        hypernet=hyper5,
        z=z_star,
        tokenizer=tok,
        eval_slot_dir=EVAL_SLOT_DIR,
        verifier_script=VERIFIER_SCRIPT,
        round_num=5,
        run_id="zero_wire_tomographic_basisbank_r512_seq512",
        provenance_extra={
            "wall_clock_train_sec": actual_sec,
            "matched_wall_clock_random_init_receipt": (
                "04_weight_decoding/from_scratch_hillclimb/tracks/"
                "track6_basisbank_hypernet/receipts/round_001_matched_wallclock_random_init_control.json"
            ),
            "gradient_steps": step5,
            "trained_tokens": tok5,
            "seq_len": 512,
            "lexical_synthesis": "65536_pos_blackbox_logit_pca_zero_dc_wire_r512",
            "kl_formulation": "tau1p0_exact_65bucket_partitioned_kl_plus_streaming_ce",
            "behavioral_coordinate_id": "z_star_pareto_extrapolated",
            "pareto_barycentric_weights": {
                "z1_prose_base": -0.15,
                "z2_math_instruct": 0.58,
                "z3_code_v1_instruct": 0.57,
            },
            "behavioral_signature_sha256": sig_hashes,
            "teacher_oracles": [
                "HuggingFaceTB/SmolLM2-360M",
                "HuggingFaceTB/SmolLM2-360M-Instruct",
                "HuggingFaceTB/SmolLM-360M-Instruct",
            ],
            "teacher_audit": teacher_audit,
            "disjoint_corpus_audit": {
                **pool.audit,
                "extra_streamed_fineweb_tokens": int(extra_prose.numel()),
                "tomography_probe_tokens_excluded_from_x_fresh": 65536,
            },
        },
        force_rung2=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
