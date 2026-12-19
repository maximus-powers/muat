#!/usr/bin/env python3
"""Unified runner for Track 4: Mamba SSM to Causal Transformer Compiler (Rounds 1-4+)."""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaForCausalLM

TRACK_DIR = Path(__file__).resolve().parent
HILLCLIMB_DIR = TRACK_DIR.parent.parent
VERIFIER_SCRIPT = HILLCLIMB_DIR / "verifier" / "verify_from_scratch_external.py"
DEFAULT_EVAL_SLOT = Path("/private/tmp/muat-fs-hillclimb/eval_slot/track4")
DEFAULT_CACHE_DIR = Path("/content/workspace/track4_cache")
LOCAL_MAMBA_130M = "/private/tmp/muat-fs-hillclimb/donors_mamba/state-spaces--mamba-130m-hf"

if str(TRACK_DIR) not in sys.path:
    sys.path.insert(0, str(TRACK_DIR))

from compiler.closed_form_compile import compile_mamba_to_llama_closed_form
from compiler.corpus import prepare_or_load_disjoint_corpora, prepare_or_load_polish512_corpus
from compiler.functional_polish import (
    build_fresh_random_init_llama,
    filter_and_augment_clean_polish_ids,
    polish_functional_kl,
    prepare_or_load_multidomain_teacher_bundle,
)


def evaluate_local_disjoint_dev(
    model: Any,
    tokenizer: Any,
    dev_prose_ids: torch.Tensor,
    dev_induction_probes: list[dict[str, str]],
    device: torch.device,
) -> dict[str, float]:
    """Evaluate token PPL (at both len=192 and len=512) and synthetic copy accuracy on disjoint dev data."""
    model.to(device).eval()
    total_nll = 0.0
    total_toks = 0
    with torch.no_grad():
        for i in range(dev_prose_ids.shape[0]):
            seq = dev_prose_ids[i : i + 1].to(device)
            logits = model(input_ids=seq[:, :-1]).logits[0].to(torch.float32)
            loss = F.cross_entropy(logits, seq[0, 1:], reduction="sum")
            total_nll += float(loss.item())
            total_toks += int(seq.shape[1] - 1)
    dev_ppl_192 = math.exp(min(total_nll / max(total_toks, 1), 25.0))

    flat_dev = dev_prose_ids.reshape(-1)
    nll_512 = 0.0
    toks_512 = 0
    with torch.no_grad():
        for start in range(0, flat_dev.numel() - 1, 512):
            chunk = flat_dev[start : start + 513]
            if chunk.numel() < 16:
                continue
            inp = chunk[:-1].unsqueeze(0).to(device)
            tgt = chunk[1:].to(device)
            logits = model(input_ids=inp).logits[0].to(torch.float32)
            nll_512 += float(F.cross_entropy(logits, tgt, reduction="sum").item())
            toks_512 += int(tgt.numel())
    dev_ppl_512 = math.exp(min(nll_512 / max(toks_512, 1), 25.0))

    orig_pad_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id or 0

    hits = 0
    try:
        prompts = [p["prompt"] for p in dev_induction_probes]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=256)
        inp = enc["input_ids"].to(device)
        amask = enc["attention_mask"].to(device)
        in_len = inp.shape[1]
        with torch.no_grad():
            out_ids = model.generate(
                input_ids=inp,
                attention_mask=amask,
                max_new_tokens=6,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        for item, row in zip(dev_induction_probes, out_ids):
            txt = tokenizer.decode(row[in_len:].tolist(), skip_special_tokens=True)
            words = txt.strip().split()
            first_w = re.sub(r"[^A-Za-z0-9]", "", words[0]) if words else ""
            if first_w.lower() == item["target_word"].lower():
                hits += 1
    finally:
        tokenizer.padding_side = orig_pad_side

    return {
        "local_disjoint_dev_ppl_192": round(dev_ppl_192, 4),
        "local_disjoint_dev_ppl_512": round(dev_ppl_512, 4),
        "local_disjoint_dev_induction_acc": round(hits / max(len(dev_induction_probes), 1), 4),
    }


def export_candidate_to_eval_slot(
    model: LlamaForCausalLM,
    tokenizer: Any,
    provenance: dict[str, Any],
    eval_slot: Path,
) -> None:
    if eval_slot.exists():
        shutil.rmtree(eval_slot)
    eval_slot.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to(device="cpu", dtype=torch.float16)
    model_cpu.config.dtype = "float16"
    model_cpu.save_pretrained(str(eval_slot), safe_serialization=True)
    tokenizer.save_pretrained(str(eval_slot))
    (eval_slot / "compile_provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=True) + "\n"
    )


def run_external_verifier(
    eval_slot: Path,
    round_num: int,
    run_id: str,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(VERIFIER_SCRIPT),
        "--candidate-dir",
        str(eval_slot),
        "--track-id",
        "track4",
        "--round",
        str(round_num),
        "--run-id",
        run_id,
        "--device",
        "cuda",
        "--delete-checkpoint-after-eval",
        "--no-leaderboard-update",
    ]
    print("[track4] Running locked external verifier:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    print(proc.stdout, flush=True)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr, flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Verifier exited with non-zero code {proc.returncode}")
    return json.loads(proc.stdout)


def resolve_mamba_source(mamba_repo_id: str) -> str:
    if mamba_repo_id == "state-spaces/mamba-130m-hf" and Path(LOCAL_MAMBA_130M).is_dir():
        return LOCAL_MAMBA_130M
    return mamba_repo_id


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stage",
        required=True,
        choices=[
            "dev_teacher_baseline",
            "round1",
            "round2",
            "round3_control_and_polish",
            "round4_scaleup",
        ],
    )
    ap.add_argument("--mamba-repo", default="state-spaces/mamba-130m-hf")
    ap.add_argument("--round-num", type=int, default=None)
    ap.add_argument("--run-id", type=str, default=None)
    ap.add_argument("--polish-sec", type=float, default=240.0)
    ap.add_argument("--teacher-seqs", type=int, default=1024)
    ap.add_argument("--compile-seqs", type=int, default=320)
    ap.add_argument("--inter-mult", type=float, default=2.0)
    ap.add_argument("--num-student-layers", type=int, default=None)
    ap.add_argument("--peak-lr", type=float, default=4.8e-4)
    ap.add_argument("--qk-lr", type=float, default=1.2e-3)
    ap.add_argument("--short-batch-size", type=int, default=6)
    ap.add_argument("--full-batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--dry-run-dev", action="store_true")
    ap.add_argument("--skip-control", action="store_true")
    ap.add_argument("--verify-cached-round2", action="store_true")
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--eval-slot", type=Path, default=DEFAULT_EVAL_SLOT)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mamba_path = resolve_mamba_source(args.mamba_repo)
    tokenizer = AutoTokenizer.from_pretrained(mamba_path, trust_remote_code=False)

    corpora = prepare_or_load_disjoint_corpora(
        cache_dir=args.cache_dir,
        mamba_dir=resolve_mamba_source("state-spaces/mamba-130m-hf"),
        device=device,
        seq_len=192,
        compile_num_seqs=320,
        polish_num_seqs=1536,
        dev_num_seqs=32,
    )
    compile_ids = corpora["compile_ids"][: args.compile_seqs]
    dev_prose_ids = corpora["dev_prose_ids"]
    dev_ind_probes = corpora["dev_induction_probes"]
    corpus_meta = corpora["meta"]

    if args.stage == "dev_teacher_baseline":
        mamba = AutoModelForCausalLM.from_pretrained(
            mamba_path, dtype=torch.float16, trust_remote_code=False
        ).to(device).eval()
        metrics = evaluate_local_disjoint_dev(
            mamba, tokenizer, dev_prose_ids, dev_ind_probes, device
        )
        print(json.dumps({"mamba_repo": args.mamba_repo, **metrics}, indent=2))
        return 0

    if args.stage in ("round1", "round2"):
        mode = args.stage
        default_round = 1 if mode == "round1" else 2
        default_slug = (
            "closed_form_ssm_svd_ridge_mamba130m"
            if mode == "round1"
            else "als_gate_multihorizon_rope_induction_mamba130m"
        )
        r_num = args.round_num if args.round_num is not None else default_round
        r_slug = args.run_id or default_slug
        ckpt_cache = args.cache_dir / f"compiled_round2_{args.mamba_repo.replace('/', '--')}"

        if mode == "round2" and args.verify_cached_round2 and ckpt_cache.is_dir():
            student = LlamaForCausalLM.from_pretrained(
                str(ckpt_cache), dtype=torch.float16, trust_remote_code=False
            )
            summary = json.loads((ckpt_cache / "compile_summary.json").read_text())
            dev_metrics = evaluate_local_disjoint_dev(
                student, tokenizer, dev_prose_ids, dev_ind_probes, device
            )
        else:
            student, summary = compile_mamba_to_llama_closed_form(
                mamba_source=mamba_path,
                compile_ids=compile_ids,
                device=device,
                mode=mode,
                num_student_layers=args.num_student_layers,
                intermediate_mult_of_dinner=args.inter_mult,
                batch_size=32,
            )
            dev_metrics = evaluate_local_disjoint_dev(
                student, tokenizer, dev_prose_ids, dev_ind_probes, device
            )
            print(
                json.dumps(
                    {
                        "stage": mode,
                        "dev_metrics": dev_metrics,
                        "summary_head": {k: v for k, v in summary.items() if k != "layers"},
                    },
                    indent=2,
                ),
                flush=True,
            )
            if mode == "round2":
                if ckpt_cache.exists():
                    shutil.rmtree(ckpt_cache)
                student.to("cpu", dtype=torch.float16).save_pretrained(
                    str(ckpt_cache), safe_serialization=True
                )
                tokenizer.save_pretrained(str(ckpt_cache))
                (ckpt_cache / "compile_summary.json").write_text(
                    json.dumps(summary, indent=2) + "\n"
                )

        if args.dry_run_dev:
            return 0

        provenance = {
            "source_family": "mamba_ssm",
            "mamba_sources": [args.mamba_repo],
            "compiler_stage": mode,
            "proven_freshly_generated": True,
            "random_seed": 20260401,
            "zero_transformer_donors_accessed": True,
            "conditioning_sequences_strictly_disjoint": True,
            "conditioning_corpus_meta": corpus_meta,
            "post_compile_gradient_steps": 0,
            "compile_summary": {k: v for k, v in summary.items() if k != "layers"},
            "local_disjoint_dev_metrics": dev_metrics,
        }
        export_candidate_to_eval_slot(student, tokenizer, provenance, args.eval_slot)
        run_external_verifier(args.eval_slot, r_num, r_slug)
        return 0

    if args.stage == "round3_control_and_polish":
        r_num = args.round_num if args.round_num is not None else 3
        ckpt_cache = args.cache_dir / f"compiled_round2_{args.mamba_repo.replace('/', '--')}"
        if not ckpt_cache.is_dir():
            raise FileNotFoundError(f"Expected cached Round 2 checkpoint at {ckpt_cache}")

        polish512_bundle = prepare_or_load_polish512_corpus(
            cache_dir=args.cache_dir,
            mamba_dir=resolve_mamba_source("state-spaces/mamba-130m-hf"),
            device=device,
            num_seqs=6144,
            seq_len=512,
        )
        clean_all_ids = filter_and_augment_clean_polish_ids(
            polish512_bundle["polish512_ids"], tokenizer
        )
        extra_clean_ids = clean_all_ids[1024:].contiguous()
        polish512_meta = {
            **polish512_bundle["meta"],
            "clean_natural_and_word_induction_filtered": True,
            "clean_shape": list(clean_all_ids.shape),
        }

        teacher_bundle = prepare_or_load_multidomain_teacher_bundle(
            cache_dir=args.cache_dir,
            mamba_repo=args.mamba_repo,
            mamba_source=mamba_path,
            tokenizer=tokenizer,
            clean_base_ids=clean_all_ids,
            device=device,
            num_teacher_seqs=args.teacher_seqs,
        )
        extract_sec = float(teacher_bundle["extract_sec"])
        print(
            f"[round3] Ready {teacher_bundle['ids'].shape[0]}x512 Mamba teacher targets "
            f"(extract_sec={extract_sec:.2f}s)",
            flush=True,
        )

        student = LlamaForCausalLM.from_pretrained(
            str(ckpt_cache), dtype=torch.float16, trust_remote_code=False
        )
        r2_summary = json.loads((ckpt_cache / "compile_summary.json").read_text())

        ctrl_receipt_path = "skipped_in_dry_run"
        ctrl_stats: dict[str, Any] = {"wall_clock_polish_sec": 0.0, "optimizer_steps": 0}
        if not args.skip_control:
            # Exact matched wall-clock random-init Transformer control on identical sequences & objective
            ctrl_budget_sec = round(args.polish_sec, 1)
            print(
                f"[round3-control] Training fresh random-init Llama control for exact matched "
                f"{ctrl_budget_sec:.1f}s on identical sequences...",
                flush=True,
            )
            ctrl_model = build_fresh_random_init_llama(student.config, seed=20261219)
            ctrl_stats = polish_functional_kl(
                student=ctrl_model,
                teacher_bundle=teacher_bundle,
                extra_clean_ids=extra_clean_ids,
                device=device,
                wall_clock_budget_sec=ctrl_budget_sec,
                peak_lr=6.0e-4,
                qk_lr=6.0e-4,
                short_seq_batch_size=args.short_batch_size,
                full_seq_batch_size=args.full_batch_size,
                grad_accum=args.grad_accum,
                freeze_embeddings_and_head=False,
                use_grad_checkpointing=args.grad_ckpt,
                seed=20261219,
            )
            ctrl_dev = evaluate_local_disjoint_dev(
                ctrl_model, tokenizer, dev_prose_ids, dev_ind_probes, device
            )
            print(
                json.dumps(
                    {
                        "stage": "round3_random_init_control",
                        "ctrl_stats": ctrl_stats,
                        "dev_metrics": ctrl_dev,
                    },
                    indent=2,
                ),
                flush=True,
            )

            ctrl_slug = "matched_wallclock_random_init_ctrl_mamba130m"
            ctrl_receipt_rel = f"04_weight_decoding/from_scratch_hillclimb/tracks/track4_mamba_to_transformer/receipts/round_{r_num:03d}_{ctrl_slug}.json"
            if not args.dry_run_dev:
                ctrl_prov = {
                    "source_family": "mamba_ssm",
                    "mamba_sources": [args.mamba_repo],
                    "compiler_stage": "round3_matched_wallclock_random_init_control",
                    "is_matched_wallclock_random_init_control": True,
                    "zero_compiled_mamba_weights": True,
                    "proven_freshly_generated": True,
                    "random_seed": 20261219,
                    "zero_transformer_donors_accessed": True,
                    "conditioning_sequences_strictly_disjoint": True,
                    "conditioning_corpus_meta": polish512_meta,
                    "post_compile_gradient_steps": ctrl_stats["optimizer_steps"],
                    "polish_stats": ctrl_stats,
                    "local_disjoint_dev_metrics": ctrl_dev,
                }
                export_candidate_to_eval_slot(ctrl_model, tokenizer, ctrl_prov, args.eval_slot)
                ctrl_ver = run_external_verifier(args.eval_slot, r_num, ctrl_slug)
                ctrl_receipt_path = ctrl_ver["receipt_path"]
            else:
                ctrl_receipt_path = ctrl_receipt_rel

            del ctrl_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

        # Polish Round 2 compiled Mamba->Llama model for exact matched args.polish_sec
        polish_stats = polish_functional_kl(
            student=student,
            teacher_bundle=teacher_bundle,
            extra_clean_ids=extra_clean_ids,
            device=device,
            wall_clock_budget_sec=args.polish_sec,
            peak_lr=args.peak_lr,
            qk_lr=args.qk_lr,
            short_seq_batch_size=args.short_batch_size,
            full_seq_batch_size=args.full_batch_size,
            grad_accum=args.grad_accum,
            freeze_embeddings_and_head=True,
            use_grad_checkpointing=args.grad_ckpt,
            seed=20260403,
        )
        dev_metrics = evaluate_local_disjoint_dev(
            student, tokenizer, dev_prose_ids, dev_ind_probes, device
        )
        print(
            json.dumps(
                {
                    "stage": "round3_compiled_polish",
                    "polish_stats": polish_stats,
                    "dev_metrics": dev_metrics,
                },
                indent=2,
            ),
            flush=True,
        )

        if args.dry_run_dev:
            return 0

        r_slug = args.run_id or "functional_kl_trajectory_polish_mamba130m"
        provenance = {
            "source_family": "mamba_ssm",
            "mamba_sources": [args.mamba_repo],
            "compiler_stage": "round3_functional_kl_polish",
            "proven_freshly_generated": True,
            "random_seed": 20260403,
            "zero_transformer_donors_accessed": True,
            "conditioning_sequences_strictly_disjoint": True,
            "conditioning_corpus_meta": {"compile": corpus_meta, "polish512": polish512_meta},
            "post_compile_gradient_steps": polish_stats["optimizer_steps"],
            "teacher_extraction_wall_clock_sec": extract_sec,
            "matched_wall_clock_random_init_receipt": str(ctrl_receipt_path),
            "matched_control_wall_clock_sec": ctrl_stats["wall_clock_polish_sec"],
            "round2_init_summary": {k: v for k, v in r2_summary.items() if k != "layers"},
            "polish_stats": polish_stats,
            "local_disjoint_dev_metrics": dev_metrics,
        }
        export_candidate_to_eval_slot(student, tokenizer, provenance, args.eval_slot)
        run_external_verifier(args.eval_slot, r_num, r_slug)
        return 0

    if args.stage == "round4_scaleup":
        r_num = args.round_num if args.round_num is not None else 4
        model_tag = (
            args.mamba_repo.split("/")[-1].replace("-hf", "").replace("-", "").replace(".", "p")
        )
        n_lay_tag = f"L{args.num_student_layers}" if args.num_student_layers else "Lauto"
        ckpt_cache = (
            args.cache_dir
            / f"compiled_round4_zero_sgd_{args.mamba_repo.replace('/', '--')}_{n_lay_tag}"
        )
        if args.verify_cached_round2 and ckpt_cache.is_dir():
            student = LlamaForCausalLM.from_pretrained(
                str(ckpt_cache), dtype=torch.float16, trust_remote_code=False
            )
            compile_summary = json.loads((ckpt_cache / "compile_summary.json").read_text())
        else:
            gc.collect()
            student, compile_summary = compile_mamba_to_llama_closed_form(
                mamba_source=mamba_path,
                compile_ids=compile_ids,
                device=device,
                mode="round2_clean",
                num_student_layers=args.num_student_layers,
                intermediate_mult_of_dinner=args.inter_mult,
                batch_size=16,
            )
            if ckpt_cache.exists():
                shutil.rmtree(ckpt_cache)
            student.to("cpu", dtype=torch.float16).save_pretrained(
                str(ckpt_cache), safe_serialization=True
            )
            tokenizer.save_pretrained(str(ckpt_cache))
            (ckpt_cache / "compile_summary.json").write_text(
                json.dumps(compile_summary, indent=2) + "\n"
            )

        zero_sgd_dev = evaluate_local_disjoint_dev(
            student, tokenizer, dev_prose_ids, dev_ind_probes, device
        )
        print(
            json.dumps(
                {
                    "stage": "round4_zero_sgd_compiled",
                    "mamba_repo": args.mamba_repo,
                    "dev_metrics": zero_sgd_dev,
                },
                indent=2,
            ),
            flush=True,
        )

        polish512_bundle = prepare_or_load_polish512_corpus(
            cache_dir=args.cache_dir,
            mamba_dir=resolve_mamba_source("state-spaces/mamba-130m-hf"),
            device=device,
            num_seqs=6144,
            seq_len=512,
        )
        clean_all_ids = filter_and_augment_clean_polish_ids(
            polish512_bundle["polish512_ids"], tokenizer
        )
        extra_clean_ids = clean_all_ids[1024:].contiguous()
        polish512_meta = {
            **polish512_bundle["meta"],
            "clean_natural_and_word_induction_filtered": True,
            "clean_shape": list(clean_all_ids.shape),
        }
        del polish512_bundle, clean_all_ids
        gc.collect()

        if args.polish_sec > 0.0:
            teacher_bundle = prepare_or_load_multidomain_teacher_bundle(
                cache_dir=args.cache_dir,
                mamba_repo=args.mamba_repo,
                mamba_source=mamba_path,
                tokenizer=tokenizer,
                clean_base_ids=extra_clean_ids,
                device=device,
                num_teacher_seqs=args.teacher_seqs,
                batch_size=12,
            )
            extract_sec = float(teacher_bundle["extract_sec"])
            polish_stats = polish_functional_kl(
                student=student,
                teacher_bundle=teacher_bundle,
                extra_clean_ids=extra_clean_ids,
                device=device,
                wall_clock_budget_sec=args.polish_sec,
                peak_lr=args.peak_lr,
                qk_lr=args.qk_lr,
                short_seq_batch_size=args.short_batch_size,
                full_seq_batch_size=args.full_batch_size,
                grad_accum=args.grad_accum,
                freeze_embeddings_and_head=True,
                use_grad_checkpointing=args.grad_ckpt,
                seed=20260404,
            )
            del teacher_bundle
            gc.collect()
        else:
            extract_sec = 0.0
            polish_stats = {
                "optimizer_steps": 0,
                "wall_clock_polish_sec": 0.0,
            }

        dev_metrics = evaluate_local_disjoint_dev(
            student, tokenizer, dev_prose_ids, dev_ind_probes, device
        )
        print(
            json.dumps(
                {
                    "stage": "round4_final",
                    "mamba_repo": args.mamba_repo,
                    "polish_stats": polish_stats,
                    "dev_metrics": dev_metrics,
                },
                indent=2,
            ),
            flush=True,
        )

        if args.dry_run_dev:
            return 0

        r_slug = args.run_id or f"scaleup_{model_tag}_compiled_llama"
        provenance = {
            "source_family": "mamba_ssm",
            "mamba_sources": [args.mamba_repo],
            "compiler_stage": "round4_scaleup_mamba_to_llama",
            "proven_freshly_generated": True,
            "random_seed": 20260404,
            "zero_transformer_donors_accessed": True,
            "conditioning_sequences_strictly_disjoint": True,
            "conditioning_corpus_meta": {"compile": corpus_meta, "polish512": polish512_meta},
            "post_compile_gradient_steps": polish_stats["optimizer_steps"],
            "teacher_extraction_wall_clock_sec": extract_sec,
            "compile_summary": {k: v for k, v in compile_summary.items() if k != "layers"},
            "zero_sgd_local_dev_metrics": zero_sgd_dev,
            "polish_stats": polish_stats,
            "local_disjoint_dev_metrics": dev_metrics,
        }
        export_candidate_to_eval_slot(student, tokenizer, provenance, args.eval_slot)
        run_external_verifier(args.eval_slot, r_num, r_slug)
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
