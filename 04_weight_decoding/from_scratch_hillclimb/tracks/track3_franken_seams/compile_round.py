"""Command-line compiler and external-verifier runner for Track 3 Franken-depth synthesis."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoTokenizer

torch.set_num_threads(4)

from gauge_alignment import align_donor_pool
from seam_compiler import compile_franken_seam_model, exclusive_mps_lock

TRACK_DIR = Path(__file__).resolve().parent
HILLCLIMB_DIR = TRACK_DIR.parent.parent
VERIFIER_SCRIPT = HILLCLIMB_DIR / "verifier" / "verify_from_scratch_external.py"
VERIFIER_LOCK_JSON = HILLCLIMB_DIR / "verifier" / "VERIFIER_LOCK.json"
EXPECTED_VERIFIER_SHA256 = "1963f7d40d97d5852c11047585c171320f5507ac1d64ca649fa577dfa41716da"

RUNTIME_ROOT = Path(os.environ.get("MUAT_FS_RUNTIME_ROOT", "/private/tmp/muat-fs-hillclimb"))
SCRAMBLED_ROOT = RUNTIME_ROOT / "scrambled_donors"
EVAL_SLOT_DIR = RUNTIME_ROOT / "eval_slot" / "track3"
HARD_DISK_FLOOR_GIB = 15.0

FULL_DONOR_WEIGHTS: dict[str, float] = {
    "donor_01_smollm_v1_instruct": 0.34,
    "donor_02_smollm2_base": 0.33,
    "donor_03_smollm2_step240k": 0.33,
}

# Independent synthetic diagnostic sentences (100% disjoint from verifier evaluation benchmarks)
SYNTHETIC_DIAG_TEXTS: list[str] = [
    "Water boils at one hundred degrees Celsius under standard atmospheric pressure at sea level.",
    "The gravitational pull of the Moon and the Sun creates ocean tides on Earth every day.",
    "Vaccines train the immune system to recognize pathogens by introducing harmless antigens.",
    "def merge_two_lists(a: list[int], b: list[int]) -> list[int]:\n    return sorted(a + b)\n",
    "If a train travels 60 miles per hour for 3 hours, the total distance traveled is 180 miles.",
    "Photosynthesis converts light energy into chemical energy stored in glucose molecules inside plant chloroplasts.",
]


def check_disk_floor(stage: str) -> float:
    st = os.statvfs("/")
    free_gib = (st.f_bavail * st.f_frsize) / (1024 ** 3)
    if free_gib < HARD_DISK_FLOOR_GIB:
        raise RuntimeError(f"Disk guard triggered at {stage}: {free_gib:.3f} GiB < {HARD_DISK_FLOOR_GIB:.1f} GiB")
    return free_gib


def verify_lock_integrity() -> str:
    lock_data = json.loads(VERIFIER_LOCK_JSON.read_text(encoding="utf-8"))
    locked_sha = str(lock_data["verifier_sha256"])
    if locked_sha != EXPECTED_VERIFIER_SHA256:
        raise RuntimeError(f"VERIFIER_LOCK mismatch: {locked_sha} != {EXPECTED_VERIFIER_SHA256}")
    h = hashlib.sha256(VERIFIER_SCRIPT.read_bytes()).hexdigest()
    if h != EXPECTED_VERIFIER_SHA256:
        raise RuntimeError(f"Verifier script hash mismatch: {h} != {EXPECTED_VERIFIER_SHA256}")
    return h


def score_model_in_memory(
    model: Any,
    tokenizer: Any,
    probe_ids: torch.Tensor,
    ref_probe_logits: np.ndarray,
) -> dict[str, float]:
    """Compute synthetic diagnostic PPL and probe reference top-16 KL / overlap on MPS or CPU."""
    text = "\n\n".join(SYNTHETIC_DIAG_TEXTS)
    ids = torch.tensor(tokenizer.encode(text, add_special_tokens=False), dtype=torch.long)

    ref_t = torch.from_numpy(ref_probe_logits.astype(np.float32))
    ref_top64_vals, ref_top64_idx = torch.topk(ref_t, k=64, dim=-1)
    ref_probs_64 = torch.softmax(ref_top64_vals, dim=-1)
    ref_top16_sets = [set(row.tolist()) for row in ref_top64_idx[:, :16]]

    use_mps = torch.backends.mps.is_available()
    if use_mps:
        with exclusive_mps_lock():
            dev = torch.device("mps")
            model.to(dev)
            with torch.no_grad():
                s_logits = model(input_ids=ids[:-1].unsqueeze(0).to(dev)).logits[0].float().cpu()
                p_logits = model(input_ids=probe_ids.to(dev)).logits[:, -4:, :].reshape(256, -1).float().cpu()
            model.to("cpu")
            torch.mps.empty_cache()
    else:
        with torch.no_grad():
            s_logits = model(input_ids=ids[:-1].unsqueeze(0)).logits[0].float()
            p_logits = model(input_ids=probe_ids).logits[:, -4:, :].reshape(256, -1).float()

    nll = float(F.cross_entropy(s_logits, ids[1:]).item())
    syn_ppl = math.exp(min(nll, 25.0))

    # Top-64 restricted KL(P_ref_top64 || P_cand_top64) + Top-16 recall against full 3-donor consensus
    cand_64 = torch.gather(p_logits, dim=-1, index=ref_top64_idx)
    cand_logp_64 = F.log_softmax(cand_64, dim=-1)
    kl_64 = float(
        torch.sum(ref_probs_64 * (torch.log(torch.clamp(ref_probs_64, min=1e-9)) - cand_logp_64), dim=-1)
        .mean()
        .item()
    )

    cand_top16 = torch.topk(p_logits, k=16, dim=-1).indices
    overlap = sum(
        len(set(cand_top16[i].tolist()) & ref_top16_sets[i]) for i in range(256)
    ) / float(256 * 16)

    return {
        "synthetic_diag_ppl": round(syn_ppl, 3),
        "consensus_top64_kl": round(kl_64, 5),
        "consensus_top16_overlap": round(overlap, 5),
    }


def run_round4_lodo_and_seam_ablations(
    full_bundles: dict[str, Any],
    full_model_metrics: dict[str, float],
    ref_probe_logits: np.ndarray,
    tokenizer: Any,
    probe_ids: torch.Tensor,
) -> dict[str, Any]:
    """Execute Leave-One-Donor-Out (LODO) and Linear-vs-Nonlinear SiLU Seam ablations in memory."""
    variants: list[tuple[str, dict[str, float], str]] = [
        (
            "lodo_without_donor_01_smollm_v1_instruct",
            {
                "donor_01_smollm_v1_instruct": 0.0,
                "donor_02_smollm2_base": 0.50,
                "donor_03_smollm2_step240k": 0.50,
            },
            "round3_fine6_als",
        ),
        (
            "lodo_without_donor_02_smollm2_base",
            {
                "donor_01_smollm_v1_instruct": 0.50,
                "donor_02_smollm2_base": 0.0,
                "donor_03_smollm2_step240k": 0.50,
            },
            "round3_fine6_als",
        ),
        (
            "lodo_without_donor_03_smollm2_step240k",
            {
                "donor_01_smollm_v1_instruct": 0.50,
                "donor_02_smollm2_base": 0.50,
                "donor_03_smollm2_step240k": 0.0,
            },
            "round3_fine6_als",
        ),
        (
            "ablation_linear_procrustes_seams_no_silu",
            dict(FULL_DONOR_WEIGHTS),
            "round4_linear_ablation",
        ),
    ]

    results: dict[str, Any] = {
        "full_3donor_nonlinear_silu_seams": full_model_metrics,
        "ablations": {},
    }

    all_lodo_degraded = True
    for v_name, v_weights, v_mode in variants:
        if v_mode == "round4_linear_ablation":
            v_bundles = full_bundles
        else:
            v_bundles = align_donor_pool(
                SCRAMBLED_ROOT,
                donor_weights=v_weights,
                mode="unrolled_rope_wiener",
            )
        v_model, v_meta = compile_franken_seam_model(
            SCRAMBLED_ROOT,
            bundles=v_bundles,
            round_mode=v_mode,
        )
        v_scores = score_model_in_memory(v_model, tokenizer, probe_ids, ref_probe_logits)
        del v_model
        gc.collect()

        delta_kl = round(v_scores["consensus_top64_kl"] - full_model_metrics["consensus_top64_kl"], 5)
        delta_ppl = round(v_scores["synthetic_diag_ppl"] - full_model_metrics["synthetic_diag_ppl"], 3)
        delta_overlap = round(v_scores["consensus_top16_overlap"] - full_model_metrics["consensus_top16_overlap"], 5)
        degraded = bool((delta_kl > 0.0) or (delta_ppl > 0.0) or (delta_overlap < 0.0))
        if v_name.startswith("lodo_") and not degraded:
            all_lodo_degraded = False

        results["ablations"][v_name] = {
            "donor_weights": v_weights,
            "round_mode": v_mode,
            "num_hidden_layers": v_meta["num_hidden_layers"],
            "num_nonlinear_silu_seams": v_meta["num_nonlinear_silu_seams"],
            "metrics": v_scores,
            "delta_vs_full_3donor_silu": {
                "consensus_top64_kl_increase": delta_kl,
                "synthetic_diag_ppl_increase": delta_ppl,
                "consensus_top16_overlap_change": delta_overlap,
            },
            "degradation_confirmed": degraded,
        }

    lin_entry = results["ablations"]["ablation_linear_procrustes_seams_no_silu"]
    results["all_three_donors_necessary_lodo_verified"] = all_lodo_degraded
    results["nonlinear_silu_beats_linear_seams"] = bool(lin_entry["degradation_confirmed"])
    return results


def save_candidate_to_eval_slot(
    model: Any,
    provenance: dict[str, Any],
) -> Path:
    if EVAL_SLOT_DIR.exists():
        shutil.rmtree(EVAL_SLOT_DIR)
    EVAL_SLOT_DIR.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(str(EVAL_SLOT_DIR), safe_serialization=True)

    # Copy shared SmolLM tokenizer assets from donor_01 (eos_token_id=2 matches LlamaConfig)
    tok_src = SCRAMBLED_ROOT / "donor_01_smollm_v1_instruct"
    for fname in [
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
    ]:
        src_p = tok_src / fname
        if src_p.is_file():
            shutil.copy2(src_p, EVAL_SLOT_DIR / fname)

    prov_path = EVAL_SLOT_DIR / "compile_provenance.json"
    prov_path.write_text(json.dumps(provenance, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return EVAL_SLOT_DIR


def main() -> int:
    parser = argparse.ArgumentParser(description="Compile and verify Track 3 Franken-depth round.")
    parser.add_argument("--round", type=int, required=True, choices=[1, 2, 3, 4], dest="round_num")
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--force-rung2", action="store_true")
    args = parser.parse_args()

    t0 = time.monotonic()
    free_in = check_disk_floor("compile_entry")
    verifier_sha = verify_lock_integrity()

    default_specs: dict[int, tuple[str, str, str]] = {
        1: ("franken3_linear_procrustes", "linear_procrustes", "round1_linear"),
        2: ("gauge_rope_silu_seams", "unrolled_rope_wiener", "round2_silu_seams"),
        3: ("fine6_als_ensemble_readout", "unrolled_rope_wiener", "round3_fine6_als"),
        4: ("lodo_verified_nonlinear_seams", "unrolled_rope_wiener", "round3_fine6_als"),
    }
    def_run_id, gauge_mode, round_mode = default_specs[args.round_num]
    run_id = args.run_id or def_run_id

    print(f"[Track 3 | Round {args.round_num}] Aligning 3-donor pool (gauge_mode={gauge_mode})...")
    bundles = align_donor_pool(
        SCRAMBLED_ROOT,
        donor_weights=FULL_DONOR_WEIGHTS,
        mode=gauge_mode,
    )

    print(f"[Track 3 | Round {args.round_num}] Compiling Franken-depth model (round_mode={round_mode})...")
    model, compile_meta = compile_franken_seam_model(
        SCRAMBLED_ROOT,
        bundles=bundles,
        round_mode=round_mode,
    )

    tokenizer = AutoTokenizer.from_pretrained(str(SCRAMBLED_ROOT / "donor_01_smollm_v1_instruct"), trust_remote_code=False)
    probe_ids = load_file(str(SCRAMBLED_ROOT / "probe_tokens.safetensors"))["probe_input_ids"]
    ref_probe_logits = sum(b.weight_share * b.probe_logits_full for b in bundles.values())
    in_mem_scores = score_model_in_memory(model, tokenizer, probe_ids, ref_probe_logits)
    print(f"[Track 3 | Round {args.round_num}] In-memory diagnostic scores: {json.dumps(in_mem_scores)}")

    lodo_verified = False
    ablation_summary: dict[str, Any] | None = None
    if args.round_num == 4:
        print("[Track 3 | Round 4] Running Leave-One-Donor-Out (LODO) & Linear-vs-Nonlinear SiLU Seam ablations...")
        ablation_summary = run_round4_lodo_and_seam_ablations(
            full_bundles=bundles,
            full_model_metrics=in_mem_scores,
            ref_probe_logits=ref_probe_logits,
            tokenizer=tokenizer,
            probe_ids=probe_ids,
        )
        lodo_verified = bool(ablation_summary["all_three_donors_necessary_lodo_verified"])
        ablation_out = TRACK_DIR / "receipts" / "lodo_and_seam_ablation_summary.json"
        ablation_out.parent.mkdir(parents=True, exist_ok=True)
        ablation_out.write_text(json.dumps(ablation_summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
        print(f"[Track 3 | Round 4] Saved ablation receipt -> {ablation_out} (lodo_verified={lodo_verified})")

    compile_sec = round(time.monotonic() - t0, 3)
    provenance: dict[str, Any] = {
        "track_id": "track3_franken_seams",
        "category": "B",
        "round": args.round_num,
        "run_id": run_id,
        "compiler_architecture": "Cross-Family Franken-Depth Nonlinear SiLU Micro-Expert Seam Compiler",
        "donor_weights": FULL_DONOR_WEIGHTS,
        "post_compile_gradient_steps": 0,
        "gauge_alignment_mode": gauge_mode,
        "compile_wall_clock_sec": compile_sec,
        "verifier_lock_sha256": verifier_sha,
        "lodo_degradation_verified": lodo_verified,
        "compile_metadata": compile_meta,
        "in_memory_diagnostic_scores": in_mem_scores,
    }
    if ablation_summary is not None:
        provenance["round4_ablation_summary"] = ablation_summary

    save_candidate_to_eval_slot(model, provenance)
    del model
    gc.collect()
    check_disk_floor("after_save_pretrained")

    cmd = [
        sys.executable,
        str(VERIFIER_SCRIPT),
        "--candidate-dir",
        str(EVAL_SLOT_DIR),
        "--track-id",
        "track3_franken_seams",
        "--round",
        str(args.round_num),
        "--run-id",
        run_id,
        "--delete-checkpoint-after-eval",
        "--no-leaderboard-update",
    ]
    if lodo_verified:
        cmd.append("--lodo-degradation-verified")
    if args.force_rung2:
        cmd.append("--force-rung2")

    print(f"[Track 3 | Round {args.round_num}] Invoking locked external verifier...")
    proc = subprocess.run(cmd, text=True, capture_output=True, check=False)
    sys.stdout.write(proc.stdout)
    if proc.stderr:
        sys.stderr.write(proc.stderr)

    free_out = check_disk_floor("compile_exit")
    print(f"[Track 3 | Round {args.round_num}] Exit code={proc.returncode} | Free disk={free_out:.2f} GiB (entry={free_in:.2f} GiB)")
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
