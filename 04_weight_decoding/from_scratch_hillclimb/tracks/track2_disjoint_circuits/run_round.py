#!/usr/bin/env python3
"""End-to-end compiler and external verifier runner for Track 2 (Rounds 1-4)."""

from __future__ import annotations

import argparse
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

import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer, LlamaForCausalLM

TRACK_DIR = Path(__file__).resolve().parent
HILLCLIMB_DIR = TRACK_DIR.parent.parent
if str(HILLCLIMB_DIR) not in sys.path:
    sys.path.insert(0, str(HILLCLIMB_DIR))
if str(TRACK_DIR) not in sys.path:
    sys.path.insert(0, str(TRACK_DIR))

from compiler.conditioning import build_disjoint_conditioning_batches
from compiler.council import (
    build_council_config,
    compile_council_state_dict,
)
from compiler.gauge import recover_donor_gauges
from tools.probe_interface import (
    list_scrambled_donors,
    load_donor_probe_interface,
    load_donor_weights,
    load_probe_tokens,
)

RUNTIME_ROOT = Path(os.environ.get("MUAT_FS_RUNTIME_ROOT", "/private/tmp/muat-fs-hillclimb"))
SCRAMBLED_ROOT = RUNTIME_ROOT / "scrambled_donors"
EVAL_SLOT_TRACK2 = RUNTIME_ROOT / "eval_slot" / "track2"
MPS_LOCK_PATH = RUNTIME_ROOT / "mps_gpu.lock"
VERIFIER_SCRIPT = HILLCLIMB_DIR / "verifier" / "verify_from_scratch_external.py"
VERIFIER_LOCK_JSON = HILLCLIMB_DIR / "verifier" / "VERIFIER_LOCK.json"
EXPECTED_VERIFIER_SHA256 = "1963f7d40d97d5852c11047585c171320f5507ac1d64ca649fa577dfa41716da"
HARD_DISK_FLOOR_GIB = 15.0

DEFAULT_DONOR_WEIGHTS: dict[str, float] = {
    "donor_01_smollm_v1_instruct": 0.34,
    "donor_02_smollm2_base": 0.33,
    "donor_03_smollm2_step240k": 0.33,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def verify_environment_and_disk() -> float:
    lock_meta = json.loads(VERIFIER_LOCK_JSON.read_text(encoding="utf-8"))
    actual_sha = sha256_file(VERIFIER_SCRIPT)
    if lock_meta["verifier_sha256"] != EXPECTED_VERIFIER_SHA256 or actual_sha != EXPECTED_VERIFIER_SHA256:
        raise RuntimeError(
            f"Verifier lock mismatch: lock={lock_meta['verifier_sha256']}, actual={actual_sha}"
        )
    stat = os.statvfs("/")
    free_gib = (stat.f_bavail * stat.f_frsize) / (1024**3)
    if free_gib < HARD_DISK_FLOOR_GIB:
        raise RuntimeError(f"Insufficient free disk space: {free_gib:.2f} GiB < {HARD_DISK_FLOOR_GIB:.2f} GiB")
    return free_gib


def build_disjoint_lodo_validation_passages() -> list[str]:
    """Strictly separate natural English, arithmetic, and Python validation passages for LODO checks."""
    return [
        (
            "Oceanic circulation distributes solar heat from equatorial waters toward polar latitudes "
            "through wind-driven gyres and deep thermohaline currents driven by salinity gradients."
        ),
        (
            "Photosynthetic organisms capture photons inside chlorophyll complexes to split water "
            "molecules, release diatomic oxygen, and synthesize adenosine triphosphate for carbon fixation."
        ),
        (
            "Question: A research library shelves 18 journals on each rack across 12 racks on the "
            "first floor and 8 racks on the second floor. After loaning 65 journals, how many remain?\n"
            "Answer: Let us compute 12 + 8 = 20 racks, 20 * 18 = 360 journals, and 360 - 65 = 295 journals."
        ),
        (
            "def binary_search_index(sorted_values: list[int], target: int) -> int:\n"
            "    low, high = 0, len(sorted_values) - 1\n"
            "    while low <= high:\n"
            "        mid = (low + high) // 2\n"
            "        if sorted_values[mid] == target:\n"
            "            return mid\n"
            "        if sorted_values[mid] < target:\n"
            "            low = mid + 1\n"
            "        else:\n"
            "            high = mid - 1\n"
            "    return -1\n"
        ),
        (
            "In digital signal processing, sampling a bandlimited waveform above twice its highest "
            "frequency allows exact reconstruction without aliasing via sinc interpolation."
        ),
        (
            "Plate tectonics explains continental drift, mid-ocean ridge spreading, and subduction "
            "zone volcanism through convective mantle flow beneath rigid lithospheric plates."
        ),
    ]


def evaluate_local_validation_ppl(
    state_dict: dict[str, torch.Tensor],
    tokenizer: Any,
    passages: list[str],
    probe_ids: torch.Tensor,
) -> dict[str, float]:
    """Evaluate token PPL on strictly separate synthetic validation text and probe sequences on CPU."""
    cfg = build_council_config()
    model = LlamaForCausalLM(cfg).to(torch.float32)
    model.load_state_dict({k: v.to(torch.float32) for k, v in state_dict.items()})
    model.eval()

    text = "\n\n".join(passages)
    ids = tokenizer.encode(text, add_special_tokens=False)
    seq = torch.tensor(ids, dtype=torch.long).unsqueeze(0)
    with torch.no_grad():
        logits = model(input_ids=seq[:, :-1]).logits[0].to(torch.float64)
        nll_val = float(
            torch.nn.functional.cross_entropy(logits, seq[0, 1:], reduction="mean").item()
        )
        p_logits = model(input_ids=probe_ids[:, :-1]).logits.to(torch.float64)
        nll_probe = float(
            torch.nn.functional.cross_entropy(
                p_logits.reshape(-1, p_logits.shape[-1]),
                probe_ids[:, 1:].reshape(-1),
                reduction="mean",
            ).item()
        )
    del model
    return {
        "disjoint_val_ppl": round(math.exp(min(nll_val, 30.0)), 4),
        "probe_seq_ppl": round(math.exp(min(nll_probe, 30.0)), 4),
    }


def write_ephemeral_checkpoint(
    cand_dir: Path,
    state_dict: dict[str, torch.Tensor],
    provenance: dict[str, Any],
    tokenizer_src_dir: Path,
) -> None:
    """Write HF save_pretrained-compatible checkpoint exclusively inside eval_slot/track2."""
    if cand_dir.exists():
        shutil.rmtree(cand_dir)
    cand_dir.mkdir(parents=True, exist_ok=True)

    cfg = build_council_config()
    cfg.save_pretrained(str(cand_dir))

    for fname in [
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
    ]:
        src = tokenizer_src_dir / fname
        if src.is_file():
            shutil.copy2(src, cand_dir / fname)

    save_file(state_dict, str(cand_dir / "model.safetensors"))
    (cand_dir / "compile_provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


def knockout_donor_slots_in_compiled_sd(
    full_sd: dict[str, torch.Tensor],
    drop_idx: int,
) -> dict[str, torch.Tensor]:
    """Zero out all disjoint circuit slots belonging to drop_idx in a compiled 3-donor state dict."""
    ko_sd = {k: v.clone() for k, v in full_sd.items()}
    # Zero specialist innovation channels (95 dims) and dedicated carrier channel (1 dim)
    inn_start = 576 + drop_idx * 95
    ko_sd["model.embed_tokens.weight"][:, inn_start : inn_start + 95] = 0
    ko_sd["model.embed_tokens.weight"][:, 861 + drop_idx] = 0
    ko_sd["lm_head.weight"][:, inn_start : inn_start + 95] = 0
    ko_sd["lm_head.weight"][:, 861 + drop_idx] = 0

    q_start = drop_idx * 576
    mlp_start = drop_idx * 1536
    for l_idx in range(30):
        p = f"model.layers.{l_idx}"
        ko_sd[f"{p}.self_attn.o_proj.weight"][:, q_start : q_start + 576] = 0
        ko_sd[f"{p}.mlp.down_proj.weight"][:, mlp_start : mlp_start + 1536] = 0
    return ko_sd


def run_lodo_verification(
    donor_ids: list[str],
    donor_sds: list[dict[str, torch.Tensor]],
    donor_probes: list[dict[str, torch.Tensor]],
    probe_ids: torch.Tensor,
    cond_ids: torch.Tensor,
    tokenizer: Any,
    full_sd: dict[str, torch.Tensor],
    rank_k: int,
    innov_scale: float,
    dagger_ridge_attn: float,
    dagger_ridge_mlp: float,
    lm_head_ridge: float,
    logit_temperature: float,
) -> dict[str, Any]:
    """Verify LODO degradation under both disjoint-slot donor knockout and cap-respecting 2-donor recompilation."""
    val_passages = build_disjoint_lodo_validation_passages()
    full_metrics = evaluate_local_validation_ppl(full_sd, tokenizer, val_passages, probe_ids)

    ablations: list[dict[str, Any]] = []
    all_degraded = True

    for drop_idx, drop_id in enumerate(donor_ids):
        # 1. Direct disjoint-slot knockout inside the compiled 3-donor Council-of-Circuits
        ko_sd = knockout_donor_slots_in_compiled_sd(full_sd, drop_idx)
        ko_metrics = evaluate_local_validation_ppl(ko_sd, tokenizer, val_passages, probe_ids)
        del ko_sd

        # 2. Cap-respecting 2-donor LODO recompilation (preserving each remaining donor's legal <= 0.34 weight)
        lodo_weights = {
            d: (0.0 if i == drop_idx else DEFAULT_DONOR_WEIGHTS[d])
            for i, d in enumerate(donor_ids)
        }
        lodo_gauges = recover_donor_gauges(
            donor_ids=donor_ids,
            donor_sds=donor_sds,
            donor_probes=donor_probes,
            donor_weights=lodo_weights,
            mode="sequential_30_layer",
            rank_k=rank_k,
            innov_scale=innov_scale,
        )
        lodo_sd, _ = compile_council_state_dict(
            donor_sds=donor_sds,
            donor_probes=donor_probes,
            gauge_bundle=lodo_gauges,
            probe_input_ids=probe_ids,
            cond_input_ids=cond_ids,
            mps_lock_path=MPS_LOCK_PATH,
            tokenizer=tokenizer,
            round_mode="round3_calibrated",
            innov_scale=innov_scale,
            dagger_ridge_attn=dagger_ridge_attn,
            dagger_ridge_mlp=dagger_ridge_mlp,
            lm_head_ridge=lm_head_ridge,
            logit_temperature=logit_temperature,
        )
        recomp_metrics = evaluate_local_validation_ppl(lodo_sd, tokenizer, val_passages, probe_ids)
        del lodo_sd

        rc_delta_val = recomp_metrics["disjoint_val_ppl"] - full_metrics["disjoint_val_ppl"]
        rc_delta_probe = recomp_metrics["probe_seq_ppl"] - full_metrics["probe_seq_ppl"]

        # Authoritative LODO criterion: recompiling the pipeline without drop_id degrades both held-out splits
        degraded = (rc_delta_val > 0.0) and (rc_delta_probe > 0.0)
        if not degraded:
            all_degraded = False

        ablations.append(
            {
                "dropped_donor": drop_id,
                "active_weights": lodo_weights,
                "recompiled_2donor_disjoint_val_ppl": recomp_metrics["disjoint_val_ppl"],
                "recompiled_2donor_probe_seq_ppl": recomp_metrics["probe_seq_ppl"],
                "recompiled_2donor_delta_val_ppl": round(rc_delta_val, 4),
                "recompiled_2donor_delta_probe_ppl": round(rc_delta_probe, 4),
                "uncalibrated_slot_knockout_disjoint_val_ppl": ko_metrics["disjoint_val_ppl"],
                "uncalibrated_slot_knockout_probe_seq_ppl": ko_metrics["probe_seq_ppl"],
                "strictly_degraded_lodo": degraded,
            }
        )

    return {
        "full_3donor_council": full_metrics,
        "leave_one_donor_out_ablations": ablations,
        "lodo_all_three_donors_necessary": all_degraded,
    }


def main() -> int:
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser(description="Run a Track 2 Council-of-Circuits compilation round.")
    parser.add_argument("--round", type=int, required=True, choices=[1, 2, 3, 4, 5, 6, 7])
    parser.add_argument("--run-id", type=str, required=True)
    parser.add_argument("--rank-k", type=int, default=80)
    parser.add_argument("--innov-scale", type=float, default=1.35)
    parser.add_argument("--dagger-ridge-attn", type=float, default=180.0)
    parser.add_argument("--dagger-ridge-mlp", type=float, default=360.0)
    parser.add_argument("--lm-head-ridge", type=float, default=140.0)
    parser.add_argument("--logit-temperature", type=float, default=0.22)
    parser.add_argument("--force-rung2", action="store_true")
    parser.add_argument("--receipt-out", type=Path, default=None)
    args = parser.parse_args()

    t_start = time.monotonic()
    free_gib = verify_environment_and_disk()

    donors_meta = list_scrambled_donors()
    donor_ids = [d["donor_id"] for d in donors_meta]
    donor_sds = [load_donor_weights(d) for d in donor_ids]
    donor_probes = [load_donor_probe_interface(d) for d in donor_ids]
    probe_ids = load_probe_tokens()

    tok_src = SCRAMBLED_ROOT / "donor_02_smollm2_base"
    tokenizer = AutoTokenizer.from_pretrained(str(tok_src))
    cond_ids = build_disjoint_conditioning_batches(tokenizer, num_sequences=64, seq_len=32)

    if args.round == 1:
        gauge_mode = "embed_only"
        round_mode = "round1_uniform"
    elif args.round == 2:
        gauge_mode = "sequential_30_layer"
        round_mode = "round2_dagger"
    else:
        gauge_mode = "sequential_30_layer"
        round_mode = "round3_calibrated"

    gauge_bundle = recover_donor_gauges(
        donor_ids=donor_ids,
        donor_sds=donor_sds,
        donor_probes=donor_probes,
        donor_weights=DEFAULT_DONOR_WEIGHTS,
        mode=gauge_mode,
        rank_k=args.rank_k,
        innov_scale=args.innov_scale,
    )

    state_dict, telemetry = compile_council_state_dict(
        donor_sds=donor_sds,
        donor_probes=donor_probes,
        gauge_bundle=gauge_bundle,
        probe_input_ids=probe_ids,
        cond_input_ids=cond_ids,
        mps_lock_path=MPS_LOCK_PATH,
        tokenizer=tokenizer,
        round_mode=round_mode,
        innov_scale=args.innov_scale,
        dagger_ridge_attn=args.dagger_ridge_attn,
        dagger_ridge_mlp=args.dagger_ridge_mlp,
        lm_head_ridge=args.lm_head_ridge,
        logit_temperature=args.logit_temperature,
    )

    lodo_report: dict[str, Any] | None = None
    lodo_verified = False
    if args.round >= 4:
        lodo_report = run_lodo_verification(
            donor_ids=donor_ids,
            donor_sds=donor_sds,
            donor_probes=donor_probes,
            probe_ids=probe_ids,
            cond_ids=cond_ids,
            tokenizer=tokenizer,
            full_sd=state_dict,
            rank_k=args.rank_k,
            innov_scale=args.innov_scale,
            dagger_ridge_attn=args.dagger_ridge_attn,
            dagger_ridge_mlp=args.dagger_ridge_mlp,
            lm_head_ridge=args.lm_head_ridge,
            logit_temperature=args.logit_temperature,
        )
        lodo_verified = bool(lodo_report["lodo_all_three_donors_necessary"])
        lodo_path = TRACK_DIR / "receipts" / f"lodo_report_round_{args.round:03d}_{args.run_id}.json"
        lodo_path.parent.mkdir(parents=True, exist_ok=True)
        lodo_path.write_text(json.dumps(lodo_report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    compile_sec = round(time.monotonic() - t_start, 3)
    provenance: dict[str, Any] = {
        "track_id": "track2_disjoint_circuits",
        "category": "B",
        "round": args.round,
        "run_id": args.run_id,
        "compiler_architecture": "Disjoint-Slot Non-Averaging Council-of-Circuits LlamaForCausalLM",
        "student_shape": {
            "hidden_size": 864,
            "shared_canonical_dim": 576,
            "specialist_innovation_dim_per_donor": 95,
            "carrier_channels_per_donor": 1,
            "num_hidden_layers": 30,
            "num_attention_heads": 27,
            "num_key_value_heads": 9,
            "head_dim": 64,
            "intermediate_size": 4608,
            "vocab_size": 49152,
        },
        "donor_weights": DEFAULT_DONOR_WEIGHTS,
        "post_compile_gradient_steps": 0,
        "gauge_recovery_mode": gauge_mode,
        "round_compile_mode": round_mode,
        "rank_k": args.rank_k,
        "embed_subspace_procrustes_audit": gauge_bundle.embed_procrustes_audit,
        "compile_wall_clock_sec": compile_sec,
        "free_disk_gib_before_save": round(free_gib, 3),
        "telemetry": telemetry,
        "lodo_degradation_verified": lodo_verified,
    }
    if lodo_report is not None:
        provenance["lodo_summary"] = lodo_report

    cand_dir = EVAL_SLOT_TRACK2 / f"round_{args.round:03d}_{args.run_id}"
    write_ephemeral_checkpoint(cand_dir, state_dict, provenance, tok_src)
    del state_dict

    cmd = [
        sys.executable,
        str(VERIFIER_SCRIPT),
        "--candidate-dir",
        str(cand_dir),
        "--track-id",
        "track2_disjoint_circuits",
        "--round",
        str(args.round),
        "--run-id",
        args.run_id,
        "--delete-checkpoint-after-eval",
        "--no-leaderboard-update",
    ]
    if args.force_rung2:
        cmd.append("--force-rung2")
    if lodo_verified:
        cmd.append("--lodo-degradation-verified")
    if args.receipt_out is not None:
        cmd.extend(["--receipt-out", str(args.receipt_out)])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    sys.stdout.write(proc.stdout)
    if proc.stderr:
        sys.stderr.write(proc.stderr)

    # Clean up remaining non-weight config files inside ephemeral candidate slot directory
    if cand_dir.is_dir():
        shutil.rmtree(cand_dir, ignore_errors=True)

    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
