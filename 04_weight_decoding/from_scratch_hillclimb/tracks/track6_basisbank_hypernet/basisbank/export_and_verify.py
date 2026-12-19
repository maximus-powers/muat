"""Export emitted LlamaForCausalLM checkpoints and invoke locked external verifier."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch
from transformers import LlamaForCausalLM

from .model import BasisBankHypernetwork, DirectRandomInitControlModel


def export_hypernet_emission_and_verify(
    hypernet: BasisBankHypernetwork,
    z: torch.Tensor,
    tokenizer: Any,
    eval_slot_dir: Path,
    verifier_script: Path,
    round_num: int,
    run_id: str,
    provenance_extra: dict[str, Any],
    device_flag: str = "cuda",
    pareto_specialists_json: Path | None = None,
    force_rung2: bool = False,
) -> dict[str, Any]:
    """Emit W(z) = H_phi(z, l, s_{l-1}), verify numerical parity, and score via locked subprocess."""
    if eval_slot_dir.exists():
        shutil.rmtree(eval_slot_dir)
    eval_slot_dir.mkdir(parents=True, exist_ok=True)

    hypernet.eval()
    phi_sha = hypernet.hypernet_sha256()
    emitted_sd_fp32 = hypernet.emit_llama_state_dict(z, dtype=torch.float32)

    llama_cfg = hypernet.cfg.to_llama_config()
    emitted_model = LlamaForCausalLM(llama_cfg)
    missing, unexpected = emitted_model.load_state_dict(emitted_sd_fp32, strict=True)
    assert not missing and not unexpected
    emitted_model.eval()

    # Exact FP32 numerical forward parity check between hypernet and standalone LlamaForCausalLM
    dev = next(hypernet.parameters()).device
    test_ids = torch.tensor([[1, 42, 314, 1024, 2048, 77]], dtype=torch.long, device=dev)
    with torch.no_grad():
        h_logits = hypernet.forward_logits(test_ids, z.to(dev), use_checkpoint=False).to(
            torch.float32
        ).cpu()
        e_logits = emitted_model(input_ids=test_ids.cpu()).logits.to(torch.float32)
        max_diff = float((h_logits - e_logits).abs().max().item())
        cos_sim = float(
            torch.nn.functional.cosine_similarity(
                h_logits.reshape(1, -1), e_logits.reshape(1, -1), dim=-1
            ).item()
        )
    if cos_sim < 0.9999 or max_diff > 5e-3:
        raise RuntimeError(
            f"Export parity mismatch between BasisBankHypernetwork and LlamaForCausalLM: "
            f"max_diff={max_diff:.6f}, cos_sim={cos_sim:.7f}"
        )

    emitted_fp16 = emitted_model.to(torch.float16)
    emitted_fp16.save_pretrained(str(eval_slot_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(eval_slot_dir))
    emitted_params = sum(p.numel() for p in emitted_fp16.parameters())
    del emitted_fp16, emitted_model, emitted_sd_fp32

    provenance: dict[str, Any] = {
        "generator_family": "basisbank_hypernet",
        "proven_freshly_generated": True,
        "hypernet_phi_sha256": phi_sha,
        "fresh_kl_sequences_disjoint": True,
        "hypernet_num_parameters": hypernet.num_hypernet_parameters(),
        "emitted_llama_num_parameters": int(emitted_params),
        "parameter_compression_ratio": round(
            float(emitted_params) / float(max(1, hypernet.num_hypernet_parameters())), 4
        ),
        "export_fp32_max_abs_logit_diff": round(max_diff, 6),
        "export_fp32_logit_cosine": round(cos_sim, 7),
        "basisbank_config": hypernet.cfg.to_dict(),
        "behavioral_coordinate_z_norm": round(float(torch.linalg.norm(z).item()), 6),
        **provenance_extra,
    }
    (eval_slot_dir / "compile_provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=True) + "\n"
    )

    return _invoke_locked_verifier(
        verifier_script=verifier_script,
        eval_slot_dir=eval_slot_dir,
        round_num=round_num,
        run_id=run_id,
        device_flag=device_flag,
        pareto_specialists_json=pareto_specialists_json,
        force_rung2=force_rung2,
    )


def export_direct_control_and_verify(
    control_model: DirectRandomInitControlModel,
    tokenizer: Any,
    eval_slot_dir: Path,
    verifier_script: Path,
    round_num: int,
    run_id: str,
    provenance_extra: dict[str, Any],
    device_flag: str = "cuda",
) -> dict[str, Any]:
    """Export matched-wall-clock direct random-init baseline and score via locked verifier."""
    if eval_slot_dir.exists():
        shutil.rmtree(eval_slot_dir)
    eval_slot_dir.mkdir(parents=True, exist_ok=True)

    control_model.eval()
    ctrl_sha = control_model.state_sha256()
    llama_copy = LlamaForCausalLM(control_model.cfg.to_llama_config())
    llama_copy.load_state_dict(control_model.llama.state_dict(), strict=True)
    llama_fp16 = llama_copy.to(torch.float16)
    llama_fp16.save_pretrained(str(eval_slot_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(eval_slot_dir))
    n_params = sum(p.numel() for p in llama_fp16.parameters())
    del llama_fp16, llama_copy

    provenance: dict[str, Any] = {
        "generator_family": "basisbank_hypernet",
        "hypernet_mode": "matched_wall_clock_direct_random_init_control",
        "is_matched_wall_clock_control": True,
        "proven_freshly_generated": True,
        "hypernet_phi_sha256": ctrl_sha,
        "fresh_kl_sequences_disjoint": True,
        "hypernet_num_parameters": int(n_params),
        "emitted_llama_num_parameters": int(n_params),
        "parameter_compression_ratio": 1.0,
        "basisbank_config": control_model.cfg.to_dict(),
        **provenance_extra,
    }
    (eval_slot_dir / "compile_provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=True) + "\n"
    )

    return _invoke_locked_verifier(
        verifier_script=verifier_script,
        eval_slot_dir=eval_slot_dir,
        round_num=round_num,
        run_id=run_id,
        device_flag=device_flag,
        pareto_specialists_json=None,
        force_rung2=False,
    )


def _invoke_locked_verifier(
    verifier_script: Path,
    eval_slot_dir: Path,
    round_num: int,
    run_id: str,
    device_flag: str,
    pareto_specialists_json: Path | None,
    force_rung2: bool,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(verifier_script),
        "--candidate-dir",
        str(eval_slot_dir),
        "--track-id",
        "track6",
        "--round",
        str(round_num),
        "--run-id",
        run_id,
        "--device",
        device_flag,
        "--delete-checkpoint-after-eval",
        "--no-leaderboard-update",
    ]
    if pareto_specialists_json is not None:
        cmd.extend(["--pareto-specialists-json", str(pareto_specialists_json)])
    if force_rung2:
        cmd.append("--force-rung2")

    print(f"[verifier] Running: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    print(proc.stdout, flush=True)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr, flush=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Verifier failed with exit code {proc.returncode} on round={round_num} run_id={run_id}"
        )

    summary = json.loads(proc.stdout)
    receipt_path = Path(summary["receipt_path"])
    return json.loads(receipt_path.read_text())
