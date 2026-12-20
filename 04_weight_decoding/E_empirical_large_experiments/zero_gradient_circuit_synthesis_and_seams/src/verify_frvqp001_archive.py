"""Deterministic FRVQP001 model-level archive verifier and tensor-digest binder.

Binds a physical FRVQP001 binary archive (via promoted pack_frvqp001_archive and
unpack_frvqp001_archive in weight_decoding.fisher_rvq_circuit_coder) to:
  1. Exact archive byte length and SHA-256 digest,
  2. Exact per-tensor decoded bfloat16 SHA-256 manifest and aggregate model digest,
  3. Exact 1e-6 fp32 stream and decoded bfloat16 relative L2 distortion against
     unquantized continuous target matrices.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from weight_decoding.fisher_rvq_circuit_coder import (
    pack_frvqp001_archive,
    unpack_frvqp001_archive,
)

from src.stage2_evaluate import tensor_sha256


def compute_state_dict_bf16_manifest(
    state_dict: dict[str, Tensor],
) -> tuple[dict[str, str], str]:
    """Compute per-tensor raw-byte SHA-256 map and sorted aggregate SHA-256 digest."""
    per_tensor = {
        name: tensor_sha256(state_dict[name].to(dtype=torch.bfloat16).contiguous())
        for name in sorted(state_dict.keys())
    }
    aggregate_sha = hashlib.sha256(
        json.dumps(per_tensor, sort_keys=True).encode("ascii")
    ).hexdigest()
    return per_tensor, aggregate_sha


def verify_frvqp001_archive_bytes(
    archive_bytes: bytes,
    *,
    unquantized_2d_targets: dict[str, Tensor] | None = None,
    expected_archive_sha256: str | None = None,
    expected_bf16_aggregate_sha256: str | None = None,
    expected_bf16_rel_l2: float | None = None,
    expected_fp32_rel_l2: float | None = None,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Unpack an FRVQP001 archive and verify exact SHA-256 and 1e-6 L2 bindings."""
    archive_sha = hashlib.sha256(archive_bytes).hexdigest()
    if expected_archive_sha256 is not None and archive_sha != expected_archive_sha256:
        raise ValueError(
            f"FRVQP001 archive SHA-256 mismatch: {archive_sha} != {expected_archive_sha256}"
        )

    decoded_bf16 = unpack_frvqp001_archive(archive_bytes, dtype=torch.bfloat16)
    decoded_fp32 = unpack_frvqp001_archive(archive_bytes, dtype=torch.float32)
    per_tensor_sha, agg_sha = compute_state_dict_bf16_manifest(decoded_bf16)

    if (
        expected_bf16_aggregate_sha256 is not None
        and agg_sha != expected_bf16_aggregate_sha256
    ):
        raise ValueError(
            f"Decoded bf16 manifest SHA-256 mismatch: {agg_sha} != {expected_bf16_aggregate_sha256}"
        )

    result: dict[str, Any] = {
        "archive_sha256": archive_sha,
        "archive_total_bytes": len(archive_bytes),
        "num_tensors": len(decoded_bf16),
        "decoded_bf16_aggregate_tensor_manifest_sha256": agg_sha,
        "decoded_bf16_tensor_sha256": per_tensor_sha,
    }

    if unquantized_2d_targets is not None:
        sq_err_fp32 = 0.0
        sq_tgt_fp32 = 0.0
        sq_err_bf16 = 0.0
        sq_tgt_bf16 = 0.0
        for name in sorted(unquantized_2d_targets.keys()):
            raw_t = unquantized_2d_targets[name]
            t_fp64 = raw_t.double()
            d_fp64 = decoded_fp32[name].double()
            sq_err_fp32 += float((d_fp64 - t_fp64).square().sum().item())
            sq_tgt_fp32 += float(t_fp64.square().sum().item())

            u_bf16 = raw_t.to(dtype=torch.bfloat16).double()
            d_bf16 = decoded_bf16[name].double()
            sq_err_bf16 += float((d_bf16 - u_bf16).square().sum().item())
            sq_tgt_bf16 += float(u_bf16.square().sum().item())

        fp32_rel_l2 = round(math.sqrt(sq_err_fp32 / max(sq_tgt_fp32, 1e-24)), 6)
        bf16_rel_l2 = round(math.sqrt(sq_err_bf16 / max(sq_tgt_bf16, 1e-24)), 6)
        bf16_abs_l2 = round(math.sqrt(sq_err_bf16), 6)

        if expected_fp32_rel_l2 is not None and not math.isclose(
            fp32_rel_l2, expected_fp32_rel_l2, abs_tol=tol
        ):
            raise ValueError(
                f"FP32 relative L2 mismatch: {fp32_rel_l2} != {expected_fp32_rel_l2}"
            )
        if expected_bf16_rel_l2 is not None and not math.isclose(
            bf16_rel_l2, expected_bf16_rel_l2, abs_tol=tol
        ):
            raise ValueError(
                f"BF16 relative L2 mismatch: {bf16_rel_l2} != {expected_bf16_rel_l2}"
            )

        result["fp32_relative_l2_distortion"] = fp32_rel_l2
        result["bf16_decoded_vs_unquantized_relative_l2_error"] = bf16_rel_l2
        result["bf16_decoded_vs_unquantized_abs_l2_error"] = bf16_abs_l2

    return result


def verify_study_vq_receipt_binding(study_root: Path) -> dict[str, Any]:
    """Verify Study 51 vq_bitstream_receipt.json exact L2 and bf16 manifest bindings."""
    vq = json.loads(
        (
            study_root / "evidence/stage2_confirmatory/vq_bitstream_receipt.json"
        ).read_text(encoding="utf-8")
    )
    fisher_model = json.loads(
        (
            study_root
            / "evidence/stage2_confirmatory/models/fisher_rvq_6bit_resynthesis.json"
        ).read_text(encoding="utf-8")
    )
    matrices = vq["matrix_receipts"]
    sum_sq_err = sum(float(m["frob_norm_error"]) ** 2 for m in matrices)
    sum_sq_tgt = sum(float(m["frob_norm_target"]) ** 2 for m in matrices)
    recomputed_fp32_rel = round(math.sqrt(sum_sq_err / sum_sq_tgt), 6)
    recorded_fp32_rel = float(vq["fp32_stream_global_relative_l2_distortion"])
    if not math.isclose(recomputed_fp32_rel, recorded_fp32_rel, abs_tol=1e-6):
        raise ValueError(
            f"Recorded fp32 L2 {recorded_fp32_rel} != recomputed {recomputed_fp32_rel}"
        )

    tensor_digests = vq["decoded_bf16_tensor_sha256"]
    agg_sha = hashlib.sha256(
        json.dumps(tensor_digests, sort_keys=True).encode("ascii")
    ).hexdigest()
    expected_model_sha = str(
        fisher_model["checkpoint_manifest"]["aggregate_tensor_manifest_sha256"]
    )
    if (
        agg_sha != expected_model_sha
        or vq.get("decoded_bf16_aggregate_tensor_manifest_sha256") != expected_model_sha
    ):
        raise ValueError(
            f"Decoded bf16 aggregate SHA {agg_sha} != Stage-2 model {expected_model_sha}"
        )

    return {
        "archive_sha256": vq["archive_sha256"],
        "promoted_pack_frvqp001_archive_sha256": vq.get(
            "promoted_pack_frvqp001_archive_sha256"
        ),
        "archive_total_bytes": vq["archive_total_bytes"],
        "decoded_bf16_aggregate_tensor_manifest_sha256": agg_sha,
        "fp32_stream_global_relative_l2_distortion": recomputed_fp32_rel,
        "bf16_decoded_vs_unquantized_relative_l2_error": vq[
            "bf16_decoded_vs_unquantized_relative_l2_error"
        ],
        "verified_tensor_count": len(tensor_digests),
    }


def run_deterministic_self_test() -> dict[str, Any]:
    """Run a deterministic pack -> unpack -> SHA-256 + 1e-6 L2 verification check."""
    gen = torch.Generator(device="cpu").manual_seed(20261220)
    state_dict: dict[str, Tensor] = {
        "model.embed_tokens.weight": torch.randn((48, 32), generator=gen),
        "model.layers.0.self_attn.q_proj.weight": torch.randn((32, 32), generator=gen),
        "model.layers.0.input_layernorm.weight": torch.ones((32,), dtype=torch.float32),
        "model.norm.weight": torch.full((32,), 0.8, dtype=torch.float32),
    }
    archive_a, rec_a = pack_frvqp001_archive(
        state_dict,
        subvec_dim=2,
        num_centroids=16,
        num_stages=2,
        num_subspaces=4,
        n_iters=6,
        base_seed=900,
    )
    archive_b, rec_b = pack_frvqp001_archive(
        state_dict,
        subvec_dim=2,
        num_centroids=16,
        num_stages=2,
        num_subspaces=4,
        n_iters=6,
        base_seed=900,
    )
    if archive_a != archive_b or rec_a.archive_sha256 != rec_b.archive_sha256:
        raise RuntimeError("Non-deterministic FRVQP001 archive serialization")

    targets_2d = {k: v for k, v in state_dict.items() if v.ndim == 2}
    first = verify_frvqp001_archive_bytes(
        archive_a,
        unquantized_2d_targets=targets_2d,
        expected_archive_sha256=rec_a.archive_sha256,
        expected_fp32_rel_l2=round(rec_a.fp32_stream_global_relative_l2_distortion, 6),
    )
    second = verify_frvqp001_archive_bytes(
        archive_b,
        unquantized_2d_targets=targets_2d,
        expected_archive_sha256=rec_a.archive_sha256,
        expected_bf16_aggregate_sha256=first[
            "decoded_bf16_aggregate_tensor_manifest_sha256"
        ],
        expected_bf16_rel_l2=first["bf16_decoded_vs_unquantized_relative_l2_error"],
        expected_fp32_rel_l2=first["fp32_relative_l2_distortion"],
    )
    return {
        "archive_sha256": second["archive_sha256"],
        "archive_total_bytes": second["archive_total_bytes"],
        "decoded_bf16_aggregate_tensor_manifest_sha256": second[
            "decoded_bf16_aggregate_tensor_manifest_sha256"
        ],
        "fp32_relative_l2_distortion": second["fp32_relative_l2_distortion"],
        "bf16_decoded_vs_unquantized_relative_l2_error": second[
            "bf16_decoded_vs_unquantized_relative_l2_error"
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify FRVQP001 archive SHA-256, per-tensor bf16 digests, and 1e-6 L2 distortion."
    )
    parser.add_argument(
        "--study-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument("--archive-path", type=Path, default=None)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    out: dict[str, Any] = {}
    if args.self_test:
        out["self_test"] = run_deterministic_self_test()
    if args.archive_path is not None:
        vq = json.loads(
            (
                args.study_root
                / "evidence/stage2_confirmatory/vq_bitstream_receipt.json"
            ).read_text(encoding="utf-8")
        )
        out["archive_verification"] = verify_frvqp001_archive_bytes(
            args.archive_path.read_bytes(),
            expected_archive_sha256=str(vq["archive_sha256"]),
            expected_bf16_aggregate_sha256=str(
                vq["decoded_bf16_aggregate_tensor_manifest_sha256"]
            ),
        )
    out["study_receipt_binding"] = verify_study_vq_receipt_binding(args.study_root)
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
