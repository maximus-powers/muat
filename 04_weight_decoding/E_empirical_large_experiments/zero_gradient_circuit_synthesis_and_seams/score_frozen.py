"""Standard-library offline verifier for Study 51 (zero_gradient_circuit_synthesis_and_seams).

Authenticates the 122-file weight-decoding 1.2.0 package digest, SHA256SUMS across
Stage-1 exploratory records and Stage-2 confirmatory receipts, rectangular Stiefel
Procrustes and transported-operator invariants, physical packed 6-bit Fisher-RVQ
bitstream byte accounting, and exact item-level McNemar/Holm and WikiText-2
document-level perplexity statistics without network access, Git metadata, or weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
STUDY_ID = "zero_gradient_circuit_synthesis_and_seams"
SOURCE_DIGEST = "c9af80523b0f86e60d0eb3ce5ab67da2f8a70873121ea7984e0065410d8f6cd3"
EXPECTED_PACKAGE_FILES = 122
INITIAL_PREREGISTRATION_SHA256 = (
    "81a196808daaa2e94b4b3482f8fecdca00060ecb083fa2741fb1c0135a4a73c0"
)
EXPECTED_FRVQP001_ARCHIVE_SHA256 = (
    "60500598630220aa6cdb69028dfaa20989cf9b2d7517b4f232d566b8f87108e0"
)
EXPECTED_PROMOTED_FRVQP001_ARCHIVE_SHA256 = (
    "4a47de3465a08e8619a81947e8b944c0a07feeb9466c853cd8fa1a206394767f"
)
EXPECTED_FRVQP001_BF16_REL_L2 = 0.06009
EXPECTED_FRVQP001_BF16_ABS_L2 = 95.011641
EXPECTED_FRVQP001_BF16_EXACT_FP64_REL_L2 = 0.060108
EXPECTED_FRVQP001_BF16_EXACT_FP64_ABS_L2 = 95.036298
WIKITEXT_OVERLAP_SIGNATURES: tuple[tuple[int, int, int], ...] = (
    (1, 24540, 4751),
    (2, 12300, 2434),
)

IGNORED_NAMES = frozenset(
    {
        ".work",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".git",
    }
)

EXPECTED_MODELS: tuple[str, ...] = (
    "arch_matched_random_init",
    "basisbank_hypernetwork",
    "basisbank_matched_random_init_180s",
    "disjoint_circuit_council",
    "fisher_rvq_6bit_resynthesis",
    "fisher_rvq_unquantized_target",
    "mamba_130m_ssm_reference",
    "mamba_370m_ssm_reference",
    "matched_random_init_sgd_240s",
    "nonlinear_silu_seams",
    "oracle_unscrambled_single_donor",
    "progressive_block_booster",
    "scrambled_naive_donor_average",
    "ssm_to_transformer_functional_kl_240s",
    "ssm_to_transformer_zero_sgd",
)

COMPILED_CANDIDATES: frozenset[str] = frozenset(
    {
        "basisbank_hypernetwork",
        "disjoint_circuit_council",
        "fisher_rvq_6bit_resynthesis",
        "nonlinear_silu_seams",
        "progressive_block_booster",
        "ssm_to_transformer_functional_kl_240s",
        "ssm_to_transformer_zero_sgd",
    }
)

MAMBA_VOCAB_MODELS: frozenset[str] = frozenset(
    {
        "mamba_130m_ssm_reference",
        "mamba_370m_ssm_reference",
        "matched_random_init_sgd_240s",
        "ssm_to_transformer_functional_kl_240s",
        "ssm_to_transformer_zero_sgd",
    }
)

TASK_LENGTHS: dict[str, int] = {
    "arc_challenge": 1172,
    "arc_easy": 2376,
    "piqa": 1838,
    "hellaswag": 10042,
    "variable_offset_induction_256": 256,
    "open_ended_non_degenerate_64": 64,
}


def offline(event: str, _args: tuple[Any, ...]) -> None:
    """Block network and subprocess activity during offline verification."""
    blocked_prefixes = (
        "socket.",
        "urllib.",
        "http.",
        "ftplib.",
        "smtplib.",
        "subprocess.",
    )
    if event.startswith(blocked_prefixes) or event in ("os.system", "os.popen"):
        raise RuntimeError(f"Offline verification blocked event: {event}")


def need(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def canonical_no_nl(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def parse_json(path: Path) -> dict[str, Any]:
    def unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj = dict(pairs)
        need(len(obj) == len(pairs), f"duplicate JSON keys in {path.name}")
        return obj

    loaded = json.loads(path.read_bytes(), object_pairs_hook=unique_pairs)
    need(isinstance(loaded, dict), f"expected JSON object in {path.name}")
    return dict(loaded)


def inventory(root: Path) -> dict[str, str]:
    found: dict[str, str] = {}

    def walk(directory: Path) -> None:
        for entry in sorted(directory.iterdir()):
            if entry.name in IGNORED_NAMES or entry.suffix == ".pyc":
                continue
            need(not entry.is_symlink(), f"linked file: {entry}")
            rel = entry.relative_to(root).as_posix()
            if rel == "SHA256SUMS":
                continue
            if entry.is_dir():
                walk(entry)
            else:
                found[rel] = sha256_bytes(entry.read_bytes())

    walk(root)
    return found


def verify_sha256sums(root: Path) -> int:
    sums_path = root / "SHA256SUMS"
    need(sums_path.is_file() and not sums_path.is_symlink(), "missing SHA256SUMS")
    recorded: dict[str, str] = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        need(len(line) > 66 and line[64:66] == "  ", "malformed SHA256SUMS line")
        pin, rel = line[:64], line[66:]
        need(rel not in recorded, f"duplicate SHA256SUMS entry: {rel}")
        recorded[rel] = pin
    actual = inventory(root)
    need(actual == recorded, "SHA256SUMS inventory mismatch")
    return len(recorded)


def verify_packages(root: Path, repo: Path | None = None) -> None:
    spec = parse_json(root / "packages.json")
    files = spec.get("files")
    need(
        isinstance(files, dict) and len(files) == EXPECTED_PACKAGE_FILES,
        "package file count",
    )
    need(
        spec.get("digest") == SOURCE_DIGEST == sha256_bytes(canonical_no_nl(files)),
        "package identity",
    )
    need(
        spec.get("versions")
        == {
            "behavioral-fingerprinting": "1.0.0",
            "behavioral-algebra": "1.0.0",
            "weight-decoding": "1.2.0",
        },
        "package versions",
    )
    if repo is not None:
        actual = {
            p.relative_to(repo).as_posix(): sha256_bytes(p.read_bytes())
            for p in sorted(repo.glob("0*/[a-z]*-*/src/**/*.py"))
        }
        need(files == actual, "package tree mismatch")


def verify_stage1_ledger(root: Path) -> int:
    ledger_dir = root / "evidence/stage1_exploratory_ledger"
    manifest = parse_json(ledger_dir / "stage1_exploratory_manifest.json")
    need(
        manifest.get("stage") == "stage1_open_development_diagnostic",
        "Stage-1 manifest stage label",
    )
    records = manifest.get("records")
    if not isinstance(records, list):
        raise TypeError("Stage-1 record list missing")
    need(
        len(records) == 48 and manifest.get("total_archived_records") == 48,
        "Stage-1 record count",
    )
    seen_files: set[str] = set()
    for row in records:
        fname = str(row["archived_file"])
        need(fname not in seen_files, f"duplicate Stage-1 file: {fname}")
        seen_files.add(fname)
        fpath = ledger_dir / fname
        raw = fpath.read_bytes()
        need(
            sha256_bytes(raw) == row["archived_sanitized_sha256"],
            f"Stage-1 digest mismatch: {fname}",
        )
        doc = parse_json(fpath)
        need(
            doc.get("stage") == "stage1_open_development_diagnostic",
            f"Stage-1 record stage label: {fname}",
        )
        orig_sha = str(row["original_raw_receipt_sha256"])
        need(
            len(orig_sha) == 64
            and all(c in "0123456789abcdef" for c in orig_sha)
            and doc.get("original_raw_receipt_sha256") == orig_sha,
            f"Stage-1 raw receipt digest binding: {fname}",
        )
    return len(records)


def verify_vq_bitstream(root: Path) -> dict[str, Any]:
    vq = parse_json(root / "evidence/stage2_confirmatory/vq_bitstream_receipt.json")
    fisher_rec = parse_json(
        root / "evidence/stage2_confirmatory/models/fisher_rvq_6bit_resynthesis.json"
    )
    unquant_rec = parse_json(
        root / "evidence/stage2_confirmatory/models/fisher_rvq_unquantized_target.json"
    )
    need(
        vq.get("model_id") == "fisher_rvq_6bit_resynthesis"
        and vq.get("paired_unquantized_control") == "fisher_rvq_unquantized_target"
        and vq.get("round_trip_verified_from_disk_bytes") is True
        and vq.get("archive_format") == "FRVQP001"
        and vq.get("archive_sha256") == EXPECTED_FRVQP001_ARCHIVE_SHA256
        and vq.get("promoted_pack_frvqp001_archive_sha256")
        == EXPECTED_PROMOTED_FRVQP001_ARCHIVE_SHA256,
        "VQ header and archive SHA-256 identity",
    )
    total_bytes = int(vq["archive_total_bytes"])
    total_params = int(vq["total_model_parameters"])
    q2d_params = int(vq["total_2d_quantized_parameters"])
    norm1d_params = int(vq["total_1d_rmsnorm_parameters"])
    need(total_bytes == 93690688, "VQ archive total bytes")
    need(
        total_params == 123879040
        and q2d_params == 123863040
        and norm1d_params == 16000
        and q2d_params + norm1d_params == total_params,
        "VQ parameter accounting",
    )
    matrices = vq.get("matrix_receipts")
    if not isinstance(matrices, list):
        raise TypeError("VQ matrix_receipts list missing")
    need(
        len(matrices) == int(vq["num_2d_matrices"]) == 86,
        "VQ 2D matrix count",
    )
    idx_bytes = sum(int(m["index_bytes"]) for m in matrices)
    cent_bytes = sum(int(m["centroid_table_bytes"]) for m in matrices)
    scale_bytes = sum(int(m["column_scale_bytes"]) for m in matrices)
    payload_bytes = sum(int(m["total_payload_bytes"]) for m in matrices)
    entries = sum(int(m["total_codebook_entries"]) for m in matrices)
    need(
        idx_bytes == int(vq["quantized_2d_index_bytes"]) == 92897280
        and cent_bytes == int(vq["quantized_2d_centroid_table_bytes"]) == 704512
        and scale_bytes == int(vq["quantized_2d_column_scale_bytes"]) == 48544
        and payload_bytes == int(vq["quantized_2d_payload_bytes"]) == 93653776
        and entries == int(vq["total_codebook_entries"]) == 176128,
        "VQ matrix payload sums",
    )
    full_bpp = round(float(total_bytes * 8) / float(total_params), 6)
    q2d_bpp = round(float(payload_bytes * 8) / float(q2d_params), 6)
    need(
        math.isclose(
            full_bpp, float(vq["full_archive_bits_per_parameter"]), abs_tol=1e-6
        )
        and math.isclose(
            q2d_bpp, float(vq["quantized_2d_bits_per_parameter"]), abs_tol=1e-6
        ),
        "VQ bitrate calculation",
    )

    # Exact 1e-6 fp32 stream and bf16 decoded relative L2 distortion bindings
    sum_sq_err = sum(float(m["frob_norm_error"]) ** 2 for m in matrices)
    sum_sq_tgt = sum(float(m["frob_norm_target"]) ** 2 for m in matrices)
    recomputed_fp32_rel_l2 = round(math.sqrt(sum_sq_err / sum_sq_tgt), 6)
    recorded_fp32_rel_l2 = float(vq["fp32_stream_global_relative_l2_distortion"])
    rel_l2 = float(vq["bf16_decoded_vs_unquantized_relative_l2_error"])
    abs_l2 = float(vq["bf16_decoded_vs_unquantized_abs_l2_error"])
    rel_l2_fp64 = float(vq["bf16_2d_only_pre_calibration_relative_l2_error"])
    abs_l2_fp64 = float(vq["bf16_2d_only_pre_calibration_abs_l2_error"])
    need(
        math.isclose(recomputed_fp32_rel_l2, recorded_fp32_rel_l2, abs_tol=1e-6)
        and math.isclose(rel_l2, EXPECTED_FRVQP001_BF16_REL_L2, abs_tol=1e-6)
        and math.isclose(abs_l2, EXPECTED_FRVQP001_BF16_ABS_L2, abs_tol=1e-5)
        and math.isclose(
            rel_l2_fp64, EXPECTED_FRVQP001_BF16_EXACT_FP64_REL_L2, abs_tol=1e-6
        )
        and math.isclose(
            abs_l2_fp64, EXPECTED_FRVQP001_BF16_EXACT_FP64_ABS_L2, abs_tol=1e-5
        ),
        "VQ exact 1e-6 fp32 and bf16 relative L2 distortion binding",
    )

    # Verify per-tensor decoded bf16 SHA-256 manifest matches fisher_rvq_6bit_resynthesis.json
    tensor_digests = vq.get("decoded_bf16_tensor_sha256")
    need(
        isinstance(tensor_digests, dict) and len(tensor_digests) == 111,
        "VQ decoded bf16 per-tensor SHA-256 manifest count",
    )
    manifest_blob = json.dumps(tensor_digests, sort_keys=True).encode("ascii")
    recomputed_model_digest = sha256_bytes(manifest_blob)
    expected_fisher_digest = str(
        fisher_rec["checkpoint_manifest"]["aggregate_tensor_manifest_sha256"]
    )
    expected_unquant_digest = str(
        unquant_rec["checkpoint_manifest"]["aggregate_tensor_manifest_sha256"]
    )
    need(
        recomputed_model_digest
        == vq.get("decoded_bf16_aggregate_tensor_manifest_sha256")
        == expected_fisher_digest
        and vq.get("unquantized_target_bf16_aggregate_tensor_manifest_sha256")
        == expected_unquant_digest,
        "VQ decoded bf16 tensor manifest SHA-256 binding",
    )
    return {
        "archive_format": vq["archive_format"],
        "archive_sha256": vq["archive_sha256"],
        "promoted_pack_frvqp001_archive_sha256": vq[
            "promoted_pack_frvqp001_archive_sha256"
        ],
        "archive_total_bytes": total_bytes,
        "full_archive_bits_per_parameter": full_bpp,
        "total_codebook_entries": entries,
        "fp32_relative_l2_error": recomputed_fp32_rel_l2,
        "bf16_relative_l2_error": rel_l2,
        "bf16_2d_pre_calibration_fp64_relative_l2_error": rel_l2_fp64,
        "decoded_bf16_manifest_sha256": recomputed_model_digest,
    }


def _check_all_procrustes_identities(node: Any, context: str) -> int:
    checked = 0
    if isinstance(node, dict):
        if "uncentered_s_rect" in node and node.get("status") == "OK":
            for pref in ("uncentered", "centered"):
                s_val = node.get(f"{pref}_s_rect")
                cov_val = node.get(f"{pref}_energy_coverage")
                proj_val = node.get(f"{pref}_projected_s_rect")
                if s_val is None or cov_val is None or proj_val is None:
                    raise ValueError(f"missing Procrustes triplet fields in {context}")
                s_f = float(s_val)
                cov_f = float(cov_val)
                proj_f = float(proj_val)
                need(
                    0.0 <= s_f <= 1.000001
                    and 0.0 <= cov_f <= 1.000001
                    and 0.0 <= proj_f <= 1.000001
                    and abs(s_f - proj_f * math.sqrt(cov_f)) <= 1e-5,
                    f"Procrustes identity |s_rect - s_proj*sqrt(cov)| > 1e-5 in {context}.{pref}",
                )
                checked += 1
        for k, v in node.items():
            checked += _check_all_procrustes_identities(v, f"{context}.{k}")
    elif isinstance(node, list):
        for idx, v in enumerate(node):
            checked += _check_all_procrustes_identities(v, f"{context}[{idx}]")
    return checked


def verify_anticloning_audits(root: Path) -> dict[str, Any]:
    ac_dir = root / "evidence/stage2_confirmatory/anticloning"
    summaries: dict[str, Any] = {}
    total_procrustes_identities = 0
    for mid in EXPECTED_MODELS:
        ac = parse_json(ac_dir / f"{mid}.json")
        need(ac.get("model_id") == mid, f"anti-cloning model_id: {mid}")
        total_procrustes_identities += _check_all_procrustes_identities(ac, mid)
        scr = ac["vs_scrambled_smollm_donors"]["summary_maxima"]
        ora = ac["vs_oracle_unscrambled_smollm_donors"]["summary_maxima"]
        if mid in MAMBA_VOCAB_MODELS:
            need(
                scr["status"] == "UNVERIFIABLE"
                and ora["status"] == "UNVERIFIABLE"
                and int(ac["vocab_size"]) == 50280,
                f"Mamba vocab unverifiable contract: {mid}",
            )
            mamba_ref = ac["vs_mamba_ssm_teacher"]
            need(
                mamba_ref["embed_tokens_procrustes"]["status"] == "OK",
                f"Mamba teacher reference audit: {mid}",
            )
            summaries[mid] = {
                "status_vs_smollm": "UNVERIFIABLE",
                "vs_mamba_embed_s_rect": mamba_ref["embed_tokens_procrustes"][
                    "uncentered_s_rect"
                ],
            }
        else:
            need(
                scr["status"] == "OK"
                and ora["status"] == "OK"
                and int(ac["vocab_size"]) == 49152,
                f"SmolLM vocab Procrustes status: {mid}",
            )
            e_scr = float(scr["max_embed_full_uncentered_s_rect"])
            e_ora = float(ora["max_embed_full_uncentered_s_rect"])
            c_scr = float(scr["max_embed_full_centered_s_rect"])
            c_ora = float(ora["max_embed_full_centered_s_rect"])
            need(
                0.0 <= e_scr <= 1.000001
                and 0.0 <= c_scr <= 1.000001
                and abs(e_scr - e_ora) <= 1e-4
                and abs(c_scr - c_ora) <= 1e-4,
                f"right-O(576) Procrustes invariance: {mid}",
            )
            summaries[mid] = {
                "embed_full_uncentered_s_rect": e_scr,
                "embed_full_centered_s_rect": c_scr,
                "embed_semantic_576_uncentered_s_rect": ora[
                    "max_embed_semantic_576_uncentered_s_rect"
                ],
                "max_ov_transported_oracle_cosine": ora[
                    "max_layer_ov_transported_projected_cosine"
                ],
            }

    need(
        total_procrustes_identities >= 2800,
        f"expected >= 2800 verified Procrustes identities, got {total_procrustes_identities}",
    )
    seams = summaries["nonlinear_silu_seams"]
    need(
        float(seams["embed_full_uncentered_s_rect"]) < 0.76
        and float(seams["embed_semantic_576_uncentered_s_rect"]) > 0.88,
        "nonlinear_silu_seams full-width vs semantic-576 audit honesty",
    )
    oracle_self = summaries["oracle_unscrambled_single_donor"]
    need(
        math.isclose(
            float(oracle_self["embed_full_uncentered_s_rect"]), 1.0, abs_tol=1e-5
        )
        and math.isclose(
            float(oracle_self["max_ov_transported_oracle_cosine"]), 1.0, abs_tol=1e-5
        ),
        "oracle self-match calibration",
    )
    return summaries


def exact_binom_two_sided_half(k: int, n: int) -> float:
    """Exact two-sided binomial p-value under H0: p = 0.5 using pure integer arithmetic."""
    if n == 0:
        return 1.0
    k_lo = min(k, n - k)
    if 2 * k_lo == n:
        return 1.0
    tail_num = sum(math.comb(n, j) for j in range(k_lo + 1))
    denom = 1 << n
    return min(1.0, 2.0 * (tail_num / denom))


def holm_adjust(raw_p: dict[str, float]) -> dict[str, float]:
    ordered = sorted(raw_p.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(ordered)
    running = 0.0
    out: dict[str, float] = {}
    for idx, (key, val) in enumerate(ordered):
        running = max(running, float(m - idx) * val)
        out[key] = min(1.0, running)
    return out


def verify_exchangeable_induction_and_gsm8k_audit(
    root: Path,
    excluded_gsm8k_models: set[str],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    exch = parse_json(
        root / "evidence/stage2_confirmatory/exchangeable_bigram_induction_receipt.json"
    )
    need(
        exch.get("study_id") == STUDY_ID
        and exch.get("suite_id") == "exchangeable_bigram_induction_256"
        and int(exch["num_prompts"]) == 256
        and int(exch["num_twin_pairs"]) == 128,
        "exchangeable induction suite header",
    )
    sym = exch["symmetry_ceiling_proof"]
    need(
        int(sym["first_prior_b_hits"]) == 128
        and int(sym["last_prior_b_hits"]) == 128
        and int(sym["max_b_nearest_token_idx_hits"]) == 128
        and int(sym["max_b_nearest_body_word_idx_hits"]) == 128
        and int(sym["best_constant_choice_hits"]) <= 128
        and int(sym["max_rule_hits"]) == 128
        and math.isclose(float(sym["max_rule_accuracy"]), 0.5, abs_tol=1e-6)
        and sym.get("ceiling_at_most_half_verified") is True,
        "exchangeable B-only 50% symmetry ceiling proof",
    )
    for arr_key in (
        "b_nearest_token_idx_hits_tie_early",
        "b_nearest_token_idx_hits_tie_late",
        "b_nearest_body_word_idx_hits_tie_early",
        "b_nearest_body_word_idx_hits_tie_late",
    ):
        arr = exch[arr_key]
        need(
            isinstance(arr, list)
            and len(arr) >= 65
            and all(int(v) <= 128 for v in arr),
            f"exchangeable positional ceiling vector {arr_key}",
        )

    legacy_sc = exch["legacy_confounded_suite_positional_shortcut_disclosure"]
    need(
        int(legacy_sc["b_nearest_body_index_24_hits"]) == 247
        and math.isclose(
            float(legacy_sc["b_nearest_body_index_24_accuracy"]), 0.964844, abs_tol=1e-6
        ),
        "legacy confounded induction index-24 shortcut disclosure",
    )

    items = exch["items"]
    need(isinstance(items, list) and len(items) == 256, "exchangeable item count")
    for k in range(128):
        ev = items[2 * k]
        od = items[2 * k + 1]
        need(
            int(ev["pair_id"]) == int(od["pair_id"]) == k
            and ev["twin_role"] == "target_early_foil_late"
            and od["twin_role"] == "foil_early_target_late"
            and int(ev["tok_early_b"]) == int(od["tok_early_b"])
            and int(ev["tok_late_b"]) == int(od["tok_late_b"])
            and ev["a_word"] == od["a_word"]
            and ev["b_word"] == od["b_word"]
            and ev["target_word"] == od["target_word"]
            and ev["b_foil_word"] == od["b_foil_word"]
            and ev["target_word"] != ev["b_foil_word"],
            f"twin-swap structural exchangeability pair {k}",
        )

    exch_models = exch["models"]
    need(
        isinstance(exch_models, dict) and tuple(sorted(exch_models)) == EXPECTED_MODELS,
        "exchangeable induction model roster",
    )
    prompts_sha = str(exch["suite_prompts_sha256"])
    for mid, m_entry in exch_models.items():
        bv = str(m_entry["target_hit_bitstring"])
        fbv = str(m_entry["b_foil_capture_bitstring"])
        need(
            m_entry.get("suite_prompts_sha256") == prompts_sha
            and len(bv) == 256
            and len(fbv) == 256
            and set(bv) <= {"0", "1"}
            and set(fbv) <= {"0", "1"},
            f"exchangeable bitvector shape {mid}",
        )
        ones = bv.count("1")
        f_ones = fbv.count("1")
        both_pairs = sum(
            1 for k in range(128) if bv[2 * k] == "1" and bv[2 * k + 1] == "1"
        )
        need(
            int(m_entry["correct"]) == ones
            and math.isclose(
                float(m_entry["rate"]), round(ones / 256.0, 6), abs_tol=1e-6
            )
            and int(m_entry["b_foil_capture_count"]) == f_ones
            and int(m_entry["both_twins_correct_pairs"]) == both_pairs,
            f"exchangeable popcount and twin consistency {mid}",
        )

    gsm_audit = parse_json(
        root / "evidence/stage2_confirmatory/gsm8k_exclusion_operational_audit.json"
    )
    gsm_models = gsm_audit.get("models")
    if not isinstance(gsm_models, dict):
        raise TypeError("GSM8K operational audit models dictionary missing")
    need(
        gsm_audit.get("study_id") == STUDY_ID
        and int(gsm_audit.get("probe_batch_size", 0)) == 64
        and int(gsm_audit.get("probe_limit_items", 0)) == 64
        and set(gsm_models.keys()) == excluded_gsm8k_models,
        "GSM8K operational exclusion audit model roster",
    )
    gsm_summary: dict[str, Any] = {}
    for mid, grow in sorted(gsm_models.items()):
        proj_sec = float(grow["projected_full_n1319_proportional_sec"])
        batch_sec = float(grow["measured_batch64_wall_clock_sec"])
        mean_toks = float(grow["mean_post_stop_generated_tokens"])
        need(
            int(grow["probe_batch_items"]) == 64
            and batch_sec > 5.0
            and proj_sec > 180.0
            and grow.get("exceeds_180s_preregistered_ceiling") is True,
            f"GSM8K operational >180s ceiling verification: {mid}",
        )
        gsm_summary[mid] = {
            "batch64_sec": batch_sec,
            "projected_n1319_sec": proj_sec,
            "mean_generated_tokens": mean_toks,
            "stop_or_eos_rate": float(grow["stop_sequence_or_eos_hit_rate"]),
        }

    return exch_models, gsm_summary


def verify_stage2_models_and_statistics(root: Path) -> dict[str, Any]:
    init_prereg_path = root / "configs/stage2_preregistration_initial.json"
    need(
        sha256_bytes(init_prereg_path.read_bytes()) == INITIAL_PREREGISTRATION_SHA256,
        "initial dea2dae0 preregistration SHA-256 binding",
    )
    init_prereg = parse_json(init_prereg_path)
    prereg = parse_json(root / "configs/stage2_preregistration.json")
    need(
        prereg.get("initial_preregistration_sha256") == INITIAL_PREREGISTRATION_SHA256
        and isinstance(prereg.get("amendment_history"), list)
        and len(prereg["amendment_history"]) >= 3,
        "preregistration amendment_history binding",
    )

    init_primary_tuples = [
        (str(c["contrast_id"]), str(c["candidate"]), str(c["control"]))
        for c in init_prereg["primary_hypothesis_contrasts"]
    ]
    prereg_primary_tuples = [
        (str(c["contrast_id"]), str(c["candidate"]), str(c["control"]))
        for c in prereg["primary_preregistered_contrasts"]
    ]
    prereg_amended_tuples = [
        (str(c["contrast_id"]), str(c["candidate"]), str(c["control"]))
        for c in prereg["amended_exploratory_contrasts"]
    ]
    need(
        len(init_primary_tuples) == 10
        and init_primary_tuples == prereg_primary_tuples
        and len(prereg_amended_tuples) == 3,
        "1-to-1 primary vs amended preregistration contrast hierarchy",
    )

    models_dir = root / "evidence/stage2_confirmatory/models"
    stats_doc = parse_json(
        root / "evidence/stage2_confirmatory/statistical_summary.json"
    )
    sens_doc = parse_json(
        root / "evidence/stage2_confirmatory/wikitext_60doc_disjoint_sensitivity.json"
    )
    need(
        stats_doc.get("study_id") == STUDY_ID
        and stats_doc.get("evaluated_model_count") == 15
        and tuple(stats_doc.get("evaluated_models", ())) == EXPECTED_MODELS,
        "statistical summary model roster",
    )

    overlap_audit = sens_doc["overlap_audit"]
    need(
        overlap_audit["overlapping_doc_indices"] == [1, 2]
        and int(overlap_audit["disjoint_unseen_doc_count"]) == 60
        and int(overlap_audit["total_62doc_bytes"]) == 1290527
        and int(overlap_audit["overlapping_2doc_bytes"]) == 36840
        and int(overlap_audit["disjoint_60doc_bytes"]) == 1253687,
        "WikiText-2 2/62 overlap byte accounting",
    )

    loaded_models: dict[str, dict[str, Any]] = {}
    scoreboard: dict[str, Any] = {}
    excluded_gsm8k_models: set[str] = set()

    for mid in EXPECTED_MODELS:
        m = parse_json(models_dir / f"{mid}.json")
        need(
            m.get("model_id") == mid
            and m.get("harness", {}).get("lm_eval_version") == "0.4.13",
            f"model receipt harness: {mid}",
        )
        cm = m["checkpoint_manifest"]
        agg_sha = str(cm["aggregate_tensor_manifest_sha256"])
        need(
            len(agg_sha) == 64 and int(cm["exact_parameter_count"]) > 50_000_000,
            f"checkpoint manifest: {mid}",
        )

        bvs = m["item_bitvectors"]
        tasks = m["tasks"]
        for tname, exp_len in TASK_LENGTHS.items():
            bv = str(bvs[tname])
            need(
                len(bv) == exp_len and set(bv) <= {"0", "1"},
                f"bitvector shape {mid}.{tname}",
            )
            ones = bv.count("1")
            stat_block = (
                tasks[tname]["acc_norm_stats"]
                if tname in ("arc_challenge", "arc_easy", "piqa", "hellaswag")
                else tasks[tname]
            )
            need(
                int(stat_block["n"]) == exp_len
                and int(stat_block["correct"]) == ones
                and math.isclose(
                    float(stat_block["rate"]),
                    round(ones / exp_len, 6),
                    abs_tol=1e-6,
                ),
                f"bitvector popcount {mid}.{tname}",
            )

        wt_docs = m["wikitext_documents"]
        lls = [float(x) for x in wt_docs["doc_loglikelihoods"]]
        nbytes = [int(x) for x in wt_docs["doc_bytes"]]
        nwords = [int(x) for x in wt_docs["doc_words"]]
        need(
            len(lls) == len(nbytes) == len(nwords) == int(wt_docs["doc_count"]) == 62,
            f"wikitext doc count: {mid}",
        )
        for exp_idx, exp_b, exp_w in WIKITEXT_OVERLAP_SIGNATURES:
            matched_docs = [
                idx
                for idx, (bv_i, wv_i) in enumerate(zip(nbytes, nwords, strict=True))
                if bv_i == exp_b and wv_i == exp_w
            ]
            need(
                matched_docs == [exp_idx],
                f"programmatic WikiText-2 overlap signature in {mid}",
            )

        byte_nll = -sum(lls) / float(sum(nbytes))
        byte_ppl = math.exp(byte_nll)
        need(
            math.isclose(
                byte_ppl,
                float(tasks["wikitext"]["upstream_byte_perplexity"]),
                rel_tol=1e-6,
                abs_tol=1e-5,
            ),
            f"wikitext byte perplexity identity: {mid}",
        )

        lls_60 = [lls[i] for i in range(62) if i not in (1, 2)]
        bytes_60 = [nbytes[i] for i in range(62) if i not in (1, 2)]
        byte_ppl_60 = math.exp(-sum(lls_60) / float(sum(bytes_60)))
        sens_m = sens_doc["models"][mid]
        need(
            math.isclose(
                round(byte_ppl_60, 4),
                float(sens_m["disjoint_60doc_byte_perplexity"]),
                abs_tol=1e-4,
            ),
            f"60-doc disjoint WikiText byte perplexity identity: {mid}",
        )

        gsm_status = str(m["gsm8k_status"])
        gsm_strict_rate: float | None = None
        gsm_flex_rate: float | None = None
        if gsm_status == "EVALUATED_FULL_N1319":
            bv_flex = str(bvs["gsm8k"])
            bv_strict = str(bvs["gsm8k_strict_match"])
            need(
                len(bv_flex) == 1319 and len(bv_strict) == 1319,
                f"gsm8k bitvector length: {mid}",
            )
            gsm_flex_rate = round(bv_flex.count("1") / 1319.0, 6)
            gsm_strict_rate = round(bv_strict.count("1") / 1319.0, 6)
            if mid in COMPILED_CANDIDATES:
                need(
                    bv_strict.count("1") == 0,
                    f"compiled candidate strict gsm8k overclaim guard: {mid}",
                )
        else:
            need(
                gsm_status == "EXCLUDED_PREREGISTERED_NON_EOS_COLLAPSE"
                and "gsm8k" not in bvs
                and tasks["gsm8k"].get("gsm8k_status")
                == "EXCLUDED_PREREGISTERED_NON_EOS_COLLAPSE",
                f"gsm8k exclusion status contract: {mid}",
            )
            excluded_gsm8k_models.add(mid)

        loaded_models[mid] = m
        scoreboard[mid] = {
            "wikitext_byte_ppl_62doc": round(byte_ppl, 4),
            "wikitext_byte_ppl_60doc_disjoint": round(byte_ppl_60, 4),
            "arc_challenge": float(tasks["arc_challenge"]["acc_norm_stats"]["rate"]),
            "arc_easy": float(tasks["arc_easy"]["acc_norm_stats"]["rate"]),
            "piqa": float(tasks["piqa"]["acc_norm_stats"]["rate"]),
            "hellaswag": float(tasks["hellaswag"]["acc_norm_stats"]["rate"]),
            "gsm8k_status": gsm_status,
            "gsm8k_flexible": gsm_flex_rate,
            "gsm8k_strict": gsm_strict_rate,
            "induction_positional_confounded_256": float(
                tasks["variable_offset_induction_256"]["rate"]
            ),
            "fluency_64": float(tasks["open_ended_non_degenerate_64"]["rate"]),
        }

    need(len(excluded_gsm8k_models) == 9, "expected 9 GSM8K-excluded models")
    exch_models, gsm_audit_summary = verify_exchangeable_induction_and_gsm8k_audit(
        root, excluded_gsm8k_models
    )
    for mid in EXPECTED_MODELS:
        scoreboard[mid]["exchangeable_bigram_induction_256"] = float(
            exch_models[mid]["rate"]
        )

    expected_primary_ids = [t[0] for t in prereg_primary_tuples]
    expected_amended_ids = [t[0] for t in prereg_amended_tuples]
    expected_all_ids = expected_primary_ids + expected_amended_ids
    need(
        stats_doc.get("primary_preregistered_contrast_ids") == expected_primary_ids
        and stats_doc.get("amended_exploratory_contrast_ids") == expected_amended_ids
        and stats_doc.get("reconciled_contrast_ids") == expected_all_ids
        and list(stats_doc["primary_preregistered_contrasts"].keys())
        == expected_primary_ids
        and list(stats_doc["amended_exploratory_contrasts"].keys())
        == expected_amended_ids
        and list(stats_doc["all_reconciled_contrasts"].keys()) == expected_all_ids,
        "exact contrast-list equality between stage2_preregistration.json and statistical_summary.json",
    )

    all_contrasts = stats_doc["all_reconciled_contrasts"]
    primary_id_set = set(expected_primary_ids)
    raw_p_strict_primary: dict[str, float] = {}
    raw_p_reconciled_all: dict[str, float] = {}
    recorded_holm_primary: dict[str, float] = {}
    recorded_holm_reconciled: dict[str, float] = {}
    wikitext_ratios_62doc: dict[str, float] = {}
    wikitext_ratios_60doc: dict[str, float] = {}

    all_specs_map = {
        str(c["contrast_id"]): c
        for c in (
            list(prereg["primary_preregistered_contrasts"])
            + list(prereg["amended_exploratory_contrasts"])
        )
    }

    for cid in expected_all_ids:
        cblock = all_contrasts[cid]
        cspec = all_specs_map[cid]
        need(
            cblock.get("status") == "EVALUATED"
            and cblock.get("candidate") == cspec["candidate"]
            and cblock.get("control") == cspec["control"]
            and cblock.get("family") == cspec["family"]
            and cblock.get("direction") == cspec["direction"],
            f"contrast spec binding: {cid}",
        )
        cand_id = str(cblock["candidate"])
        ctrl_id = str(cblock["control"])
        cand_m = loaded_models[cand_id]
        ctrl_m = loaded_models[ctrl_id]
        ctasks = cblock["tasks"]

        # Verify both 62-doc and 60-doc disjoint WikiText paired ratios
        c_lls = [float(x) for x in cand_m["wikitext_documents"]["doc_loglikelihoods"]]
        c_bys = [int(x) for x in cand_m["wikitext_documents"]["doc_bytes"]]
        r_lls = [float(x) for x in ctrl_m["wikitext_documents"]["doc_loglikelihoods"]]
        r_bys = [int(x) for x in ctrl_m["wikitext_documents"]["doc_bytes"]]

        all_62_indices = tuple(range(62))
        disjoint_60_indices = tuple(i for i in range(62) if i not in (1, 2))
        for task_key, keep_indices, target_dict in (
            ("wikitext_byte_perplexity", all_62_indices, wikitext_ratios_62doc),
            (
                "wikitext_60doc_disjoint_byte_perplexity",
                disjoint_60_indices,
                wikitext_ratios_60doc,
            ),
        ):
            wt_c = ctasks[task_key]
            c_ll = sum(c_lls[idx] for idx in keep_indices)
            c_by = sum(c_bys[idx] for idx in keep_indices)
            r_ll = sum(r_lls[idx] for idx in keep_indices)
            r_by = sum(r_bys[idx] for idx in keep_indices)
            delta_nll = (-c_ll / c_by) - (-r_ll / r_by)
            ratio = math.exp(delta_nll)
            need(
                math.isclose(
                    round(delta_nll, 6),
                    float(wt_c["delta_nll_per_unit"]),
                    abs_tol=2e-6,
                )
                and math.isclose(
                    round(ratio, 6),
                    float(wt_c["perplexity_ratio_cand_over_ctrl"]),
                    abs_tol=2e-6,
                ),
                f"paired {task_key} ratio verification: {cid}",
            )
            if cblock["direction"] == "candidate_superior_to_control":
                need(
                    float(wt_c["perplexity_ratio_ci95"][1]) < 1.0,
                    f"expected superiority CI < 1.0 on {cid}.{task_key}",
                )
            else:
                need(
                    float(wt_c["perplexity_ratio_ci95"][0]) > 2.5,
                    f"expected teacher gap CI > 2.5 on {cid}.{task_key}",
                )
            target_dict[cid] = round(ratio, 6)

        for tname, trow in ctasks.items():
            if tname in (
                "wikitext_byte_perplexity",
                "wikitext_60doc_disjoint_byte_perplexity",
            ):
                continue
            if tname == "exchangeable_bigram_induction_256":
                b_cand = str(exch_models[cand_id]["target_hit_bitstring"])
                b_ctrl = str(exch_models[ctrl_id]["target_hit_bitstring"])
            elif tname == "induction_positional_confounded_256":
                b_cand = str(cand_m["item_bitvectors"]["variable_offset_induction_256"])
                b_ctrl = str(ctrl_m["item_bitvectors"]["variable_offset_induction_256"])
            else:
                b_cand = str(cand_m["item_bitvectors"][tname])
                b_ctrl = str(ctrl_m["item_bitvectors"][tname])

            need(len(b_cand) == len(b_ctrl), f"paired length {cid}.{tname}")
            n11 = sum(1 for a, b in zip(b_cand, b_ctrl, strict=True) if a == b == "1")
            n10 = sum(
                1 for a, b in zip(b_cand, b_ctrl, strict=True) if a == "1" and b == "0"
            )
            n01 = sum(
                1 for a, b in zip(b_cand, b_ctrl, strict=True) if a == "0" and b == "1"
            )
            n00 = sum(1 for a, b in zip(b_cand, b_ctrl, strict=True) if a == b == "0")
            need(
                (n11, n10, n01, n00)
                == (
                    int(trow["n11"]),
                    int(trow["n10"]),
                    int(trow["n01"]),
                    int(trow["n00"]),
                ),
                f"contingency table {cid}.{tname}",
            )
            p_two = exact_binom_two_sided_half(n10, n10 + n01)
            need(
                math.isclose(
                    p_two, float(trow["p_two_sided"]), rel_tol=1e-11, abs_tol=1e-12
                ),
                f"exact McNemar p-value {cid}.{tname}",
            )
            if tname == "induction_positional_confounded_256":
                need(
                    trow.get("diagnostic_status") == "position_confounded_diagnostic",
                    f"confounded induction diagnostic tag: {cid}",
                )
                continue

            hkey = f"{cid}::{tname}"
            raw_p_reconciled_all[hkey] = p_two
            recorded_holm_reconciled[hkey] = float(trow["p_holm_reconciled_family"])
            if cid in primary_id_set:
                raw_p_strict_primary[hkey] = p_two
                recorded_holm_primary[hkey] = float(
                    trow["p_holm_strict_primary_family"]
                )
                if cblock["direction"] == "candidate_superior_to_control" and tname in (
                    "arc_challenge",
                    "arc_easy",
                    "piqa",
                    "hellaswag",
                ):
                    need(
                        trow["significant_holm_0p05_strict_primary_superior"] is False,
                        f"unexpected strict-primary Holm multiple-choice superiority claim: {hkey}",
                    )
            if (
                cblock["direction"] == "candidate_superior_to_control"
                and tname in ("arc_challenge", "arc_easy", "piqa", "hellaswag")
                and hkey != "ssm_zero_sgd_vs_random_init::arc_easy"
            ):
                need(
                    trow["significant_holm_0p05_reconciled_superior"] is False,
                    f"unexpected Holm multiple-choice superiority claim: {hkey}",
                )

    need(
        len(raw_p_strict_primary)
        == int(stats_doc["strict_primary_family_hypothesis_count"])
        and len(raw_p_reconciled_all)
        == int(stats_doc["reconciled_family_hypothesis_count"]),
        "dual-family Holm hypothesis counts",
    )

    recomputed_holm_primary = holm_adjust(raw_p_strict_primary)
    for hkey, exp_h in recorded_holm_primary.items():
        need(
            math.isclose(
                recomputed_holm_primary[hkey], exp_h, rel_tol=1e-11, abs_tol=1e-12
            ),
            f"strict-primary Holm p-value mismatch: {hkey}",
        )

    recomputed_holm_reconciled = holm_adjust(raw_p_reconciled_all)
    for hkey, exp_h in recorded_holm_reconciled.items():
        need(
            math.isclose(
                recomputed_holm_reconciled[hkey], exp_h, rel_tol=1e-11, abs_tol=1e-12
            ),
            f"reconciled-family Holm p-value mismatch: {hkey}",
        )

    confirmed_primary_superior = sorted(
        hkey
        for hkey, p_h in recomputed_holm_primary.items()
        if p_h < 0.05
        and all_contrasts[hkey.split("::")[0]]["tasks"][hkey.split("::")[1]][
            "significant_holm_0p05_strict_primary_superior"
        ]
    )
    confirmed_reconciled_superior = sorted(
        hkey
        for hkey, p_h in recomputed_holm_reconciled.items()
        if p_h < 0.05
        and all_contrasts[hkey.split("::")[0]]["tasks"][hkey.split("::")[1]][
            "significant_holm_0p05_reconciled_superior"
        ]
    )

    return {
        "evaluated_models": len(EXPECTED_MODELS),
        "primary_preregistered_contrasts": len(expected_primary_ids),
        "amended_exploratory_contrasts": len(expected_amended_ids),
        "reconciled_contrasts": len(expected_all_ids),
        "strict_primary_binary_tests": len(raw_p_strict_primary),
        "reconciled_binary_tests": len(raw_p_reconciled_all),
        "confirmed_holm_superior_strict_primary": confirmed_primary_superior,
        "confirmed_holm_superior_reconciled": confirmed_reconciled_superior,
        "paired_wikitext_byte_ppl_ratios_62doc": wikitext_ratios_62doc,
        "paired_wikitext_byte_ppl_ratios_60doc_disjoint": wikitext_ratios_60doc,
        "gsm8k_exclusion_operational_audit": gsm_audit_summary,
        "scoreboard": scoreboard,
    }


def verify(root: Path = ROOT, repo: Path | None = None) -> dict[str, Any]:
    checked_files = verify_sha256sums(root)
    verify_packages(root, repo=repo)
    stage1_count = verify_stage1_ledger(root)
    vq_summary = verify_vq_bitstream(root)
    anticloning_summary = verify_anticloning_audits(root)
    stage2_summary = verify_stage2_models_and_statistics(root)
    return {
        "kind": "production",
        "study": STUDY_ID,
        "verified_files": checked_files,
        "stage1_exploratory_records": stage1_count,
        "vq_bitstream": vq_summary,
        "anticloning": anticloning_summary,
        "stage2": stage2_summary,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify SHA256SUMS, package digests, and Stage-1/Stage-2 invariants.",
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    args = parser.parse_args(argv)
    sys.addaudithook(offline)
    need(args.verify, "pass --verify to execute frozen verification")
    report = verify(ROOT, repo=args.repo_root)
    print(json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
