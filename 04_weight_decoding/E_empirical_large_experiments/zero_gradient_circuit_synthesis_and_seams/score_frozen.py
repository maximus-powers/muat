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
SOURCE_DIGEST = "083c6d8a387030f869b6209c5f81ca2f6ca0e9d6e51676a5e0f8e751033fda16"
EXPECTED_PACKAGE_FILES = 122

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
    need(
        vq.get("model_id") == "fisher_rvq_6bit_resynthesis"
        and vq.get("paired_unquantized_control") == "fisher_rvq_unquantized_target"
        and vq.get("round_trip_verified_from_disk_bytes") is True
        and vq.get("archive_format") == "FRVQP001",
        "VQ header identity",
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
    rel_l2 = float(vq["bf16_decoded_vs_unquantized_relative_l2_error"])
    need(0.01 < rel_l2 < 0.10, "VQ bf16 relative L2 range")
    return {
        "archive_format": vq["archive_format"],
        "archive_sha256": vq["archive_sha256"],
        "archive_total_bytes": total_bytes,
        "full_archive_bits_per_parameter": full_bpp,
        "total_codebook_entries": entries,
        "bf16_relative_l2_error": rel_l2,
    }


def verify_anticloning_audits(root: Path) -> dict[str, Any]:
    ac_dir = root / "evidence/stage2_confirmatory/anticloning"
    summaries: dict[str, Any] = {}
    for mid in EXPECTED_MODELS:
        ac = parse_json(ac_dir / f"{mid}.json")
        need(ac.get("model_id") == mid, f"anti-cloning model_id: {mid}")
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


def verify_stage2_models_and_statistics(root: Path) -> dict[str, Any]:
    models_dir = root / "evidence/stage2_confirmatory/models"
    stats_doc = parse_json(
        root / "evidence/stage2_confirmatory/statistical_summary.json"
    )
    need(
        stats_doc.get("study_id") == STUDY_ID
        and stats_doc.get("evaluated_model_count") == 15
        and tuple(stats_doc.get("evaluated_models", ())) == EXPECTED_MODELS,
        "statistical summary model roster",
    )

    loaded_models: dict[str, dict[str, Any]] = {}
    scoreboard: dict[str, Any] = {}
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
        need(
            len(lls) == len(nbytes) == int(wt_docs["doc_count"]) == 62,
            f"wikitext doc count: {mid}",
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

        loaded_models[mid] = m
        scoreboard[mid] = {
            "wikitext_byte_ppl": round(byte_ppl, 4),
            "arc_challenge": float(tasks["arc_challenge"]["acc_norm_stats"]["rate"]),
            "arc_easy": float(tasks["arc_easy"]["acc_norm_stats"]["rate"]),
            "piqa": float(tasks["piqa"]["acc_norm_stats"]["rate"]),
            "hellaswag": float(tasks["hellaswag"]["acc_norm_stats"]["rate"]),
            "gsm8k_status": gsm_status,
            "gsm8k_flexible": gsm_flex_rate,
            "gsm8k_strict": gsm_strict_rate,
            "induction_256": float(tasks["variable_offset_induction_256"]["rate"]),
            "fluency_64": float(tasks["open_ended_non_degenerate_64"]["rate"]),
        }

    contrasts = stats_doc["primary_contrasts"]
    need(len(contrasts) == 11, "primary contrast count")
    raw_p_family: dict[str, float] = {}
    recorded_holm: dict[str, float] = {}
    wikitext_ratios: dict[str, float] = {}

    for cid, cblock in contrasts.items():
        need(cblock.get("status") == "EVALUATED", f"contrast status: {cid}")
        cand_id = str(cblock["candidate"])
        ctrl_id = str(cblock["control"])
        cand_m = loaded_models[cand_id]
        ctrl_m = loaded_models[ctrl_id]
        ctasks = cblock["tasks"]

        wt_c = ctasks["wikitext_byte_perplexity"]
        c_ll = sum(float(x) for x in cand_m["wikitext_documents"]["doc_loglikelihoods"])
        c_by = sum(int(x) for x in cand_m["wikitext_documents"]["doc_bytes"])
        r_ll = sum(float(x) for x in ctrl_m["wikitext_documents"]["doc_loglikelihoods"])
        r_by = sum(int(x) for x in ctrl_m["wikitext_documents"]["doc_bytes"])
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
            )
            and float(wt_c["perplexity_ratio_ci95"][1]) < 1.0,
            f"paired wikitext ratio verification: {cid}",
        )
        wikitext_ratios[cid] = round(ratio, 6)

        for tname, trow in ctasks.items():
            if tname == "wikitext_byte_perplexity":
                continue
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
            hkey = f"{cid}::{tname}"
            raw_p_family[hkey] = p_two
            recorded_holm[hkey] = float(trow["p_holm_familywise"])
            if tname in ("arc_challenge", "arc_easy", "piqa", "hellaswag"):
                need(
                    trow["significant_holm_0p05_superior"] is False,
                    f"unexpected Holm multiple-choice claim: {hkey}",
                )

    need(
        len(raw_p_family) == int(stats_doc["familywise_hypothesis_count"]) == 67,
        "familywise hypothesis count",
    )
    recomputed_holm = holm_adjust(raw_p_family)
    for hkey, exp_h in recorded_holm.items():
        need(
            math.isclose(recomputed_holm[hkey], exp_h, rel_tol=1e-11, abs_tol=1e-12),
            f"Holm step-down p-value mismatch: {hkey}",
        )

    confirmed_superior = sorted(
        hkey
        for hkey, p_h in recomputed_holm.items()
        if p_h < 0.05
        and contrasts[hkey.split("::")[0]]["tasks"][hkey.split("::")[1]][
            "significant_holm_0p05_superior"
        ]
    )
    need(
        confirmed_superior
        == [
            "seams_vs_random_init::variable_offset_induction_256",
            "seams_vs_scrambled_average::variable_offset_induction_256",
            "ssm_zero_sgd_vs_matched_random_sgd::open_ended_non_degenerate_64",
        ],
        "confirmed Holm-significant binary hypotheses",
    )

    return {
        "evaluated_models": len(EXPECTED_MODELS),
        "primary_contrasts": len(contrasts),
        "familywise_binary_tests": len(raw_p_family),
        "confirmed_holm_superior_binary": confirmed_superior,
        "paired_wikitext_byte_ppl_ratios": wikitext_ratios,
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
