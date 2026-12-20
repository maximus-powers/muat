"""Execute Stage-1 meta-training and locked zero-donor cold verification across all five claims."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

import torch

from src.meta_train import meta_train_hypernetwork
from src.probe_atlas import (
    build_stage1_eval_suite,
    build_stratified_probe_atlas,
    build_unlabeled_rollout_corpus,
)
from src.pure_emission_verifier import (
    PREREGISTERED_DEPTHS,
    PREREGISTERED_GAMMAS,
    StandaloneHypernetworkAdapter,
    TokenizerProtocol,
    closed_form_parallelogram_add,
    closed_form_reconstruct,
    closed_form_secant_extrapolate,
    evaluate_cold_model_bundle,
    evaluate_qa_items,
    verify_isolated_cold_session,
    wilson_ci_95,
)


def stage_pure_eval_inputs(
    zoo_cache_dir: Path,
    pure_inputs_dir: Path,
    purge_donor_checkpoints: bool,
) -> dict[str, Any]:
    """Copy ONLY float probe signatures and JSON manifest; optionally purge all donor weights."""
    pure_inputs_dir.mkdir(parents=True, exist_ok=True)
    for fname in (
        "zoo_manifest.json",
        "probe_signatures.pt",
        "tier_top_teacher_ppl_logits.pt",
    ):
        src = zoo_cache_dir / fname
        dst = pure_inputs_dir / fname
        if src.exists():
            shutil.copy2(src, dst)

    ckpt_dir = zoo_cache_dir / "checkpoints"
    if purge_donor_checkpoints and ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)

    donor_files_remaining = (
        len(list(ckpt_dir.glob("*.safetensors"))) if ckpt_dir.exists() else 0
    )
    return {
        "pure_inputs_dir": str(pure_inputs_dir),
        "donor_checkpoints_purged_from_vm": (donor_files_remaining == 0),
        "donor_safetensors_remaining_on_vm": donor_files_remaining,
    }


def run_locked_five_claim_verification(
    study_dir: Path,
    scaled_ckpt_dir: Path,
    cramped_ckpt_dir: Path,
    pure_inputs_dir: Path,
    output_receipt_path: Path,
    donor_purge_audit: dict[str, Any],
) -> dict[str, Any]:
    """Run locked pure_emission_verifier across all 5 claims on the Stage-1 development validation split."""
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lock_path = study_dir / "evidence" / "verifier_lock.json"

    manifest: dict[str, Any] = json.loads(
        (pure_inputs_dir / "zoo_manifest.json").read_text(encoding="utf-8")
    )
    all_sigs: torch.Tensor = torch.load(
        pure_inputs_dir / "probe_signatures.pt", map_location="cpu", weights_only=True
    )
    teacher_ppl_logits: list[torch.Tensor] = torch.load(
        pure_inputs_dir / "tier_top_teacher_ppl_logits.pt",
        map_location="cpu",
        weights_only=True,
    )

    max_probes = int(manifest["probe_count"])
    probes_full = build_stratified_probe_atlas(max_probes=max_probes, num_slots=128)
    eval_suite = build_stage1_eval_suite()
    x_train_docs = build_unlabeled_rollout_corpus(
        num_documents=2048,
        probe_items=probes_full,
        eval_suite=eval_suite,
    )

    strongest_idx = int(manifest["strongest_meta_train_index"])
    prev_tier_idx = int(manifest["preceding_tier_index_for_secant"])
    records = manifest["records"]

    # Named float probe signature inputs ONLY (each <= 1,048,576 floats; zero model weights)
    probe_inputs: dict[str, torch.Tensor] = {
        "base_anchor": all_sigs[0],
        "tier_top": all_sigs[strongest_idx],
        "tier_prev": all_sigs[prev_tier_idx],
        "unseen_novel_0": all_sigs[128],
        "unseen_novel_1": all_sigs[129],
        "unseen_novel_2": all_sigs[130],
        "unseen_novel_3": all_sigs[131],
        "heldout_math_aligned": all_sigs[132],
        "heldout_math_gauge_rotated": all_sigs[133],
        "heldout_code_aligned": all_sigs[134],
        "heldout_logic_aligned": all_sigs[136],
    }

    novel_maps: list[dict[int, int]] = [
        {int(k): int(v) for k, v in records[128 + u_i]["entity_bindings"].items()}
        for u_i in range(4)
    ]

    # 1. Verify Controlled Cramped Baseline in isolated zero-donor workspace
    def _cramped_callback(
        adapter: StandaloneHypernetworkAdapter,
        tokenizer: TokenizerProtocol,
        loaded_probes: dict[str, torch.Tensor],
    ) -> dict[str, Any]:
        z_top_c, op_top_c = closed_form_reconstruct(
            adapter, loaded_probes["tier_top"], "cramped_tier_top"
        )
        m_top_c = adapter.emit_llama_model(z_top_c, active_depth=24)
        top_bundle_c = evaluate_cold_model_bundle(
            m_top_c, tokenizer, eval_suite, teacher_logits_list=teacher_ppl_logits
        )
        del m_top_c

        cramped_novel_hits = 0
        cramped_novel_total = 0
        cramped_u0_bundle: dict[str, Any] = {}
        for u_i in range(4):
            z_u, _ = closed_form_reconstruct(
                adapter, loaded_probes[f"unseen_novel_{u_i}"], f"cramped_unseen_{u_i}"
            )
            m_u = adapter.emit_llama_model(z_u, active_depth=24)
            if u_i == 0:
                cramped_u0_bundle = evaluate_cold_model_bundle(
                    m_u, tokenizer, eval_suite, novel_entity_bindings=novel_maps[0]
                )
                qa_res = cramped_u0_bundle["planted_novel_facts"]
            else:
                items_u = eval_suite.build_novel_fact_items(novel_maps[u_i])
                qa_res = evaluate_qa_items(m_u, tokenizer, items_u)
            cramped_novel_hits += int(qa_res["correct"])
            cramped_novel_total += int(qa_res["total"])
            del m_u

        c_ci = wilson_ci_95(cramped_novel_hits, cramped_novel_total)
        return {
            "latent_operation": op_top_c.to_dict(),
            "tier_top_reconstruction": top_bundle_c,
            "unseen_novel_pack_0_bundle": cramped_u0_bundle,
            "all_64_unseen_novel_facts": {
                "correct": cramped_novel_hits,
                "total": cramped_novel_total,
                "accuracy": cramped_novel_hits / max(1, cramped_novel_total),
                "accuracy_ci95": [c_ci[0], c_ci[1]],
            },
        }

    cramped_session = verify_isolated_cold_session(
        lock_path=lock_path,
        standalone_ckpt_dir=cramped_ckpt_dir,
        probe_tensors=probe_inputs,
        probe_items=probes_full,
        x_train_texts=x_train_docs,
        eval_suite=eval_suite,
        require_scaled_law_1=False,
        device=device,
        session_callback=_cramped_callback,
    )

    # 2. Verify Theorem-2 Scaled Pure System (E_psi, H_phi) across ALL 5 PURE CLAIMS
    def _scaled_callback(
        adapter: StandaloneHypernetworkAdapter,
        tokenizer: TokenizerProtocol,
        loaded_probes: dict[str, torch.Tensor],
    ) -> dict[str, Any]:
        ops_log: list[dict[str, Any]] = []

        z_base, op_base = closed_form_reconstruct(
            adapter, loaded_probes["base_anchor"], "scaled_base_anchor"
        )
        ops_log.append(op_base.to_dict())
        m_base_emit = adapter.emit_llama_model(z_base, active_depth=24)
        all_64_test_map: dict[int, int] = {}
        for nm in novel_maps:
            all_64_test_map.update(nm)
        base_emit_bundle = evaluate_cold_model_bundle(
            m_base_emit, tokenizer, eval_suite, novel_entity_bindings=all_64_test_map
        )
        del m_base_emit

        # Claim 2: Cold Unseen Model & Planted Novel-Fact Reconstruction (Stage-1 dev validation models 128..131)
        scaled_novel_hits = 0
        scaled_novel_total = 0
        scaled_world_accs: list[float] = []
        unseen_pack_0_bundle: dict[str, Any] = {}
        novel_sample_preds: list[dict[str, Any]] = []

        for u_i in range(4):
            z_u, op_u = closed_form_reconstruct(
                adapter,
                loaded_probes[f"unseen_novel_{u_i}"],
                f"scaled_unseen_novel_{u_i}",
            )
            ops_log.append(op_u.to_dict())
            m_u = adapter.emit_llama_model(z_u, active_depth=24)
            if u_i == 0:
                unseen_pack_0_bundle = evaluate_cold_model_bundle(
                    m_u, tokenizer, eval_suite, novel_entity_bindings=novel_maps[0]
                )
                qa_u = unseen_pack_0_bundle["planted_novel_facts"]
                scaled_world_accs.append(
                    float(unseen_pack_0_bundle["world_facts"]["accuracy"])
                )
            else:
                qa_u = evaluate_qa_items(
                    m_u, tokenizer, eval_suite.build_novel_fact_items(novel_maps[u_i])
                )
                w_u = evaluate_qa_items(m_u, tokenizer, list(eval_suite.world_facts))
                scaled_world_accs.append(float(w_u["accuracy"]))
            scaled_novel_hits += int(qa_u["correct"])
            scaled_novel_total += int(qa_u["total"])
            novel_sample_preds.extend(qa_u["sample_predictions"][:2])
            del m_u

        s_novel_ci = wilson_ci_95(scaled_novel_hits, scaled_novel_total)

        # Claim 3: Cold Zero-Shot Skill & Fact Addition on Unpaired Combinations Never Co-Trained
        z_math_rot, op_mr = closed_form_reconstruct(
            adapter,
            loaded_probes["heldout_math_gauge_rotated"],
            "dev_val_math_gauge_rotated",
        )
        z_math_al, op_ma = closed_form_reconstruct(
            adapter, loaded_probes["heldout_math_aligned"], "dev_val_math_aligned"
        )
        z_code, op_co = closed_form_reconstruct(
            adapter, loaded_probes["heldout_code_aligned"], "dev_val_code_aligned"
        )
        z_nov0, _ = closed_form_reconstruct(
            adapter, loaded_probes["unseen_novel_0"], "dev_val_novel_0"
        )
        z_nov1, _ = closed_form_reconstruct(
            adapter, loaded_probes["unseen_novel_1"], "dev_val_novel_1"
        )
        ops_log.extend([op_mr.to_dict(), op_ma.to_dict(), op_co.to_dict()])

        z_math_plus_code, op_mc = closed_form_parallelogram_add(
            z_base, z_math_rot, z_code, "dev_val_gauge_rotated_math_plus_code"
        )
        ops_log.append(op_mc.to_dict())
        m_mc = adapter.emit_llama_model(z_math_plus_code, active_depth=24)
        mc_bundle = evaluate_cold_model_bundle(m_mc, tokenizer, eval_suite)
        del m_mc

        z_nov0_plus_code, op_nc = closed_form_parallelogram_add(
            z_base, z_nov0, z_code, "dev_val_unseen_novel0_plus_code"
        )
        ops_log.append(op_nc.to_dict())
        m_nc = adapter.emit_llama_model(z_nov0_plus_code, active_depth=24)
        nc_bundle = evaluate_cold_model_bundle(
            m_nc, tokenizer, eval_suite, novel_entity_bindings=novel_maps[0]
        )
        del m_nc

        z_nov01, op_n01 = closed_form_parallelogram_add(
            z_base, z_nov0, z_nov1, "dev_val_unseen_novel0_plus_novel1"
        )
        ops_log.append(op_n01.to_dict())
        m_n01 = adapter.emit_llama_model(z_nov01, active_depth=24)
        combined_01_map = {**novel_maps[0], **novel_maps[1]}
        n01_bundle = evaluate_cold_model_bundle(
            m_n01, tokenizer, eval_suite, novel_entity_bindings=combined_01_map
        )
        del m_n01

        gauge_latent_diff = float((z_math_rot - z_math_al).norm().item())

        # Claim 4: Cold Frontier Secant Extrapolation past Strongest Meta-Training Model (tier_T)
        z_tier_prev, op_tp = closed_form_reconstruct(
            adapter, loaded_probes["tier_prev"], "meta_train_tier_T_minus_1"
        )
        z_tier_top, op_tt = closed_form_reconstruct(
            adapter, loaded_probes["tier_top"], "strongest_meta_train_tier_T"
        )
        ops_log.extend([op_tp.to_dict(), op_tt.to_dict()])

        m_tier_top_rec = adapter.emit_llama_model(z_tier_top, active_depth=24)
        tier_top_reconstructed_bundle = evaluate_cold_model_bundle(
            m_tier_top_rec,
            tokenizer,
            eval_suite,
            teacher_logits_list=teacher_ppl_logits,
        )
        del m_tier_top_rec

        secant_results: dict[str, Any] = {}
        for gamma in PREREGISTERED_GAMMAS:
            z_g, op_g = closed_form_secant_extrapolate(
                z_tier_prev, z_tier_top, gamma, f"frontier_secant_gamma_{gamma:.2f}"
            )
            ops_log.append(op_g.to_dict())
            m_g = adapter.emit_llama_model(z_g, active_depth=24)
            secant_results[f"gamma_{gamma:.2f}"] = evaluate_cold_model_bundle(
                m_g, tokenizer, eval_suite
            )
            del m_g

        # Claim 5: Cold Multi-Resolution Depth Dial K in {4, 8, 12, 16, 24} from EXACT SAME Z*
        z_star_fixed = z_tier_top.detach().clone()
        depth_dial_results: dict[str, Any] = {}
        for depth_k in PREREGISTERED_DEPTHS:
            if not torch.equal(z_star_fixed, z_tier_top):
                raise RuntimeError("Z* mutated across multi-resolution depth dial")
            m_k = adapter.emit_llama_model(z_star_fixed, active_depth=depth_k)
            depth_dial_results[f"depth_{depth_k:02d}"] = evaluate_cold_model_bundle(
                m_k, tokenizer, eval_suite, teacher_logits_list=teacher_ppl_logits
            )
            del m_k

        return {
            "closed_form_latent_operations_log": ops_log,
            "base_anchor_negative_control": base_emit_bundle,
            "claim_2_unseen_novel_fact_reconstruction": {
                "unseen_pack_0_full_bundle": unseen_pack_0_bundle,
                "mean_shared_world_fact_accuracy": sum(scaled_world_accs)
                / len(scaled_world_accs),
                "all_64_unseen_planted_novel_facts": {
                    "correct": scaled_novel_hits,
                    "total": scaled_novel_total,
                    "accuracy": scaled_novel_hits / max(1, scaled_novel_total),
                    "accuracy_ci95": [s_novel_ci[0], s_novel_ci[1]],
                    "base_control_accuracy": base_emit_bundle["planted_novel_facts"][
                        "accuracy"
                    ],
                    "base_control_ci95": base_emit_bundle["planted_novel_facts"][
                        "accuracy_ci95"
                    ],
                    "sample_predictions": novel_sample_preds,
                },
            },
            "claim_3_held_out_zero_shot_addition": {
                "gauge_invariance_math_l2_distance": gauge_latent_diff,
                "heldout_gauge_rotated_math_plus_code": mc_bundle,
                "heldout_unseen_novel0_plus_code": nc_bundle,
                "heldout_unseen_novel0_plus_unseen_novel1": n01_bundle,
            },
            "claim_4_frontier_secant_extrapolation": {
                "gamma_0.00_reconstructed_tier_T": tier_top_reconstructed_bundle,
                **secant_results,
            },
            "claim_5_multi_resolution_depth_dial": depth_dial_results,
        }

    scaled_session = verify_isolated_cold_session(
        lock_path=lock_path,
        standalone_ckpt_dir=scaled_ckpt_dir,
        probe_tensors=probe_inputs,
        probe_items=probes_full,
        x_train_texts=x_train_docs,
        eval_suite=eval_suite,
        require_scaled_law_1=True,
        device=device,
        session_callback=_scaled_callback,
    )

    scoreboard: dict[str, Any] = {
        "study": "scaled_behavioral_hypernetwork_and_latent_algebra",
        "stage": "stage1_exploratory_development",
        "validation_split_role": "stage1_open_development_validation_128_train_16_dev_val",
        "stage2_confirmation_status": "reserved_pending_protocol_signoff_and_fresh_single_use_subject_set",
        "verification_wallclock_seconds": round(time.time() - t0, 2),
        "verifier_sha256": scaled_session["verifier_sha256"],
        "donor_purge_audit": donor_purge_audit,
        "reference_donor_and_naive_averaging_baselines": manifest[
            "reference_donor_baselines"
        ],
        "strongest_meta_train_model_info": {
            "index": strongest_idx,
            "preceding_tier_index": prev_tier_idx,
            "role": records[strongest_idx]["role"],
            "four_domain_accuracy": manifest[
                "strongest_meta_train_four_domain_accuracy"
            ],
            "perplexity": manifest["strongest_meta_train_perplexity"],
        },
        "cramped_baseline_cold_verification": cramped_session,
        "scaled_pure_system_cold_verification": scaled_session,
    }

    output_receipt_path.parent.mkdir(parents=True, exist_ok=True)
    output_receipt_path.write_text(
        json.dumps(scoreboard, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return scoreboard


def main() -> None:
    """CLI entrypoint for Stage-1 meta-training and zero-donor cold pure verification."""
    study_dir = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--zoo-cache-dir",
        type=Path,
        default=Path("/content/ephemeral_cache/subject_zoo"),
    )
    parser.add_argument(
        "--work-cache-dir",
        type=Path,
        default=Path("/content/ephemeral_cache/hypernet_runs"),
    )
    parser.add_argument(
        "--output-receipt",
        type=Path,
        default=study_dir
        / "evidence"
        / "stage1_development"
        / "cold_verification_scoreboard.json",
    )
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-cramped-train", action="store_true")
    parser.add_argument("--resume-scaled-circuit-cache", type=Path, default=None)
    parser.add_argument("--skip-phase1c-on-resume", action="store_true")
    parser.add_argument("--purge-donor-checkpoints", action="store_true")
    args = parser.parse_args()

    scaled_dir = args.work_cache_dir / "standalone_scaled"
    cramped_dir = args.work_cache_dir / "standalone_cramped"
    pure_inputs_dir = args.work_cache_dir / "pure_eval_inputs"

    train_summaries: dict[str, Any] = {
        "stage": "stage1_exploratory_development",
        "validation_split_role": "stage1_open_development_validation_128_train_16_dev_val",
    }
    if not args.skip_train:
        train_summaries["scaled"] = meta_train_hypernetwork(
            config_path=study_dir / "configs" / "scaled_hypernetwork.json",
            zoo_cache_dir=args.zoo_cache_dir,
            export_dir=scaled_dir,
            resume_circuit_cache_path=args.resume_scaled_circuit_cache,
            skip_phase1c_on_resume=args.skip_phase1c_on_resume,
        )
        if not args.skip_cramped_train:
            train_summaries["cramped"] = meta_train_hypernetwork(
                config_path=study_dir / "configs" / "cramped_baseline.json",
                zoo_cache_dir=args.zoo_cache_dir,
                export_dir=cramped_dir,
            )
        else:
            prev_r = (
                study_dir
                / "evidence"
                / "stage1_development"
                / "meta_training_receipt.json"
            )
            if prev_r.exists():
                prev_d = json.loads(prev_r.read_text(encoding="utf-8"))
                if "cramped" in prev_d:
                    train_summaries["cramped"] = prev_d["cramped"]
        receipt_p = (
            study_dir / "evidence" / "stage1_development" / "meta_training_receipt.json"
        )
        receipt_p.parent.mkdir(parents=True, exist_ok=True)
        receipt_p.write_text(
            json.dumps(train_summaries, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    purge_audit = stage_pure_eval_inputs(
        zoo_cache_dir=args.zoo_cache_dir,
        pure_inputs_dir=pure_inputs_dir,
        purge_donor_checkpoints=args.purge_donor_checkpoints,
    )
    run_locked_five_claim_verification(
        study_dir=study_dir,
        scaled_ckpt_dir=scaled_dir,
        cramped_ckpt_dir=cramped_dir,
        pure_inputs_dir=pure_inputs_dir,
        output_receipt_path=args.output_receipt,
        donor_purge_audit=purge_audit,
    )


if __name__ == "__main__":
    main()
