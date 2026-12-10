"""Modal CPU Renderer for M6-02A (`C1-C5`) Confirmatory Figures (`fig8` & `fig9`).

Mounts ZERO volumes and reads ONLY permanent committed/local aggregate JSON receipts:
- `milestones/06_empirical_and_open_llms/zoo1_c_suite_sealed_confirmatory_results.json`
- `milestones/06_empirical_and_open_llms/zoo1_c_paradigm_ablations_dev.json`
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path("/home/agent/projects/muat")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("matplotlib>=3.9.0", "numpy>=1.26.0")
)

app = modal.App("muat-zoo1-c-suite-figure-renderer", image=image)


@app.function(cpu=2.0, memory=4096, timeout=300)
def render_c_suite_figures_remote(
    conf_data: dict[str, Any], abl_data: dict[str, Any]
) -> dict[str, bytes]:
    import io

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "figure.dpi": 200,
        }
    )

    ev = conf_data["result"]["sealed_test_evaluation"]
    am = conf_data["result"]["pre_open_evaluation_amendments"]

    # =========================================================================
    # FIG 8: C1 Continuous Interactions & Sibling Preservation + C2 Set Encoders
    # =========================================================================
    fig8, axes8 = plt.subplots(1, 3, figsize=(15.5, 4.7))

    # Panel A: C1 4-Corner Joint Extrapolation MAE vs 49/256 Theoretical Floor
    ax = axes8[0]
    c1_arms = ev["C1_continuous_interaction_and_siblings"]["arms"]
    c1_dir = am["c1_pre_open_amendments"][
        "matched_source_preserving_and_oracle_direct_192_comparators"
    ]
    labels_a = [
        "Regime S\n(I/O Synth)",
        "1-Shot\nSampled-32",
        "Axes-Only\n(No Joint)",
        "Linear\nPCA-Delta",
        "1-Shot\nSampled-512",
        "Deg-2 Poly\n1-Shot",
        "MUAT 1-Shot\nExact Logit",
        "Full-Grid\nControl",
        "Direct-192\nSrc-LoRA",
    ]
    objs_a = [
        c1_arms["regime_s_io_only_joint1shot"]["cmd_corner_extrapolation"][
            "corner_joint_prob_mae"
        ],
        c1_arms["joint_1shot_sampled32"]["cmd_corner_extrapolation"][
            "corner_joint_prob_mae"
        ],
        c1_arms["axes_only"]["cmd_corner_extrapolation"]["corner_joint_prob_mae"],
        c1_arms["pca_linear_delta"]["cmd_corner_extrapolation"][
            "corner_joint_prob_mae"
        ],
        c1_arms["joint_1shot_sampled512"]["cmd_corner_extrapolation"][
            "corner_joint_prob_mae"
        ],
        c1_arms["degree2_tensor_poly_1shot"]["cmd_corner_extrapolation"][
            "corner_joint_prob_mae"
        ],
        c1_arms["joint_1shot_exact_logits"]["cmd_corner_extrapolation"][
            "corner_joint_prob_mae"
        ],
        c1_arms["full_grid_control"]["cmd_corner_extrapolation"][
            "corner_joint_prob_mae"
        ],
        c1_dir["direct_192_source_preserving_merged_lora_r4"][
            "cmd_corner_extrapolation"
        ]["corner_joint_prob_mae"],
    ]
    means_a = [o["episode_mean"] for o in objs_a]
    lo_a = [max(0.0, o["episode_mean"] - o["lcb_95"]) for o in objs_a]
    hi_a = [max(0.0, o["ucb_95"] - o["episode_mean"]) for o in objs_a]
    colors_a = [
        "#c0392b",
        "#e67e22",
        "#7f8c8d",
        "#95a5a6",
        "#f39c12",
        "#2980b9",
        "#1f618d",
        "#16a085",
        "#27ae60",
    ]
    x_a = np.arange(len(labels_a))
    ax.bar(
        x_a,
        means_a,
        yerr=[lo_a, hi_a],
        capsize=3,
        color=colors_a,
        edgecolor="#2c3e50",
        linewidth=0.7,
    )
    ax.axhline(
        49.0 / 256.0,
        color="#c0392b",
        linestyle="--",
        linewidth=1.3,
        label="Axes-Only Floor (49/256 = 0.1914)",
    )
    ax.axhline(
        0.06,
        color="#27ae60",
        linestyle=":",
        linewidth=1.3,
        label="Primary UCB Gate (0.060)",
    )
    ax.set_xticks(x_a)
    ax.set_xticklabels(labels_a, rotation=32, ha="right", fontsize=8.2)
    ax.set_ylabel("Sealed 4-Corner Joint Prob MAE (Lower Better)")
    ax.set_title("A. C1 Same-Input Multiplicative Interaction (n=32)")
    ax.legend(loc="upper right", fontsize=7.8)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: C1 Individual Sibling Preservation (Own - Swapped Acc, 3-Zone)
    ax = axes8[1]
    labels_b = [
        "Regime S\n(I/O Synth)",
        "Deg-2 Poly\n1-Shot (Reg E)",
        "MUAT 1-Shot\nExact (Reg E)",
        "Direct-192\nSrc-AdamW",
        "Direct-192\nSrc-LoRA",
    ]
    objs_b = [
        c1_arms["regime_s_io_only_joint1shot"]["cmd_corner_extrapolation"][
            "sibling_preservation_3zone"
        ]["paired_own_minus_swapped"],
        c1_arms["degree2_tensor_poly_1shot"]["cmd_corner_extrapolation"][
            "sibling_preservation_3zone"
        ]["paired_own_minus_swapped"],
        c1_arms["joint_1shot_exact_logits"]["cmd_corner_extrapolation"][
            "sibling_preservation_3zone"
        ]["paired_own_minus_swapped"],
        c1_dir["direct_192_source_preserving_adamw"]["cmd_corner_extrapolation"][
            "sibling_preservation_3zone"
        ]["paired_own_minus_swapped"],
        c1_dir["direct_192_source_preserving_merged_lora_r4"][
            "cmd_corner_extrapolation"
        ]["sibling_preservation_3zone"]["paired_own_minus_swapped"],
    ]
    means_b = [100.0 * o["episode_mean"] for o in objs_b]
    lo_b = [max(0.0, 100.0 * (o["episode_mean"] - o["lcb_95"])) for o in objs_b]
    hi_b = [max(0.0, 100.0 * (o["ucb_95"] - o["episode_mean"])) for o in objs_b]
    x_b = np.arange(len(labels_b))
    ax.bar(
        x_b,
        means_b,
        yerr=[lo_b, hi_b],
        capsize=3.5,
        color=["#c0392b", "#2980b9", "#1f618d", "#16a085", "#27ae60"],
        edgecolor="#2c3e50",
        linewidth=0.7,
    )
    ax.axhline(
        15.0,
        color="#27ae60",
        linestyle="--",
        linewidth=1.3,
        label="Preservation LCB Gate (+15.0 pp)",
    )
    ax.axhline(0.0, color="#7f8c8d", linestyle="-", linewidth=0.9)
    ax.set_xticks(x_b)
    ax.set_xticklabels(labels_b, rotation=25, ha="right", fontsize=8.4)
    ax.set_ylabel("Own Minus Swapped Sibling Acc (pp)")
    ax.set_title("B. C1 Individual Sibling Preservation (16 Pairs)")
    ax.legend(loc="upper left", fontsize=8.0)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: C2 Unseen Probe-Bank Generalization & Exact Fractional Coverage
    ax = axes8[2]
    c2_r = ev["C2_access_rare_and_keyed_set_encoder"]["regimes"]
    p1_dev = abl_data["suite_p1_c2_set_encoders_prob_logit_and_regime_e"]
    labels_c = [
        "Keyed KRR\nUnseen (Reg S)",
        "MUAT Keyed\nFixed (Reg S)",
        "MUAT Keyed\nUnseen (Reg S)",
        "MUAT Keyed\nTmpl-Shift (S)",
        "Dev Ablation:\nRegime E (P1)",
    ]
    vals_c = [
        c2_r["logit_unseen_192x1_krr"]["overall_noncontrol_standard_js"][
            "episode_mean"
        ],
        c2_r["logit_fixed_192x1"]["overall_noncontrol_standard_js"]["episode_mean"],
        c2_r["logit_unseen_192x1"]["overall_noncontrol_standard_js"]["episode_mean"],
        c2_r["logit_template_shift_192x1"]["overall_noncontrol_standard_js"][
            "episode_mean"
        ],
        p1_dev["keyed_1layer_self_attn_prob"]["regime_e_krr_soft_twin_js"][
            "episode_mean"
        ],
    ]
    x_c = np.arange(len(labels_c))
    bars_c = ax.bar(
        x_c,
        vals_c,
        color=["#95a5a6", "#1f618d", "#2980b9", "#3498db", "#27ae60"],
        edgecolor="#2c3e50",
        linewidth=0.7,
    )
    for b_i, v_i in zip(bars_c, vals_c, strict=True):
        ax.text(
            b_i.get_x() + b_i.get_width() / 2.0,
            v_i + 0.007,
            f"{v_i:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
        )
    ax.set_ylim(0.0, 0.36)
    ax.set_xticks(x_c)
    ax.set_xticklabels(labels_c, rotation=25, ha="right", fontsize=8.3)
    ax.set_ylabel("JS Divergence (nats, Lower Better)")
    ax.set_title("C. C2 Unseen-Bank Set Encoding (-0.0006 Degradation)")
    ax.grid(axis="y", alpha=0.25)

    fig8.suptitle(
        "Zoo-1 M6-02A Confirmatory Audit (Part 1): Same-Input Interactions, Sibling Identity & Keyed Set Encoders",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    fig8.tight_layout()
    buf8 = io.BytesIO()
    fig8.savefig(buf8, format="png", bbox_inches="tight")
    plt.close(fig8)

    # =========================================================================
    # FIG 9: C3 Decoder Rank/Memory, C4 Byte Sketches, & C5 Post-Freeze Search
    # =========================================================================
    fig9, axes9 = plt.subplots(1, 3, figsize=(15.8, 4.8))

    # Panel A: C3 Neural Multi-Layer Decoder Equivalence & Parameter Footprint
    ax = axes9[0]
    c3_n = ev["C3_decoder_rank_and_memory"]["neural_30k_multilayer_2x2"]
    p2_mlp = abl_data["suite_p2_c3_encoder_decoder_film_and_krr_matrix"]["c_mlp_30k"][
        "decoder_and_editing_paradigms_prob_mae"
    ]
    p2_tf = abl_data["suite_p2_c3_encoder_decoder_film_and_krr_matrix"]["c_tf_30k"][
        "decoder_and_editing_paradigms_prob_mae"
    ]
    dec_names = [
        "Global-Basis\n(100% mem)",
        "Per-Layer UV\n(61-77% mem)",
        "Shared+DiagSkip\n(15% mem, TIE)",
        "Dev: NW Smooth\n+ Ridge Head",
        "Direct-192\nMerged-LoRA",
    ]
    mlp_v = [
        c3_n["c_mlp_30k"]["global_basis_r24"]["regime_e_z_enc_prob_mae"][
            "episode_mean"
        ],
        c3_n["c_mlp_30k"]["per_layer_factorized_r8"]["regime_e_z_enc_prob_mae"][
            "episode_mean"
        ],
        c3_n["c_mlp_30k"]["shared_block_diag_skip_r8"]["regime_e_z_enc_prob_mae"][
            "episode_mean"
        ],
        p2_mlp["closed_form_krr_native_prob_only_regime_e"]["episode_mean"],
        c3_n["c_mlp_30k"]["direct_192_merged_lora_r4"]["regime_e_prob_mae"][
            "episode_mean"
        ],
    ]
    tf_v = [
        c3_n["c_tf_30k"]["global_basis_r24"]["regime_e_z_enc_prob_mae"][
            "episode_mean"
        ],
        c3_n["c_tf_30k"]["per_layer_factorized_r8"]["regime_e_z_enc_prob_mae"][
            "episode_mean"
        ],
        c3_n["c_tf_30k"]["shared_block_diag_skip_r8"]["regime_e_z_enc_prob_mae"][
            "episode_mean"
        ],
        p2_tf["closed_form_krr_native_prob_only_regime_e"]["episode_mean"],
        c3_n["c_tf_30k"]["direct_192_merged_lora_r4"]["regime_e_prob_mae"][
            "episode_mean"
        ],
    ]
    x_d = np.arange(len(dec_names))
    w_d = 0.36
    ax.bar(
        x_d - w_d / 2,
        mlp_v,
        width=w_d,
        label="c_mlp_30k",
        color="#1f618d",
        edgecolor="#2c3e50",
    )
    ax.bar(
        x_d + w_d / 2,
        tf_v,
        width=w_d,
        label="c_tf_30k",
        color="#e67e22",
        edgecolor="#2c3e50",
    )
    ax.set_xticks(x_d)
    ax.set_xticklabels(dec_names, rotation=24, ha="right", fontsize=8.2)
    ax.set_ylabel("Regime E Prob MAE (Lower Better)")
    ax.set_title("A. C3 Decoder Rank & Memory (Shared=15% Mem, TOST TIE)")
    ax.legend(fontsize=8.2)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: C4 Compressed Byte Sketches Across 64 / 256 / 1024 / 4096 B
    ax = axes9[1]
    c4_c = ev["C4_mechanistic_twins_and_byte_sketches"]["curves"]
    b_keys = [
        ("64 B", "bytes_64__queries_192"),
        ("256 B", "bytes_256__queries_192"),
        ("1024 B", "bytes_1024__queries_192"),
        ("4096 B", "bytes_4096__queries_192"),
    ]
    muat_c4 = [
        c4_c[k]["muat_order1_and_order2_sketch"][
            "per_prompt_unseen_perturbation_mae"
        ]["episode_mean"]
        for _, k in b_keys
    ]
    bb_eq_c4 = [
        c4_c[k]["blackbox_io_equal_call_matched"][
            "per_prompt_unseen_perturbation_mae"
        ]["episode_mean"]
        for _, k in b_keys
    ]
    sham_c4 = [
        c4_c[k]["sham_random_unit_sketch"]["per_prompt_unseen_perturbation_mae"][
            "episode_mean"
        ]
        for _, k in b_keys
    ]
    pca_c4 = [
        c4_c[k]["activation_pca_sketch"]["per_prompt_unseen_perturbation_mae"][
            "episode_mean"
        ]
        for _, k in b_keys
    ]
    xb_c4 = np.arange(len(b_keys))
    ax.plot(
        xb_c4,
        muat_c4,
        "o-",
        linewidth=2.0,
        color="#1f618d",
        label="MUAT Order-1/2 Lottery (320 calls)",
    )
    ax.plot(
        xb_c4,
        bb_eq_c4,
        "s--",
        linewidth=1.6,
        color="#7f8c8d",
        label="Equal-Call Black-Box (320 calls)",
    )
    ax.plot(
        xb_c4,
        sham_c4,
        "^:",
        linewidth=1.5,
        color="#e67e22",
        label="Sham Random-Unit Knockout",
    )
    ax.plot(
        xb_c4,
        pca_c4,
        "d-.",
        linewidth=1.5,
        color="#c0392b",
        label="Clean Activation PCA Sketch",
    )
    ax.axhline(0.05, color="#27ae60", linestyle=":", linewidth=1.2, label="UCB<=0.05 Gate")
    ax.set_xticks(xb_c4)
    ax.set_xticklabels([lbl for lbl, _ in b_keys])
    ax.set_ylabel("Sealed Per-Prompt Perturbation MAE")
    ax.set_title("B. C4 Mechanistic Twin Byte Sketches (n=64)")
    ax.legend(fontsize=7.7, loc="upper right")
    ax.grid(alpha=0.25)

    # Panel C: C5B Post-Freeze Optimization on Disclosed vs Private Rubric Objective
    ax = axes9[2]
    c5_ref = ev["C5_ambiguous_edit_and_post_freeze_search"][
        "phase_5b_disclosed_reference_objective"
    ]
    c5_priv = ev["C5_ambiguous_edit_and_post_freeze_search"][
        "phase_5b_evaluator_private_objective"
    ]
    c5_arms = [
        "MUAT-Z\n(Grid-32, 0 grad)",
        "PCA-Z\n(Grid-32, 87.5% 3-constr)",
        "Direct Utility\nMerged-LoRA (32 grad)",
    ]
    ref_g = [
        c5_ref["muat_z_net_utility_gain"]["episode_mean"],
        c5_ref["pca_z_net_utility_gain"]["episode_mean"],
        c5_ref["direct_utility_merged_lora_64plus32_net_utility_gain"]["episode_mean"],
    ]
    priv_g = [
        c5_priv["muat_z_net_utility_gain"]["episode_mean"],
        c5_priv["pca_z_net_utility_gain"]["episode_mean"],
        c5_priv["direct_utility_merged_lora_64plus32_net_utility_gain"][
            "episode_mean"
        ],
    ]
    x5 = np.arange(len(c5_arms))
    ax.bar(
        x5 - w_d / 2,
        ref_g,
        width=w_d,
        label="Disclosed U_ref (2.5, 1.5, 0.25)",
        color="#2980b9",
        edgecolor="#2c3e50",
    )
    ax.bar(
        x5 + w_d / 2,
        priv_g,
        width=w_d,
        label="Private U_priv (3.0, 2.25, 1.0)",
        color="#27ae60",
        edgecolor="#2c3e50",
    )
    ax.set_xticks(x5)
    ax.set_xticklabels(c5_arms, fontsize=8.4)
    ax.set_ylabel("Net Rubric Utility Gain (Higher Better)")
    ax.set_title("C. C5B Post-Freeze Search (Simplicity Rule: PCA-Z > MUAT-Z)")
    ax.legend(fontsize=8.0, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    fig9.suptitle(
        "Zoo-1 M6-02A Confirmatory Audit (Part 2): Decoder Rank Scaling, Mechanistic Twin Sketches & Post-Freeze Search",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    fig9.tight_layout()
    buf9 = io.BytesIO()
    fig9.savefig(buf9, format="png", bbox_inches="tight")
    plt.close(fig9)

    return {
        "fig8_zoo1_c_suite_interactions_and_set_encoders.png": buf8.getvalue(),
        "fig9_zoo1_c_suite_decoder_rank_twins_and_search.png": buf9.getvalue(),
    }


@app.local_entrypoint()
def main() -> None:
    conf_p = (
        REPO_ROOT
        / "milestones"
        / "06_empirical_and_open_llms"
        / "zoo1_c_suite_sealed_confirmatory_results.json"
    )
    abl_p = (
        REPO_ROOT
        / "milestones"
        / "06_empirical_and_open_llms"
        / "zoo1_c_paradigm_ablations_dev.json"
    )
    out = render_c_suite_figures_remote.remote(
        json.loads(conf_p.read_text(encoding="utf-8")),
        json.loads(abl_p.read_text(encoding="utf-8")),
    )
    fig_dir = REPO_ROOT / "milestones" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for fname, png_bytes in out.items():
        fp = fig_dir / fname
        fp.write_bytes(png_bytes)
        print(f"Wrote {fp} ({len(png_bytes)} bytes)")
