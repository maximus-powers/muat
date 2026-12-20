"""Full rectangular Stiefel Procrustes and transported-operator anti-cloning auditor.

Audits every regenerated checkpoint against both the three O(576)-scrambled SmolLM donors
and the three upstream oracle-unscrambled SmolLM checkpoints across embed_tokens, lm_head,
and all layers 0..L-1 (including best-matching donor layer correspondence across depth-changed
architectures) for OV (o_proj @ v_proj) and SwiGLU MLP (down_proj, up_proj, gate_proj),
alongside calibrated random Gaussian and 3-donor barycenter mixture reference floors.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from torch import Tensor
from weight_decoding.orthogonal_gauge_recovery import (
    RectangularProcrustesAudit,
    TransportedOperatorAudit,
    _robust_svd_reduced,
    _robust_svdvals,
    audit_rectangular_procrustes,
    compare_transported_operator,
    generalized_shared_vocab_procrustes,
)
from weight_decoding.ssm_to_transformer_compiler import (
    RectangularSpectrumDiagnostic,
    diagnose_rectangular_singular_spectrum,
)

DONOR_IDS: tuple[str, ...] = (
    "donor_01_smollm_v1_instruct",
    "donor_02_smollm2_base",
    "donor_03_smollm2_step240k",
)


def _load_checkpoint_tensors(
    ckpt_dir: Path,
) -> tuple[dict[str, Any], dict[str, Tensor]]:
    cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    st_files = sorted(ckpt_dir.glob("*.safetensors"))
    if not st_files:
        raise FileNotFoundError(f"No .safetensors files in {ckpt_dir}")
    tensors: dict[str, Tensor] = {}
    for st in st_files:
        tensors.update(load_file(str(st), device="cpu"))
    return cfg, tensors


def _sv_vec_cosines(
    sv_a: Tensor | None,
    sv_b: Tensor | None,
) -> tuple[float | None, float | None]:
    if sv_a is None or sv_b is None:
        return None, None
    r = min(int(sv_a.numel()), int(sv_b.numel()))
    if r < 4:
        return None, None
    va = sv_a[:r].double()
    vb = sv_b[:r].double()
    na = float(torch.linalg.norm(va))
    nb = float(torch.linalg.norm(vb))
    unc = (
        float(torch.clamp((va @ vb) / (na * nb), 0.0, 1.0))
        if (na > 1e-12 and nb > 1e-12)
        else None
    )
    vac = va - va.mean()
    vbc = vb - vb.mean()
    nac = float(torch.linalg.norm(vac))
    nbc = float(torch.linalg.norm(vbc))
    cen = (
        float(torch.clamp((vac @ vbc) / (nac * nbc), -1.0, 1.0))
        if (nac > 1e-12 and nbc > 1e-12)
        else None
    )
    return unc, cen


def _extract_llama_layer_ops(
    cfg: dict[str, Any],
    sd: dict[str, Tensor],
    layer_idx: int,
) -> dict[str, Tensor] | None:
    p = f"model.layers.{layer_idx}"
    req = (
        f"{p}.self_attn.v_proj.weight",
        f"{p}.self_attn.o_proj.weight",
        f"{p}.mlp.down_proj.weight",
        f"{p}.mlp.up_proj.weight",
        f"{p}.mlp.gate_proj.weight",
    )
    if not all(k in sd for k in req):
        return None

    d_model = int(cfg["hidden_size"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv = int(cfg.get("num_key_value_heads", n_heads))
    n_rep = max(1, n_heads // n_kv)

    wv_raw = sd[f"{p}.self_attn.v_proj.weight"].float()
    wo = sd[f"{p}.self_attn.o_proj.weight"].float()
    head_dim = int(cfg.get("head_dim") or (wo.shape[1] // n_heads))

    in_ln_key = f"{p}.input_layernorm.weight"
    if in_ln_key in sd:
        wv_eff = wv_raw * sd[in_ln_key].float().unsqueeze(0)
    else:
        wv_eff = wv_raw

    wv_rep = (
        wv_eff.view(n_kv, 1, head_dim, d_model)
        .expand(n_kv, n_rep, head_dim, d_model)
        .reshape(n_heads * head_dim, d_model)
    )
    m_ov = wo @ wv_rep

    post_ln_key = f"{p}.post_attention_layernorm.weight"
    post_ln = sd[post_ln_key].float().unsqueeze(0) if post_ln_key in sd else None
    wu = sd[f"{p}.mlp.up_proj.weight"].float()
    wg = sd[f"{p}.mlp.gate_proj.weight"].float()
    if post_ln is not None:
        wu = wu * post_ln
        wg = wg * post_ln
    wd = sd[f"{p}.mlp.down_proj.weight"].float()

    return {
        "ov": m_ov,
        "down_proj": wd,
        "up_proj": wu,
        "gate_proj": wg,
        "ov_sv64": _robust_svdvals(m_ov)[:64],
        "down_sv64": _robust_svdvals(wd)[:64],
    }


def _extract_embedding_and_head(
    sd: dict[str, Tensor],
) -> tuple[Tensor | None, Tensor | None]:
    emb = sd.get("model.embed_tokens.weight")
    if emb is None:
        emb = sd.get("backbone.embeddings.weight")
    emb_f = emb.float() if emb is not None else None

    lm = sd.get("lm_head.weight")
    if lm is None and emb_f is not None:
        lm_f: Tensor | None = emb_f.clone()
    else:
        lm_f = lm.float() if lm is not None else None

    norm = sd.get("model.norm.weight")
    if norm is None:
        norm = sd.get("backbone.norm_f.weight")
    if lm_f is not None and norm is not None and lm_f.shape[1] == norm.numel():
        lm_f = lm_f * norm.float().unsqueeze(0)
    return emb_f, lm_f


def _serialize_procrustes(audit: RectangularProcrustesAudit) -> dict[str, Any]:
    return {
        "status": audit.status,
        "reason": audit.reason,
        "uncentered_s_rect": (
            round(audit.uncentered_similarity, 6)
            if audit.uncentered_similarity is not None
            else None
        ),
        "centered_s_rect": (
            round(audit.centered_similarity, 6)
            if audit.centered_similarity is not None
            else None
        ),
        "uncentered_energy_coverage": (
            round(audit.uncentered_energy_coverage, 6)
            if audit.uncentered_energy_coverage is not None
            else None
        ),
        "centered_energy_coverage": (
            round(audit.centered_energy_coverage, 6)
            if audit.centered_energy_coverage is not None
            else None
        ),
        "uncentered_projected_s_rect": (
            round(audit.uncentered_projected_similarity, 6)
            if audit.uncentered_projected_similarity is not None
            else None
        ),
        "centered_projected_s_rect": (
            round(audit.centered_projected_similarity, 6)
            if audit.centered_projected_similarity is not None
            else None
        ),
        "semantic_576_uncentered_s_rect": (
            round(audit.semantic_uncentered_similarity, 6)
            if audit.semantic_uncentered_similarity is not None
            else None
        ),
        "semantic_576_centered_s_rect": (
            round(audit.semantic_centered_similarity, 6)
            if audit.semantic_centered_similarity is not None
            else None
        ),
        "semantic_576_energy_share": (
            round(audit.semantic_energy_share, 6)
            if audit.semantic_energy_share is not None
            else None
        ),
    }


def _serialize_transported(audit: TransportedOperatorAudit) -> dict[str, Any]:
    return {
        "status": audit.status,
        "reason": audit.reason,
        "projected_frobenius_cosine": (
            round(audit.projected_frobenius_cosine, 6)
            if audit.projected_frobenius_cosine is not None
            else None
        ),
        "ambient_frobenius_cosine": (
            round(audit.ambient_frobenius_cosine, 6)
            if audit.ambient_frobenius_cosine is not None
            else None
        ),
        "operator_energy_coverage": (
            round(audit.operator_energy_coverage, 6)
            if audit.operator_energy_coverage is not None
            else None
        ),
    }


def _serialize_spectrum(spec: RectangularSpectrumDiagnostic) -> dict[str, Any]:
    return {
        "status": spec.status,
        "reason": spec.reason,
        "candidate_shape": list(spec.candidate_shape) if spec.candidate_shape else None,
        "reference_shape": list(spec.reference_shape) if spec.reference_shape else None,
        "uncentered_nuclear_similarity": (
            round(spec.uncentered_nuclear_similarity, 6)
            if spec.uncentered_nuclear_similarity is not None
            else None
        ),
        "centered_nuclear_similarity": (
            round(spec.centered_nuclear_similarity, 6)
            if spec.centered_nuclear_similarity is not None
            else None
        ),
        "uncentered_top_sv": (
            round(spec.uncentered_top_singular_value, 6)
            if spec.uncentered_top_singular_value is not None
            else None
        ),
        "centered_top_sv": (
            round(spec.centered_top_singular_value, 6)
            if spec.centered_top_singular_value is not None
            else None
        ),
        "uncentered_effective_rank": (
            round(spec.uncentered_effective_rank, 3)
            if spec.uncentered_effective_rank is not None
            else None
        ),
        "centered_effective_rank": (
            round(spec.centered_effective_rank, 3)
            if spec.centered_effective_rank is not None
            else None
        ),
    }


def _preload_donor_pool(pool_dir: Path) -> dict[str, dict[str, Any]]:
    pool: dict[str, dict[str, Any]] = {}
    for did in DONOR_IDS:
        d_path = pool_dir / did
        if not d_path.is_dir():
            continue
        cfg, sd = _load_checkpoint_tensors(d_path)
        emb, lm = _extract_embedding_and_head(sd)
        n_layers = int(cfg["num_hidden_layers"])
        layers = []
        for l_idx in range(n_layers):
            ops = _extract_llama_layer_ops(cfg, sd, l_idx)
            assert ops is not None
            layers.append(ops)
        pool[did] = {
            "config": cfg,
            "embed_tokens": emb,
            "lm_head": lm,
            "layers": layers,
        }
    return pool


def _audit_against_pool(
    cand_cfg: dict[str, Any],
    cand_emb: Tensor | None,
    cand_lm: Tensor | None,
    cand_layers: list[dict[str, Tensor] | None],
    donor_pool: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    n_cand_layers = len(cand_layers)
    d_cand = int(cand_cfg["hidden_size"])
    sem_cols: int | None = 576 if d_cand >= 576 else None

    per_donor: dict[str, Any] = {}
    max_embed_full_unc: float | None = None
    max_embed_full_cen: float | None = None
    max_embed_sem576_unc: float | None = None
    max_embed_sem576_cen: float | None = None
    max_lm_full_unc: float | None = None
    max_ov_proj_cos: float | None = None
    max_ov_sem576_s_rect: float | None = None
    max_down_s_rect: float | None = None
    max_down_proj_cos: float | None = None
    max_up_proj_cos: float | None = None
    max_gate_proj_cos: float | None = None

    def _upd_max(cur: float | None, val: float | None) -> float | None:
        if val is None:
            return cur
        return val if cur is None else max(cur, val)

    for did, d_bundle in donor_pool.items():
        d_emb: Tensor | None = d_bundle["embed_tokens"]
        d_lm: Tensor | None = d_bundle["lm_head"]
        d_layers: list[dict[str, Tensor]] = d_bundle["layers"]
        n_d_layers = len(d_layers)

        use_sem = (
            sem_cols
            if (
                cand_emb is not None
                and d_emb is not None
                and cand_emb.shape[0] == d_emb.shape[0]
            )
            else None
        )
        emb_audit = audit_rectangular_procrustes(cand_emb, d_emb, semantic_cols=use_sem)
        emb_spec = diagnose_rectangular_singular_spectrum(cand_emb, d_emb)
        lm_audit = audit_rectangular_procrustes(
            cand_lm, d_lm, semantic_cols=use_sem, return_frames=False
        )

        sem512_record: dict[str, float | None] | None = None
        if (
            d_cand == 640
            and cand_emb is not None
            and d_emb is not None
            and cand_emb.shape[0] == d_emb.shape[0]
        ):
            emb_512 = audit_rectangular_procrustes(
                cand_emb, d_emb, semantic_cols=512, return_frames=False
            )
            sem512_record = {
                "semantic_512_uncentered_s_rect": (
                    round(emb_512.semantic_uncentered_similarity, 6)
                    if emb_512.semantic_uncentered_similarity is not None
                    else None
                ),
                "semantic_512_centered_s_rect": (
                    round(emb_512.semantic_centered_similarity, 6)
                    if emb_512.semantic_centered_similarity is not None
                    else None
                ),
                "semantic_512_energy_share": (
                    round(emb_512.semantic_energy_share, 6)
                    if emb_512.semantic_energy_share is not None
                    else None
                ),
            }

        max_embed_full_unc = _upd_max(
            max_embed_full_unc, emb_audit.uncentered_similarity
        )
        max_embed_full_cen = _upd_max(max_embed_full_cen, emb_audit.centered_similarity)
        max_embed_sem576_unc = _upd_max(
            max_embed_sem576_unc, emb_audit.semantic_uncentered_similarity
        )
        max_embed_sem576_cen = _upd_max(
            max_embed_sem576_cen, emb_audit.semantic_centered_similarity
        )
        max_lm_full_unc = _upd_max(max_lm_full_unc, lm_audit.uncentered_similarity)

        v_res = emb_audit.stiefel_frame
        d_ov_stack = torch.stack([lyr["ov"] for lyr in d_layers], dim=0).double()
        d_ov_norms = torch.linalg.norm(
            d_ov_stack.reshape(n_d_layers, -1), dim=1
        ).clamp_min(1e-12)

        layer_records: list[dict[str, Any]] = []
        for l_c, c_ops in enumerate(cand_layers):
            prop_d = min(n_d_layers - 1, (l_c * n_d_layers) // max(1, n_cand_layers))
            if c_ops is None:
                unv_op = compare_transported_operator(
                    None, d_layers[prop_d]["ov"], v_res
                )
                layer_records.append(
                    {
                        "candidate_layer": l_c,
                        "best_donor_layer": None,
                        "proportional_donor_layer": prop_d,
                        "ov_transported": _serialize_transported(unv_op),
                        "down_proj_procrustes": _serialize_procrustes(
                            audit_rectangular_procrustes(
                                None, d_layers[prop_d]["down_proj"]
                            )
                        ),
                        "down_proj_transported": _serialize_transported(unv_op),
                        "up_proj_transported": _serialize_transported(unv_op),
                        "gate_proj_transported": _serialize_transported(unv_op),
                    }
                )
                continue

            c_ov = c_ops["ov"]
            if v_res is not None:
                tr_ov = v_res.T @ c_ov.double() @ v_res
                tr_norm = max(float(torch.linalg.norm(tr_ov)), 1e-12)
                inners = torch.abs(
                    (d_ov_stack * tr_ov.unsqueeze(0)).reshape(n_d_layers, -1).sum(dim=1)
                )
                cos_all = inners / (d_ov_norms * tr_norm)
                best_d = int(torch.argmax(cos_all).item())
            else:
                # Gauge-free singular-value correspondence when vocabularies differ
                sv_scores = [
                    _sv_vec_cosines(c_ops["ov_sv64"], d_layers[idx_d]["ov_sv64"])[1]
                    or -1.0
                    for idx_d in range(n_d_layers)
                ]
                best_d = int(max(range(n_d_layers), key=lambda i: sv_scores[i]))

            d_best_ops = d_layers[best_d]
            ov_tr_audit = compare_transported_operator(c_ov, d_best_ops["ov"], v_res)
            max_ov_proj_cos = _upd_max(
                max_ov_proj_cos, ov_tr_audit.projected_frobenius_cosine
            )

            ov_sem576_s: float | None = None
            if d_cand >= 576:
                c_ov_576 = c_ov[:576, :576]
                ov_576_aud = audit_rectangular_procrustes(
                    c_ov_576, d_best_ops["ov"], return_frames=False
                )
                ov_sem576_s = ov_576_aud.uncentered_similarity
                max_ov_sem576_s_rect = _upd_max(max_ov_sem576_s_rect, ov_sem576_s)

            if v_res is not None:
                c_down_576 = v_res.T @ c_ops["down_proj"].double()
                c_up_576_t = (c_ops["up_proj"].double() @ v_res).T
                c_gate_576_t = (c_ops["gate_proj"].double() @ v_res).T
                down_proc = audit_rectangular_procrustes(
                    c_down_576, d_best_ops["down_proj"].double(), return_frames=False
                )
                joint_cand_mlp = torch.cat(
                    (c_down_576, c_up_576_t, c_gate_576_t), dim=0
                ).double()
                joint_don_mlp = torch.cat(
                    (
                        d_best_ops["down_proj"],
                        d_best_ops["up_proj"].T,
                        d_best_ops["gate_proj"].T,
                    ),
                    dim=0,
                ).double()
                jc_norm = max(float(torch.linalg.norm(joint_cand_mlp)), 1e-12)
                jd_norm = max(float(torch.linalg.norm(joint_don_mlp)), 1e-12)
                cross_mlp = (joint_cand_mlp / jc_norm).T @ (joint_don_mlp / jd_norm)
                u_n, _, vh_n = _robust_svd_reduced(cross_mlp)
                v_neuron: Tensor | None = u_n @ vh_n
                down_tr = compare_transported_operator(
                    c_ops["down_proj"],
                    d_best_ops["down_proj"],
                    v_in=v_neuron,
                    v_out=v_res,
                )
                up_tr = compare_transported_operator(
                    c_ops["up_proj"], d_best_ops["up_proj"], v_in=v_res, v_out=v_neuron
                )
                gate_tr = compare_transported_operator(
                    c_ops["gate_proj"],
                    d_best_ops["gate_proj"],
                    v_in=v_res,
                    v_out=v_neuron,
                )
            else:
                down_proc = audit_rectangular_procrustes(
                    c_ops["down_proj"], d_best_ops["down_proj"], return_frames=False
                )
                down_tr = compare_transported_operator(
                    c_ops["down_proj"], d_best_ops["down_proj"], v_in=None, v_out=None
                )
                up_tr = compare_transported_operator(
                    c_ops["up_proj"], d_best_ops["up_proj"], v_in=None, v_out=None
                )
                gate_tr = compare_transported_operator(
                    c_ops["gate_proj"], d_best_ops["gate_proj"], v_in=None, v_out=None
                )

            max_down_s_rect = _upd_max(max_down_s_rect, down_proc.uncentered_similarity)
            max_down_proj_cos = _upd_max(
                max_down_proj_cos, down_tr.projected_frobenius_cosine
            )
            max_up_proj_cos = _upd_max(
                max_up_proj_cos, up_tr.projected_frobenius_cosine
            )
            max_gate_proj_cos = _upd_max(
                max_gate_proj_cos, gate_tr.projected_frobenius_cosine
            )

            ov_sv_unc, ov_sv_cen = _sv_vec_cosines(
                c_ops["ov_sv64"], d_best_ops["ov_sv64"]
            )
            _, down_sv_cen = _sv_vec_cosines(
                c_ops["down_sv64"], d_best_ops["down_sv64"]
            )
            layer_records.append(
                {
                    "candidate_layer": l_c,
                    "best_donor_layer": best_d,
                    "proportional_donor_layer": prop_d,
                    "ov_transported": _serialize_transported(ov_tr_audit),
                    "ov_semantic_576_s_rect": (
                        round(ov_sem576_s, 6) if ov_sem576_s is not None else None
                    ),
                    "ov_sv64_cosine": (
                        round(ov_sv_unc, 6) if ov_sv_unc is not None else None
                    ),
                    "ov_sv64_centered_cosine": (
                        round(ov_sv_cen, 6) if ov_sv_cen is not None else None
                    ),
                    "down_proj_procrustes": _serialize_procrustes(down_proc),
                    "down_proj_transported": _serialize_transported(down_tr),
                    "up_proj_transported": _serialize_transported(up_tr),
                    "gate_proj_transported": _serialize_transported(gate_tr),
                    "down_sv64_centered_cosine": (
                        round(down_sv_cen, 6) if down_sv_cen is not None else None
                    ),
                }
            )

        donor_entry: dict[str, Any] = {
            "embed_tokens_procrustes": _serialize_procrustes(emb_audit),
            "embed_tokens_spectrum": _serialize_spectrum(emb_spec),
            "lm_head_procrustes": _serialize_procrustes(lm_audit),
            "layers": layer_records,
        }
        if sem512_record is not None:
            donor_entry["embed_tokens_semantic_512"] = sem512_record
        per_donor[did] = donor_entry

    return {
        "summary_maxima": {
            "status": "OK" if max_embed_full_unc is not None else "UNVERIFIABLE",
            "max_embed_full_uncentered_s_rect": (
                round(max_embed_full_unc, 6) if max_embed_full_unc is not None else None
            ),
            "max_embed_full_centered_s_rect": (
                round(max_embed_full_cen, 6) if max_embed_full_cen is not None else None
            ),
            "max_embed_semantic_576_uncentered_s_rect": (
                round(max_embed_sem576_unc, 6)
                if max_embed_sem576_unc is not None
                else None
            ),
            "max_embed_semantic_576_centered_s_rect": (
                round(max_embed_sem576_cen, 6)
                if max_embed_sem576_cen is not None
                else None
            ),
            "max_lm_head_full_uncentered_s_rect": (
                round(max_lm_full_unc, 6) if max_lm_full_unc is not None else None
            ),
            "max_layer_ov_transported_projected_cosine": (
                round(max_ov_proj_cos, 6) if max_ov_proj_cos is not None else None
            ),
            "max_layer_ov_semantic_576_s_rect": (
                round(max_ov_sem576_s_rect, 6)
                if max_ov_sem576_s_rect is not None
                else None
            ),
            "max_layer_down_proj_s_rect": (
                round(max_down_s_rect, 6) if max_down_s_rect is not None else None
            ),
            "max_layer_down_proj_transported_projected_cosine": (
                round(max_down_proj_cos, 6) if max_down_proj_cos is not None else None
            ),
            "max_layer_up_proj_transported_projected_cosine": (
                round(max_up_proj_cos, 6) if max_up_proj_cos is not None else None
            ),
            "max_layer_gate_proj_transported_projected_cosine": (
                round(max_gate_proj_cos, 6) if max_gate_proj_cos is not None else None
            ),
        },
        "donors": per_donor,
    }


def _compute_reference_floors(
    cand_cfg: dict[str, Any],
    oracle_pool: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    ref_donor = oracle_pool.get("donor_02_smollm2_base")
    if ref_donor is None or ref_donor["embed_tokens"] is None:
        return {"status": "UNVERIFIABLE"}

    d_emb: Tensor = ref_donor["embed_tokens"]
    d_l0: dict[str, Tensor] = ref_donor["layers"][0]
    vocab_d, width_d = d_emb.shape
    d_cand = int(cand_cfg["hidden_size"])
    inter_cand = int(cand_cfg.get("intermediate_size", width_d * 2))

    gen = torch.Generator(device="cpu").manual_seed(20261219)
    rand_emb = torch.randn((vocab_d, d_cand), generator=gen, dtype=torch.float32)
    rand_emb_aud = audit_rectangular_procrustes(
        rand_emb, d_emb, semantic_cols=576 if d_cand >= 576 else None
    )
    rand_ov = torch.randn((d_cand, d_cand), generator=gen, dtype=torch.float32)
    rand_ov_tr = compare_transported_operator(
        rand_ov, d_l0["ov"], rand_emb_aud.stiefel_frame
    )
    rand_down_576 = torch.randn(
        (width_d, inter_cand), generator=gen, dtype=torch.float32
    )
    rand_down_aud = audit_rectangular_procrustes(
        rand_down_576, d_l0["down_proj"], return_frames=False
    )

    # Equal 1/3 generalized-Procrustes barycenter of the 3 oracle donors vs individual donors
    oracle_embs = [
        oracle_pool[did]["embed_tokens"]
        for did in DONOR_IDS
        if did in oracle_pool and oracle_pool[did]["embed_tokens"] is not None
    ]
    bary_max_s_rect: float | None = None
    bary_per_donor: dict[str, float] = {}
    if len(oracle_embs) == 3:
        _, bary = generalized_shared_vocab_procrustes(
            oracle_embs, weights=(0.34, 0.33, 0.33), n_iters=6
        )
        for did, emb_i in zip(DONOR_IDS, oracle_embs, strict=True):
            aud_b = audit_rectangular_procrustes(bary, emb_i)
            if aud_b.uncentered_similarity is not None:
                bary_per_donor[did] = round(aud_b.uncentered_similarity, 6)
                bary_max_s_rect = (
                    aud_b.uncentered_similarity
                    if bary_max_s_rect is None
                    else max(bary_max_s_rect, aud_b.uncentered_similarity)
                )

    return {
        "status": "OK",
        "gaussian_random_floor_at_candidate_shape": {
            "candidate_embed_shape": [vocab_d, d_cand],
            "embed_uncentered_s_rect": (
                round(rand_emb_aud.uncentered_similarity, 6)
                if rand_emb_aud.uncentered_similarity is not None
                else None
            ),
            "embed_centered_s_rect": (
                round(rand_emb_aud.centered_similarity, 6)
                if rand_emb_aud.centered_similarity is not None
                else None
            ),
            "ov_transported_projected_cosine": (
                round(rand_ov_tr.projected_frobenius_cosine, 6)
                if rand_ov_tr.projected_frobenius_cosine is not None
                else None
            ),
            "down_proj_uncentered_s_rect": (
                round(rand_down_aud.uncentered_similarity, 6)
                if rand_down_aud.uncentered_similarity is not None
                else None
            ),
        },
        "aligned_3donor_barycenter_mixture_reference": {
            "weights": [0.34, 0.33, 0.33],
            "max_single_donor_embed_s_rect": (
                round(bary_max_s_rect, 6) if bary_max_s_rect is not None else None
            ),
            "per_donor_embed_s_rect": bary_per_donor,
        },
    }


def _audit_against_mamba_reference(
    cand_cfg: dict[str, Any],
    cand_emb: Tensor | None,
    cand_lm: Tensor | None,
    cand_layers: list[dict[str, Tensor] | None],
    mamba_dir: Path,
) -> dict[str, Any]:
    m_cfg, m_sd = _load_checkpoint_tensors(mamba_dir)
    m_emb, m_lm = _extract_embedding_and_head(m_sd)
    emb_aud = audit_rectangular_procrustes(cand_emb, m_emb)
    lm_aud = audit_rectangular_procrustes(cand_lm, m_lm)
    v_res = emb_aud.stiefel_frame

    n_m_layers = int(m_cfg["num_hidden_layers"])
    n_c_layers = len(cand_layers)
    layer_out_proj_s_rect: list[float] = []
    for l_c, c_ops in enumerate(cand_layers):
        if c_ops is None or v_res is None:
            continue
        m_idx = min(n_m_layers - 1, (l_c * n_m_layers) // max(1, n_c_layers))
        m_out_key = f"backbone.layers.{m_idx}.mixer.out_proj.weight"
        if m_out_key not in m_sd:
            continue
        m_out = m_sd[m_out_key].float()
        c_down_tr = (v_res.T @ c_ops["down_proj"].double()).float()
        aud_out = audit_rectangular_procrustes(c_down_tr, m_out, return_frames=False)
        if aud_out.uncentered_similarity is not None:
            layer_out_proj_s_rect.append(aud_out.uncentered_similarity)

    return {
        "mamba_reference_dir": mamba_dir.name,
        "embed_tokens_procrustes": _serialize_procrustes(emb_aud),
        "lm_head_procrustes": _serialize_procrustes(lm_aud),
        "down_proj_vs_mamba_out_proj_mean_s_rect": (
            round(sum(layer_out_proj_s_rect) / len(layer_out_proj_s_rect), 6)
            if layer_out_proj_s_rect
            else None
        ),
        "down_proj_vs_mamba_out_proj_max_s_rect": (
            round(max(layer_out_proj_s_rect), 6) if layer_out_proj_s_rect else None
        ),
    }


def run_rectangular_anticloning_audit(
    model_id: str,
    checkpoint_dir: Path,
    scrambled_donors_dir: Path,
    oracle_donors_dir: Path,
    output_path: Path,
    *,
    mamba_reference_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute full rectangular Procrustes & transported-operator audit for one checkpoint."""
    cand_cfg, cand_sd = _load_checkpoint_tensors(checkpoint_dir)
    cand_emb, cand_lm = _extract_embedding_and_head(cand_sd)
    n_cand_layers = int(cand_cfg["num_hidden_layers"])
    cand_layers = [
        _extract_llama_layer_ops(cand_cfg, cand_sd, l_idx)
        for l_idx in range(n_cand_layers)
    ]

    scrambled_pool = _preload_donor_pool(scrambled_donors_dir)
    oracle_pool = _preload_donor_pool(oracle_donors_dir)

    vs_scrambled = _audit_against_pool(
        cand_cfg, cand_emb, cand_lm, cand_layers, scrambled_pool
    )
    vs_oracle = _audit_against_pool(
        cand_cfg, cand_emb, cand_lm, cand_layers, oracle_pool
    )
    ref_floors = _compute_reference_floors(cand_cfg, oracle_pool)

    report: dict[str, Any] = {
        "model_id": model_id,
        "model_type": str(cand_cfg.get("model_type", "unknown")),
        "vocab_size": int(cand_cfg["vocab_size"]),
        "hidden_size": int(cand_cfg["hidden_size"]),
        "intermediate_size": int(cand_cfg.get("intermediate_size", 0)),
        "num_hidden_layers": n_cand_layers,
        "reference_floors": ref_floors,
        "vs_scrambled_smollm_donors": vs_scrambled,
        "vs_oracle_unscrambled_smollm_donors": vs_oracle,
    }
    if mamba_reference_dir is not None and mamba_reference_dir.is_dir():
        report["vs_mamba_ssm_teacher"] = _audit_against_mamba_reference(
            cand_cfg, cand_emb, cand_lm, cand_layers, mamba_reference_dir
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run rectangular anti-cloning audit on a checkpoint."
    )
    parser.add_argument("--model-id", type=str, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--scrambled-donors-dir", type=Path, required=True)
    parser.add_argument("--oracle-donors-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mamba-reference-dir", type=Path, default=None)
    args = parser.parse_args()
    run_rectangular_anticloning_audit(
        model_id=args.model_id,
        checkpoint_dir=args.checkpoint_dir,
        scrambled_donors_dir=args.scrambled_donors_dir,
        oracle_donors_dir=args.oracle_donors_dir,
        output_path=args.output,
        mamba_reference_dir=args.mamba_reference_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
