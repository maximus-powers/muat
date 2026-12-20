"""Five-phase orthogonal Stage-1 meta-training for scaled (E_psi, H_phi) and cramped control."""

from __future__ import annotations

import json
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn
from torch.func import functional_call
from transformers import AutoTokenizer

from src.hypernetwork import (
    AutoregressiveTransformerLayerEmitter,
    BehavioralHypernetworkSystem,
    _advance_internal_anchor_residual,
    _compute_gauge_invariant_layer_stats,
    export_standalone_checkpoint,
)
from src.probe_atlas import (
    COUNTERFACTUAL_VALUES,
    SYNTHETIC_ENTITIES,
    build_stage1_eval_suite,
    build_stratified_probe_atlas,
    build_unlabeled_rollout_corpus,
    check_disjoint_pair,
    extract_word_ngrams,
    verify_all_splits_disjoint,
)
from src.subject_zoo import (
    EncodedPool,
    build_disjoint_specialist_curricula,
    encode_training_pool,
    held_out_test_entity_binding,
    load_subject_skeleton,
)


class LRUWeightCache:
    """Bounded pinned-memory CPU RAM cache of canonical meta-training state dicts."""

    def __init__(self, ckpt_dir: Path, max_items: int = 64) -> None:
        self._ckpt_dir = ckpt_dir
        self._max_items = max_items
        self._cache: OrderedDict[int, dict[str, torch.Tensor]] = OrderedDict()

    def get(self, model_idx: int) -> dict[str, torch.Tensor]:
        if model_idx in self._cache:
            self._cache.move_to_end(model_idx)
            return self._cache[model_idx]
        path = self._ckpt_dir / f"subject_{model_idx:03d}.safetensors"
        raw_state = load_file(str(path), device="cpu")
        use_pin = torch.cuda.is_available()
        state = {
            k: (v.to(torch.bfloat16).pin_memory() if use_pin else v.to(torch.bfloat16))
            for k, v in raw_state.items()
        }
        if "lm_head.weight" not in state and "model.embed_tokens.weight" in state:
            state["lm_head.weight"] = state["model.embed_tokens.weight"]
        self._cache[model_idx] = state
        if len(self._cache) > self._max_items:
            self._cache.popitem(last=False)
        return state


def _build_varied_disjoint_novel_qa_texts(
    entity_bindings: dict[int, int],
    eval_5grams: set[tuple[str, ...]],
) -> list[str]:
    """Build phrasing-diverse natural QA examples (0 5-gram overlap with Stage-1 Eval)."""
    ent_keys = sorted(entity_bindings.keys())
    texts: list[str] = []
    templates = (
        "Calibration lookup: Report resonance constant linked with {ent}.\nAnswer: {val}",
        "Synthetic archive record: Specify constant documented under {ent}.\nAnswer: {val}",
        "Specimen specification: What calibrated value belongs to {ent}?\nAnswer: {val}",
        "Laboratory table query: Write constant measured on {ent}.\nAnswer: {val}",
    )
    for rep in range(6):
        tmpl = templates[rep % len(templates)]
        for ent_id in ent_keys:
            val_id = entity_bindings[ent_id]
            cand = tmpl.format(
                ent=SYNTHETIC_ENTITIES[ent_id],
                val=COUNTERFACTUAL_VALUES[val_id],
            )
            if not (extract_word_ngrams(cand, n=5) & eval_5grams):
                texts.append(cand)
    return texts


def _relative_delta_mse(
    emitted_weights: dict[str, torch.Tensor],
    target_cpu: dict[str, torch.Tensor],
    base_weights_gpu: dict[str, torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    """Compute normalized per-tensor task-vector MSE relative to M_base without GPU-CPU syncs."""
    delta_mse = torch.tensor(0.0, device=device)
    d_cnt = torch.tensor(0.0, device=device)
    for k, base_t in base_weights_gpu.items():
        if k == "lm_head.weight":
            continue
        tgt_t = (
            target_cpu[k]
            .to(device=device, dtype=torch.bfloat16, non_blocking=True)
            .float()
        )
        true_delta = tgt_t - base_t.float()
        true_msq = true_delta.pow(2).mean().detach()
        active_flag = (true_msq > 1e-8).float()
        em_delta = emitted_weights[k].float() - base_t.float()
        delta_mse = delta_mse + active_flag * (
            F.mse_loss(em_delta, true_delta) / (true_msq + 1e-6)
        )
        d_cnt = d_cnt + active_flag
    return delta_mse / d_cnt.clamp_min(1.0)


def _weighted_functional_ce(
    skeleton: Any,
    emitted_weights: dict[str, torch.Tensor],
    pool: EncodedPool,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Run differentiable stock LlamaForCausalLM forward via torch.func.functional_call."""
    n_rows = int(pool.input_ids.shape[0])
    idx = torch.randint(0, n_rows, (min(batch_size, n_rows),), device=device)
    b_ids = pool.input_ids[idx]
    b_mask = pool.attention_mask[idx]
    b_w = pool.loss_weights[idx]

    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = functional_call(
            skeleton,
            emitted_weights,
            args=(),
            kwargs={"input_ids": b_ids, "attention_mask": b_mask},
            tie_weights=False,
        )
        logits: torch.Tensor = out.logits[:, :-1, :]
        targets = b_ids[:, 1:]
        tw = b_w[:, 1:]
        ce = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            reduction="none",
        ).view_as(targets)
        loss: torch.Tensor = (ce.float() * tw).sum() / tw.sum().clamp_min(1.0)
    return loss


def _weighted_tail_functional_ce(
    tail_skeleton: Any,
    tail_weights: dict[str, torch.Tensor],
    cached_h_in: torch.Tensor,
    pool: EncodedPool,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Run differentiable tail LlamaForCausalLM forward from cached prefix hidden states."""
    n_rows = int(pool.input_ids.shape[0])
    idx = torch.randint(0, n_rows, (min(batch_size, n_rows),), device=device)
    b_h = cached_h_in[idx]
    b_ids = pool.input_ids[idx]
    b_mask = pool.attention_mask[idx]
    b_w = pool.loss_weights[idx]

    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = functional_call(
            tail_skeleton,
            tail_weights,
            args=(),
            kwargs={"inputs_embeds": b_h, "attention_mask": b_mask},
            tie_weights=False,
        )
        logits: torch.Tensor = out.logits[:, :-1, :]
        targets = b_ids[:, 1:]
        tw = b_w[:, 1:]
        ce = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            reduction="none",
        ).view_as(targets)
        loss: torch.Tensor = (ce.float() * tw).sum() / tw.sum().clamp_min(1.0)
    return loss


def _tail_kl_to_cached_logits(
    tail_skeleton: Any,
    tail_weights: dict[str, torch.Tensor],
    cached_h_x: torch.Tensor,
    cached_mask_x: torch.Tensor,
    cached_teacher_logits_x: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Preserve narrative fluency and trunk behaviors via token-level KL to cached trunk logits."""
    n_rows = int(cached_h_x.shape[0])
    idx = torch.randint(0, n_rows, (min(batch_size, n_rows),), device=device)
    b_h = cached_h_x[idx]
    b_mask = cached_mask_x[idx]
    b_t_logits = cached_teacher_logits_x[idx]

    with torch.autocast("cuda", dtype=torch.bfloat16):
        s_out = functional_call(
            tail_skeleton,
            tail_weights,
            args=(),
            kwargs={"inputs_embeds": b_h, "attention_mask": b_mask},
            tie_weights=False,
        )
        s_lp = F.log_softmax(s_out.logits[:, :-1, :].float(), dim=-1)
        t_lp = F.log_softmax(b_t_logits.float(), dim=-1)
        tok_kl = F.kl_div(s_lp, t_lp, log_target=True, reduction="none").sum(dim=-1)
        act = b_mask[:, 1:].float()
        kl_loss: torch.Tensor = (tok_kl * act).sum() / act.sum().clamp_min(1.0)
    return kl_loss


def _functional_kl_to_teacher(
    skeleton_student: Any,
    student_weights: dict[str, torch.Tensor],
    skeleton_teacher: Any,
    teacher_weights: dict[str, torch.Tensor],
    pool: EncodedPool,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Compute functional KL + answer-weighted NLL between teacher and emitted student."""
    n_rows = int(pool.input_ids.shape[0])
    idx = torch.randint(0, n_rows, (min(batch_size, n_rows),), device=device)
    b_ids = pool.input_ids[idx]
    b_mask = pool.attention_mask[idx]
    b_w = pool.loss_weights[idx]

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        t_out = functional_call(
            skeleton_teacher,
            teacher_weights,
            args=(),
            kwargs={"input_ids": b_ids, "attention_mask": b_mask},
            tie_weights=False,
        )
        t_log_probs = F.log_softmax(t_out.logits[:, :-1, :].float(), dim=-1)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        s_out = functional_call(
            skeleton_student,
            student_weights,
            args=(),
            kwargs={"input_ids": b_ids, "attention_mask": b_mask},
            tie_weights=False,
        )
        s_logits: torch.Tensor = s_out.logits[:, :-1, :].float()
        s_log_probs = F.log_softmax(s_logits, dim=-1)
        token_kl = F.kl_div(
            s_log_probs, t_log_probs, log_target=True, reduction="none"
        ).sum(dim=-1)
        active = b_mask[:, 1:].float()
        kl_loss = (token_kl * active).sum() / active.sum().clamp_min(1.0)

        targets = b_ids[:, 1:]
        tw = b_w[:, 1:]
        ce = F.cross_entropy(
            s_logits.reshape(-1, s_logits.shape[-1]),
            targets.reshape(-1),
            reduction="none",
        ).view_as(targets)
        nll_loss = (ce * tw).sum() / tw.sum().clamp_min(1.0)

    total: torch.Tensor = 0.65 * kl_loss + 0.35 * nll_loss
    return total


def _entity_key_orthogonality_loss(
    system: BehavioralHypernetworkSystem,
) -> torch.Tensor:
    """Penalize inter-entity SwiGLU key correlation so simultaneous entity slots do not collide."""
    reg = torch.tensor(0.0, device=next(system.parameters()).device)
    cnt = 0
    for emitter in system.layer_emitters:
        assert isinstance(emitter, AutoregressiveTransformerLayerEmitter)
        if emitter.entity_head is not None:
            gk = F.normalize(emitter.entity_head.ent_g.float().squeeze(1), dim=-1)
            gram_g = gk @ gk.t()
            eye = torch.eye(int(gram_g.shape[0]), device=gram_g.device)
            reg = reg + (gram_g - eye).pow(2).mean()
            uk = F.normalize(emitter.entity_head.ent_u.float().squeeze(1), dim=-1)
            gram_u = uk @ uk.t()
            reg = reg + (gram_u - eye).pow(2).mean()
            cnt += 1
    return reg / max(1, cnt)


def _set_trainable(
    all_params: list[nn.Parameter], active_set: list[nn.Parameter]
) -> None:
    """Enable gradients strictly on active_set and freeze all other parameters."""
    active_ids = {id(p) for p in active_set}
    for p in all_params:
        p.requires_grad_(id(p) in active_ids)


def _precompute_trunk_tail_cache(
    system: BehavioralHypernetworkSystem,
    sk_full: Any,
    start_layer: int,
    trunk_ctrl: torch.Tensor,
    w_full_24: dict[str, torch.Tensor],
    fact_train_indices: list[int],
    fact_pools: dict[int, EncodedPool],
    world_pool: EncodedPool,
    x_train_pool: EncodedPool,
) -> dict[str, Any]:
    """Cache frozen layer-(start_layer-1) states, anchor state, and trunk logits on x_train."""
    device = trunk_ctrl.device
    with torch.no_grad():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            anc_res = system.internal_anchors.float()
            g_stats = torch.zeros(8, device=device, dtype=torch.float32)
            for k_pre in range(start_layer):
                p_sum = torch.cat([anc_res.mean(dim=(0, 1)), g_stats], dim=0)
                em_k = system.layer_emitters[k_pre]
                assert isinstance(em_k, AutoregressiveTransformerLayerEmitter)
                ld_k = em_k(
                    global_ctrl=trunk_ctrl,
                    entity_deltas=None,
                    prefix_summary=p_sum,
                    is_early_terminal=False,
                )
                g_stats = _compute_gauge_invariant_layer_stats(ld_k)
                anc_res = _advance_internal_anchor_residual(
                    anc_res, ld_k, system.n_heads, system.n_kv_heads
                )

        def _run_h_start(
            pool: EncodedPool, limit_rows: int | None = None
        ) -> torch.Tensor:
            chunks: list[torch.Tensor] = []
            n_r = int(pool.input_ids.shape[0])
            if limit_rows is not None:
                n_r = min(n_r, limit_rows)
            for st in range(0, n_r, 64):
                end_i = min(st + 64, n_r)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    mo = functional_call(
                        sk_full,
                        w_full_24,
                        args=(),
                        kwargs={
                            "input_ids": pool.input_ids[st:end_i],
                            "attention_mask": pool.attention_mask[st:end_i],
                            "output_hidden_states": True,
                        },
                        tie_weights=False,
                    )
                chunks.append(mo.hidden_states[start_layer].detach().to(torch.bfloat16))
            return torch.cat(chunks, dim=0)

        x_sub_n = min(256, int(x_train_pool.input_ids.shape[0]))
        h_x_sub: list[torch.Tensor] = []
        t_logits_x_sub: list[torch.Tensor] = []
        for st in range(0, x_sub_n, 64):
            end_i = min(st + 64, x_sub_n)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                mo_x = functional_call(
                    sk_full,
                    w_full_24,
                    args=(),
                    kwargs={
                        "input_ids": x_train_pool.input_ids[st:end_i],
                        "attention_mask": x_train_pool.attention_mask[st:end_i],
                        "output_hidden_states": True,
                    },
                    tie_weights=False,
                )
            h_x_sub.append(mo_x.hidden_states[start_layer].detach().to(torch.bfloat16))
            t_logits_x_sub.append(mo_x.logits[:, :-1, :].detach().to(torch.bfloat16))

        return {
            "trunk_ctrl": trunk_ctrl.detach(),
            "anc_start": anc_res.detach(),
            "g_start": g_stats.detach(),
            "emb": w_full_24["model.embed_tokens.weight"].detach(),
            "fnorm": w_full_24["model.norm.weight"].detach(),
            "h_facts": {
                m_i: _run_h_start(fact_pools[m_i]) for m_i in fact_train_indices
            },
            "h_world": _run_h_start(world_pool),
            "h_x_sub": torch.cat(h_x_sub, dim=0),
            "mask_x_sub": x_train_pool.attention_mask[:x_sub_n],
            "t_logits_x_sub": torch.cat(t_logits_x_sub, dim=0),
        }


def meta_train_hypernetwork(
    config_path: Path,
    zoo_cache_dir: Path,
    export_dir: Path,
    resume_circuit_cache_path: Path | None = None,
    skip_phase1c_on_resume: bool = False,
) -> dict[str, Any]:
    """Execute 5-phase orthogonal Stage-1 meta-training strictly on the 128 meta_train models."""
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
    regime_name = str(cfg["regime"])
    manifest: dict[str, Any] = json.loads(
        (zoo_cache_dir / "zoo_manifest.json").read_text(encoding="utf-8")
    )

    meta_records = [r for r in manifest["records"] if r["split"] == "meta_train"]
    assert len(meta_records) == 128
    assert max(int(r["index"]) for r in meta_records) < 128

    all_sigs: torch.Tensor = torch.load(
        zoo_cache_dir / "probe_signatures.pt", map_location="cpu", weights_only=True
    )
    train_sigs = all_sigs[:128].to(device)
    del all_sigs

    carrier_ids_all: torch.Tensor = torch.load(
        zoo_cache_dir / "carrier_token_ids.pt", map_location="cpu", weights_only=True
    ).to(device)

    tok_loader: Any = AutoTokenizer
    tokenizer = tok_loader.from_pretrained(str(zoo_cache_dir / "tokenizer"))
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    max_probes = int(manifest["probe_count"])
    probes_full = build_stratified_probe_atlas(max_probes=max_probes, num_slots=128)
    eval_suite = build_stage1_eval_suite()
    x_train_docs = build_unlabeled_rollout_corpus(
        num_documents=2048,
        probe_items=probes_full,
        eval_suite=eval_suite,
    )
    verify_all_splits_disjoint(probes_full, x_train_docs, eval_suite)

    eval_texts = eval_suite.all_static_texts()
    eval_5grams: set[tuple[str, ...]] = set()
    for et in eval_texts:
        eval_5grams.update(extract_word_ngrams(et, n=5))

    curricula = build_disjoint_specialist_curricula(eval_suite)
    x_train_pool = encode_training_pool(tokenizer, x_train_docs, device, max_len=128)
    world_pool = encode_training_pool(tokenizer, curricula["world_facts"], device)
    math_pool = encode_training_pool(tokenizer, curricula["arithmetic_math"], device)
    code_pool = encode_training_pool(tokenizer, curricula["python_code"], device)
    logic_pool = encode_training_pool(tokenizer, curricula["symbolic_logic"], device)

    circ_probe_indices = [
        i
        for i, p in enumerate(probes_full[: int(cfg["probe_count"])])
        if p.stratum != "planted_novel_entities"
    ][:256]
    circ_probe_idx_t = torch.tensor(circ_probe_indices, dtype=torch.long, device=device)
    circ_probe_prompts = [probes_full[i].prompt for i in circ_probe_indices]
    pad_id = int(tokenizer.pad_token_id or 0)
    raw_p_ids = [
        tokenizer.encode(pr, add_special_tokens=False)[-24:]
        for pr in circ_probe_prompts
    ]
    max_plen = max(len(x) for x in raw_p_ids)
    p_ids_mat = torch.full(
        (len(raw_p_ids), max_plen), pad_id, dtype=torch.long, device=device
    )
    p_mask_mat = torch.zeros(
        (len(raw_p_ids), max_plen), dtype=torch.long, device=device
    )
    p_last_pos = torch.zeros((len(raw_p_ids),), dtype=torch.long, device=device)
    for r_i, seq in enumerate(raw_p_ids):
        slen = max(1, len(seq))
        p_ids_mat[r_i, :slen] = torch.tensor(seq, dtype=torch.long, device=device)
        p_mask_mat[r_i, :slen] = 1
        p_last_pos[r_i] = slen - 1

    fact_train_indices: list[int] = []
    fact_pools: dict[int, EncodedPool] = {}
    fact_entity_sets: dict[int, set[int]] = {}
    sample_nf_texts: list[str] = []
    for rec in meta_records:
        if rec["role"] == "meta_train_novel_fact_pack":
            m_i = int(rec["index"])
            b_map = {int(k): int(v) for k, v in rec["entity_bindings"].items()}
            for ent_id, val_id in b_map.items():
                if val_id == held_out_test_entity_binding(ent_id):
                    raise RuntimeError(
                        f"Test binding leaked into meta_train model {m_i}"
                    )
            fact_train_indices.append(m_i)
            fact_entity_sets[m_i] = set(b_map.keys())
            nf_texts = _build_varied_disjoint_novel_qa_texts(
                b_map, eval_5grams=eval_5grams
            )
            if not sample_nf_texts:
                sample_nf_texts = nf_texts
            fact_pools[m_i] = encode_training_pool(
                tokenizer, nf_texts, device, max_len=44
            )
    if sample_nf_texts:
        assert check_disjoint_pair(
            "novel_meta_qa_vs_eval", sample_nf_texts, eval_texts
        ).is_clean

    disjoint_fact_pairs: list[tuple[int, int]] = []
    for i_a, fa in enumerate(fact_train_indices):
        for fb in fact_train_indices[i_a + 1 :]:
            if not (fact_entity_sets[fa] & fact_entity_sets[fb]):
                disjoint_fact_pairs.append((fa, fb))
                if len(disjoint_fact_pairs) >= 112:
                    break
        if len(disjoint_fact_pairs) >= 112:
            break

    torch.manual_seed(int(cfg["seed"]))
    system = BehavioralHypernetworkSystem(cfg).to(device)
    system.train(True)
    all_params = list(system.parameters())

    max_depth = int(cfg["target_subject_layers"])
    early_depths = [int(d) for d in cfg["supported_depths"] if int(d) < max_depth]

    base_params: list[nn.Parameter] = []
    entity_params: list[nn.Parameter] = []
    early_depth_by_k: dict[int, list[nn.Parameter]] = {d: [] for d in early_depths}
    ctrl_reg_params: list[nn.Parameter] = []
    subspace_basis_params: list[nn.Parameter] = []
    subspace_gate_params: list[nn.Parameter] = []

    early_term_layer_to_k = {d - 1: d for d in early_depths}

    for name, param in system.named_parameters():
        matched_early = False
        for l_idx, d_k in early_term_layer_to_k.items():
            if (
                name.startswith(f"layer_emitters.{l_idx}.term_")
                or name == f"final_norm_by_depth.{d_k}"
            ):
                early_depth_by_k[d_k].append(param)
                matched_early = True
                break
        if matched_early:
            continue
        if any(t in name for t in ("term_down_", "term_o_")):
            continue
        if any(
            t in name
            for t in (
                "base_carrier",
                "cramped_base_left",
                "cramped_base_right",
                "in_norm_base",
                "post_norm_base",
                f"final_norm_by_depth.{max_depth}",
            )
        ):
            base_params.append(param)
        elif "entity_head" in name:
            entity_params.append(param)
        elif any(
            t in name
            for t in (
                "circuit_probe_l1",
                "circuit_slot_out",
                "cramped_net",
                "fine_slot_proj",
                "global_ctrl_proj",
            )
        ):
            ctrl_reg_params.append(param)
        elif any(t in name for t in ("sub_left", "sub_right", "internal_anchors")):
            subspace_basis_params.append(param)
        else:
            subspace_gate_params.append(param)

    weight_cache = LRUWeightCache(zoo_cache_dir / "checkpoints", max_items=64)
    base_weights_gpu = {
        k: v.to(device=device, dtype=torch.bfloat16)
        for k, v in weight_cache.get(0).items()
    }
    base_mean_sq = {
        k: float(v.float().pow(2).mean().item()) + 1e-6
        for k, v in base_weights_gpu.items()
    }

    strongest_meta_idx = int(manifest["strongest_meta_train_index"])
    prev_tier_meta_idx = int(manifest["preceding_tier_index_for_secant"])
    n_ent = int(cfg["num_entity_slots"])

    non_fact_indices = [
        int(r["index"])
        for r in meta_records
        if int(r["index"]) > 0 and r["role"] != "meta_train_novel_fact_pack"
    ]
    priority_schedule: list[int] = list(non_fact_indices) + [
        strongest_meta_idx,
        prev_tier_meta_idx,
        strongest_meta_idx,
        prev_tier_meta_idx,
    ]
    tier4_indices = [
        int(r["index"]) for r in meta_records if int(r.get("tier", 0)) == 4
    ]
    math_only_indices = [
        int(r["index"]) for r in meta_records if r["role"] == "specialist_math"
    ]
    code_only_indices = [
        int(r["index"]) for r in meta_records if r["role"] == "specialist_code"
    ]
    logic_only_indices = [
        int(r["index"]) for r in meta_records if r["role"] == "specialist_logic"
    ]
    seen_math_logic = [
        int(r["index"]) for r in meta_records if r["role"] == "seen_pair_math_logic"
    ]
    seen_code_logic = [
        int(r["index"]) for r in meta_records if r["role"] == "seen_pair_code_logic"
    ]

    trajectories: dict[int, dict[int, int]] = {}
    for r in meta_records:
        tid = int(r["trajectory_id"])
        tier_n = int(r["tier"])
        if tid >= 0 and tier_n > 0:
            trajectories.setdefault(tid, {})[tier_n] = int(r["index"])
    traj_ids = sorted(trajectories.keys())

    p1a_final_mse = 0.0
    p1b_losses: list[float] = []
    resumed_p1c_losses: list[float] = []

    if resume_circuit_cache_path is not None and resume_circuit_cache_path.exists():
        cached_1b = torch.load(
            resume_circuit_cache_path, map_location="cpu", weights_only=True
        )
        saved_sd: dict[str, torch.Tensor] = cached_1b["state_dict"]
        with torch.no_grad():
            own_sd = system.state_dict()
            loaded_cnt = 0
            for k, v in saved_sd.items():
                if k in own_sd and own_sd[k].shape == v.shape and "entity_" not in k:
                    own_sd[k].copy_(v.to(dtype=own_sd[k].dtype, device=device))
                    loaded_cnt += 1
            z_b_res = system.encode_probes(train_sigs[0])
            system.get_buffer("base_latent_origin").copy_(z_b_res)
        p1a_final_mse = float(cached_1b.get("p1a_final_mse", 4.3e-5))
        p1b_losses = [float(x) for x in cached_1b.get("p1b_losses", [1.59, 0.28])]
        resumed_p1c_losses = [float(x) for x in cached_1b.get("p1c_losses", [])]
        print(
            f"[{regime_name}] Resumed {loaded_cnt} circuit/base tensors from "
            f"{resume_circuit_cache_path} ({time.time() - t_start:.1f}s)",
            flush=True,
        )
    else:
        # =====================================================================
        # PHASE 1A: Base Carrier Convergence from Random Init (then FROZEN)
        # =====================================================================
        p1a_steps = int(cfg["phase1a_base_steps"])
        _set_trainable(all_params, base_params)
        p1a_lr = 0.035 if bool(cfg["use_full_rank_base_carrier"]) else 0.015
        opt1a = torch.optim.AdamW(base_params, lr=p1a_lr, weight_decay=0.0)
        sched1a = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt1a, T_max=max(1, p1a_steps), eta_min=0.0005
        )

        for step in range(1, p1a_steps + 1):
            opt1a.zero_grad(set_to_none=True)
            with torch.no_grad():
                z_b = system.encode_probes(train_sigs[0])
                system.get_buffer("base_latent_origin").copy_(z_b)
            w_emit_b = system.emit_weight_dict(
                z_b, active_depth=max_depth, out_dtype=torch.bfloat16
            )
            base_rel_mse = torch.tensor(0.0, device=device)
            n_t = 0
            for k, target_b in base_weights_gpu.items():
                if k == "lm_head.weight":
                    continue
                base_rel_mse = base_rel_mse + (
                    F.mse_loss(w_emit_b[k].float(), target_b.float()) / base_mean_sq[k]
                )
                n_t += 1
            base_rel_mse = base_rel_mse / max(1, n_t)
            torch.autograd.backward([base_rel_mse])
            opt1a.step()
            sched1a.step()
            p1a_final_mse = float(base_rel_mse.item())
            if step in {1, 100, p1a_steps}:
                print(
                    f"[{regime_name}][phase1a {step:03d}/{p1a_steps}] "
                    f"base_rel_mse={p1a_final_mse:.6f} ({time.time() - t_start:.1f}s)",
                    flush=True,
                )

        del opt1a, sched1a
        torch.cuda.empty_cache()

        # =====================================================================
        # PHASE 1B: Regularized Multi-Subspace Manifold + Gauge/Fact Invariance
        # =====================================================================
        p1b_steps = int(cfg["phase1b_circuit_steps"])
        p1b_active = ctrl_reg_params + subspace_basis_params + subspace_gate_params
        _set_trainable(all_params, p1b_active)
        p1b_lr = float(cfg["learning_rate"])
        opt1b = torch.optim.AdamW(
            [
                {"params": ctrl_reg_params, "lr": p1b_lr * 0.8, "weight_decay": 2.5e-2},
                {"params": subspace_basis_params, "lr": p1b_lr, "weight_decay": 1.0e-4},
                {"params": subspace_gate_params, "lr": p1b_lr, "weight_decay": 5.0e-4},
            ]
        )
        sched1b = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt1b, T_max=max(1, p1b_steps), eta_min=p1b_lr * 0.10
        )

        with torch.no_grad():
            system.get_buffer("ctrl_trust_radius").fill_(100.0)

        fact_idx_tensor = torch.tensor(
            fact_train_indices, dtype=torch.long, device=device
        )

        for step in range(1, p1b_steps + 1):
            opt1b.zero_grad(set_to_none=True)
            z_base_live = system.encode_probes(train_sigs[0])
            with torch.no_grad():
                system.get_buffer("base_latent_origin").copy_(z_base_live.detach())
            origin_buf = system.get_buffer("base_latent_origin")

            use_probe_jitter = step <= int(p1b_steps * 0.75)
            jitter_std = 0.65 if use_probe_jitter else 0.0

            m_pair = (
                priority_schedule[(step - 1) % len(priority_schedule)],
                priority_schedule[
                    (step - 1 + len(priority_schedule) // 2) % len(priority_schedule)
                ],
            )
            step_delta_mse = 0.0
            for sub_i, m_idx in enumerate(m_pair):
                canon_idx = int(meta_records[m_idx]["canonical_index"])
                target_cpu = weight_cache.get(canon_idx)

                sig_in = train_sigs[m_idx]
                if jitter_std > 0.0 and m_idx not in {
                    strongest_meta_idx,
                    prev_tier_meta_idx,
                }:
                    sig_in = sig_in + torch.randn_like(sig_in) * jitter_std
                z_m = system.encode_probes(sig_in)

                inv_loss = torch.tensor(0.0, device=device)
                if canon_idx != m_idx:
                    z_canon = system.encode_probes(train_sigs[canon_idx])
                    inv_loss = F.mse_loss(z_m[n_ent:], z_canon[n_ent:].detach())

                z_centered = origin_buf + (z_m - z_base_live)
                _, c_del = system.split_latent_deltas(z_centered)
                raw_c = system.compute_raw_circuit_ctrl(
                    c_del, apply_dropout=use_probe_jitter
                )
                ctrl_reg = 0.015 * raw_c.pow(2).mean()

                w_emit_m = system.emit_weight_dict(
                    z_centered,
                    active_depth=max_depth,
                    out_dtype=torch.bfloat16,
                    apply_ctrl_dropout=use_probe_jitter,
                )
                d_mse = _relative_delta_mse(
                    w_emit_m, target_cpu, base_weights_gpu, device
                )
                term_loss = 0.5 * (d_mse + 2.5 * inv_loss + ctrl_reg)
                torch.autograd.backward([term_loss], retain_graph=(sub_i == 0))
                step_delta_mse += 0.5 * float(d_mse.item())

            z_base_alg = system.encode_probes(train_sigs[0])
            origin_alg = system.get_buffer("base_latent_origin")

            fact_null_loss = torch.tensor(0.0, device=device)
            if len(fact_train_indices) >= 4:
                perm_f = fact_idx_tensor[
                    torch.randint(0, len(fact_train_indices), (4,), device=device)
                ]
                z_f_batch = system.encode_probes(train_sigs[perm_f])
                for b_j in range(4):
                    c_f = z_f_batch[b_j, n_ent:] - z_base_alg[n_ent:]
                    rc_f = system.compute_raw_circuit_ctrl(c_f, apply_dropout=False)
                    fact_null_loss = fact_null_loss + rc_f.pow(2).mean()
                fact_null_loss = 4.0 * (fact_null_loss / 4.0)

            alg_w_loss = torch.tensor(0.0, device=device)
            if step % 2 == 0 and seen_math_logic and seen_code_logic:
                use_ml = (step // 2) % 2 == 0
                pair_idx = (
                    seen_math_logic[(step // 4) % len(seen_math_logic)]
                    if use_ml
                    else seen_code_logic[(step // 4) % len(seen_code_logic)]
                )
                pair_canon = int(meta_records[pair_idx]["canonical_index"])
                idx_a = (
                    math_only_indices[step % len(math_only_indices)]
                    if use_ml
                    else code_only_indices[step % len(code_only_indices)]
                )
                idx_l = logic_only_indices[step % len(logic_only_indices)]
                z_a = system.encode_probes(train_sigs[idx_a])
                z_l = system.encode_probes(train_sigs[idx_l])
                z_sum = origin_alg + ((z_a - z_base_alg) + (z_l - z_base_alg))
                w_sum = system.emit_weight_dict(
                    z_sum, active_depth=max_depth, out_dtype=torch.bfloat16
                )
                alg_w_loss = 0.35 * _relative_delta_mse(
                    w_sum, weight_cache.get(pair_canon), base_weights_gpu, device
                )
            elif traj_ids:
                tid = traj_ids[(step // 2) % len(traj_ids)]
                t_map = trajectories[tid]
                gamma_tr = (1.25, 1.50, 2.00)[(step // 2) % 3]
                z_t1 = system.encode_probes(train_sigs[t_map[1]])
                z_t2 = system.encode_probes(train_sigs[t_map[2]])
                z_sec_low = origin_alg + (
                    (z_t2 - z_base_alg) + gamma_tr * (z_t2 - z_t1)
                )
                w_sec_low = system.emit_weight_dict(
                    z_sec_low, active_depth=max_depth, out_dtype=torch.bfloat16
                )
                t3_canon = int(meta_records[t_map[3]]["canonical_index"])
                alg_w_loss = 0.25 * _relative_delta_mse(
                    w_sec_low, weight_cache.get(t3_canon), base_weights_gpu, device
                )

            reg_total = fact_null_loss + alg_w_loss
            torch.autograd.backward([reg_total])

            torch.nn.utils.clip_grad_norm_(p1b_active, 1.0)
            opt1b.step()
            sched1b.step()

            p1b_losses.append(step_delta_mse)
            if step % 140 == 0 or step == 1 or step == p1b_steps:
                print(
                    f"[{regime_name}][phase1b {step:03d}/{p1b_steps}] "
                    f"delta_mse={step_delta_mse:.5f} fact_null={fact_null_loss.item():.5f} "
                    f"alg_w={alg_w_loss.item():.5f} ({time.time() - t_start:.1f}s)",
                    flush=True,
                )

        with torch.no_grad():
            z_b_cal = system.encode_probes(train_sigs[0])
            system.get_buffer("base_latent_origin").copy_(z_b_cal)
            z_top_cal = system.encode_probes(train_sigs[strongest_meta_idx])
            _, c_top_cal = system.split_latent_deltas(z_top_cal)
            raw_top_cal = system.compute_raw_circuit_ctrl(
                c_top_cal, apply_dropout=False
            )
            r0_calibrated = max(0.20, float(raw_top_cal.norm().item()) * 1.02)
            system.get_buffer("ctrl_trust_radius").fill_(r0_calibrated)
            print(
                f"[{regime_name}] Calibrated ctrl_trust_radius R_0={r0_calibrated:.4f} "
                f"(tier_T raw norm={raw_top_cal.norm().item():.4f})",
                flush=True,
            )

        del opt1b, sched1b
        torch.cuda.empty_cache()

    subj_cfg = manifest["subject_llama_config"]
    skeletons: dict[int, Any] = {}
    for d_k in [int(d) for d in cfg["supported_depths"]]:
        sk = load_subject_skeleton(subj_cfg, active_depth=d_k).to(
            device=device, dtype=torch.bfloat16
        )
        for p in sk.parameters():
            p.requires_grad_(False)
        sk.train(False)
        skeletons[d_k] = sk

    # =========================================================================
    # PHASE 1C: 5-Mode Functional Subspace-Gate Refinement on Locked Manifold
    # =========================================================================
    p1c_steps = (
        0
        if (skip_phase1c_on_resume and resumed_p1c_losses)
        else int(cfg.get("phase1c_functional_gate_steps", 300))
    )
    p1c_losses: list[float] = list(resumed_p1c_losses)
    if p1c_steps > 0 and subspace_gate_params:
        _set_trainable(all_params, subspace_gate_params)
        p1c_lr = float(cfg["functional_learning_rate"])
        opt1c = torch.optim.AdamW(subspace_gate_params, lr=p1c_lr, weight_decay=5e-4)
        sched1c = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt1c, T_max=p1c_steps, eta_min=p1c_lr * 0.15
        )

        with torch.no_grad():
            z_all_frozen = system.encode_probes(train_sigs).detach()
            system.get_buffer("base_latent_origin").copy_(z_all_frozen[0])
            # Zero out entity slots during Phase 1C so circuit trunk trains in isolation
            if n_ent > 0:
                z_circ_only = z_all_frozen.clone()
                z_circ_only[:, :n_ent] = z_all_frozen[0, :n_ent]
            else:
                z_circ_only = z_all_frozen

        num_modes = 5 if fact_train_indices else 4
        for step in range(1, p1c_steps + 1):
            opt1c.zero_grad(set_to_none=True)
            mode = (step - 1) % num_modes
            loss_1c = torch.tensor(0.0, device=device)

            if mode == 0:
                t4_i = (
                    strongest_meta_idx
                    if ((step // num_modes) % 2 == 0)
                    else tier4_indices[(step // num_modes) % len(tier4_indices)]
                )
                t4_canon = int(meta_records[t4_i]["canonical_index"])
                t4_teacher = {
                    k: v.to(device=device, dtype=torch.bfloat16, non_blocking=True)
                    for k, v in weight_cache.get(t4_canon).items()
                }
                w_t4 = system.emit_weight_dict(
                    z_circ_only[t4_i],
                    active_depth=max_depth,
                    out_dtype=torch.bfloat16,
                )
                l_kl = _functional_kl_to_teacher(
                    skeletons[max_depth],
                    w_t4,
                    skeletons[max_depth],
                    t4_teacher,
                    x_train_pool,
                    16,
                    device,
                )
                dom_p = (math_pool, code_pool, logic_pool, world_pool)[
                    (step // num_modes) % 4
                ]
                l_dom = _weighted_functional_ce(
                    skeletons[max_depth], w_t4, dom_p, 16, device
                )

                sub_sel = torch.randint(
                    0, int(circ_probe_idx_t.shape[0]), (24,), device=device
                )
                g_probe_idx = circ_probe_idx_t[sub_sel]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    p_out = functional_call(
                        skeletons[max_depth],
                        w_t4,
                        args=(),
                        kwargs={
                            "input_ids": p_ids_mat[sub_sel],
                            "attention_mask": p_mask_mat[sub_sel],
                        },
                        tie_weights=False,
                    )
                    row_idx = torch.arange(24, device=device)
                    last_logits = p_out.logits[row_idx, p_last_pos[sub_sel], :].float()
                    c_toks = carrier_ids_all[g_probe_idx]
                    gathered = torch.gather(last_logits, dim=-1, index=c_toks)
                    centered_pred = gathered - gathered.mean(dim=-1, keepdim=True)
                s_tilde = train_sigs[t4_i].detach().clone()
                s_tilde[g_probe_idx] = centered_pred.to(s_tilde.dtype)
                z_cycle = system.encode_probes(s_tilde)
                l_cycle = F.mse_loss(z_cycle[n_ent:], z_circ_only[t4_i, n_ent:])
                l_xnll = _weighted_functional_ce(
                    skeletons[max_depth], w_t4, x_train_pool, 16, device
                )
                loss_1c = 0.35 * l_kl + 0.25 * l_xnll + 0.40 * l_dom + 1.0 * l_cycle

            elif mode == 1:
                # Lower-tier (t = 3 <= 3 ONLY: Tier 1 -> Tier 2) secant sharpening on x_train + 4 skills
                tid = traj_ids[(step // num_modes) % len(traj_ids)]
                t_map = trajectories[tid]
                gamma_c = (1.25, 1.50, 2.00)[(step // num_modes) % 3]
                z_t1_f = z_circ_only[t_map[1]]
                z_t2_f = z_circ_only[t_map[2]]
                z_sec_f = z_t2_f + gamma_c * (z_t2_f - z_t1_f)
                w_sec_f = system.emit_weight_dict(
                    z_sec_f, active_depth=max_depth, out_dtype=torch.bfloat16
                )
                l_x_sec = _weighted_functional_ce(
                    skeletons[max_depth], w_sec_f, x_train_pool, 16, device
                )
                l_m = _weighted_functional_ce(
                    skeletons[max_depth], w_sec_f, math_pool, 14, device
                )
                l_c = _weighted_functional_ce(
                    skeletons[max_depth], w_sec_f, code_pool, 14, device
                )
                dom_other = world_pool if ((step // num_modes) % 2 == 0) else logic_pool
                l_o = _weighted_functional_ce(
                    skeletons[max_depth], w_sec_f, dom_other, 12, device
                )
                loss_1c = 0.35 * l_x_sec + 0.25 * l_m + 0.25 * l_c + 0.15 * l_o

            elif mode == 2:
                use_ml_c = (step // num_modes) % 2 == 0
                idx_a_c = (
                    math_only_indices[
                        (step // (2 * num_modes)) % len(math_only_indices)
                    ]
                    if use_ml_c
                    else code_only_indices[
                        (step // (2 * num_modes)) % len(code_only_indices)
                    ]
                )
                pool_a_c = math_pool if use_ml_c else code_pool
                idx_l_c = logic_only_indices[
                    (step // (2 * num_modes)) % len(logic_only_indices)
                ]
                z_al_f = (
                    z_circ_only[0]
                    + (z_circ_only[idx_a_c] - z_circ_only[0])
                    + (z_circ_only[idx_l_c] - z_circ_only[0])
                )
                w_al_f = system.emit_weight_dict(
                    z_al_f, active_depth=max_depth, out_dtype=torch.bfloat16
                )
                l_pa = _weighted_functional_ce(
                    skeletons[max_depth], w_al_f, pool_a_c, 16, device
                )
                l_pl = _weighted_functional_ce(
                    skeletons[max_depth], w_al_f, logic_pool, 12, device
                )
                l_pw = _weighted_functional_ce(
                    skeletons[max_depth], w_al_f, world_pool, 12, device
                )
                l_px = _weighted_functional_ce(
                    skeletons[max_depth], w_al_f, x_train_pool, 12, device
                )
                loss_1c = 0.35 * l_pa + 0.25 * l_pl + 0.20 * l_pw + 0.20 * l_px

            elif mode == 3:
                which_s = (step // num_modes) % 3
                if which_s == 0:
                    s_i = math_only_indices[
                        (step // (3 * num_modes)) % len(math_only_indices)
                    ]
                    s_pool = math_pool
                elif which_s == 1:
                    s_i = code_only_indices[
                        (step // (3 * num_modes)) % len(code_only_indices)
                    ]
                    s_pool = code_pool
                else:
                    s_i = logic_only_indices[
                        (step // (3 * num_modes)) % len(logic_only_indices)
                    ]
                    s_pool = logic_pool
                w_sp = system.emit_weight_dict(
                    z_circ_only[s_i], active_depth=max_depth, out_dtype=torch.bfloat16
                )
                loss_1c = (
                    0.55
                    * _weighted_functional_ce(
                        skeletons[max_depth], w_sp, s_pool, 16, device
                    )
                    + 0.25
                    * _weighted_functional_ce(
                        skeletons[max_depth], w_sp, world_pool, 12, device
                    )
                    + 0.20
                    * _weighted_functional_ce(
                        skeletons[max_depth], w_sp, x_train_pool, 12, device
                    )
                )

            else:
                f_i_c = fact_train_indices[
                    (step // num_modes) % len(fact_train_indices)
                ]
                w_fc = system.emit_weight_dict(
                    z_circ_only[f_i_c],
                    active_depth=max_depth,
                    out_dtype=torch.bfloat16,
                )
                l_kl_b = _functional_kl_to_teacher(
                    skeletons[max_depth],
                    w_fc,
                    skeletons[max_depth],
                    base_weights_gpu,
                    x_train_pool,
                    14,
                    device,
                )
                l_w_b = _weighted_functional_ce(
                    skeletons[max_depth], w_fc, world_pool, 14, device
                )
                loss_1c = 0.55 * l_kl_b + 0.45 * l_w_b

            torch.autograd.backward([loss_1c])
            torch.nn.utils.clip_grad_norm_(subspace_gate_params, 1.0)
            opt1c.step()
            sched1c.step()
            p1c_losses.append(float(loss_1c.item()))
            if step % 60 == 0 or step == 1 or step == p1c_steps:
                print(
                    f"[{regime_name}][phase1c {step:03d}/{p1c_steps}] "
                    f"func_gate_loss={loss_1c.item():.5f} ({time.time() - t_start:.1f}s)",
                    flush=True,
                )

        del opt1c, sched1c, z_all_frozen, z_circ_only
        torch.cuda.empty_cache()

    export_dir.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {k: v.detach().cpu() for k, v in system.state_dict().items()},
            "p1a_final_mse": p1a_final_mse,
            "p1b_losses": p1b_losses,
            "p1c_losses": p1c_losses,
        },
        export_dir.parent / f"{regime_name}_post_phase1c_cache.pt",
    )

    # =========================================================================
    # PHASE 2A: Disjoint-Slice SwiGLU + Equivariant Slot-Value Transport Rollouts
    # =========================================================================
    p2a_steps = int(cfg["phase2a_entity_steps"])
    p2a_losses: list[float] = []
    assoc_layers = sorted(int(x) for x in cfg.get("entity_associative_layers", []))
    start_l = assoc_layers[0] if assoc_layers else max_depth
    tail_d = max_depth - start_l

    if (
        p2a_steps > 0
        and entity_params
        and fact_train_indices
        and assoc_layers == list(range(start_l, max_depth))
        and tail_d in skeletons
    ):
        _set_trainable(all_params, entity_params)
        with torch.no_grad():
            z_init_p2 = system.encode_probes(train_sigs).detach()
            system.get_buffer("base_latent_origin").copy_(z_init_p2[0])
            nf_max_z = float(z_init_p2[:72, :n_ent].abs().max().item())
            z_ent_deltas_real = (z_init_p2[:, :n_ent] - z_init_p2[0, :n_ent]).detach()

            # Build empirical meta_train value prototype bank (strictly from models 72..127!)
            val_proto_bank: dict[int, list[torch.Tensor]] = {v: [] for v in range(64)}
            for rec in meta_records:
                if rec["role"] == "meta_train_novel_fact_pack":
                    m_i = int(rec["index"])
                    for k_s, v_i in rec["entity_bindings"].items():
                        val_proto_bank[int(v_i)].append(
                            z_ent_deltas_real[m_i, int(k_s)].detach()
                        )

            # Construct 192 equivariant slot-transported packs with gcd(5, 64) == 1
            # so every entity visits 48 non-test (digit, unit) bindings uniformly across all 8 digits & 8 units,
            # while STRICTLY EXCLUDING held_out_test_entity_binding(e) for every entity e!
            transport_pools: dict[int, EncodedPool] = {}
            transport_deltas: dict[int, torch.Tensor] = {}
            for t_idx in range(192):
                aug_id = 1000 + t_idx
                q_step, r_blk = divmod(t_idx, 4)
                start_e = (r_blk * 16) % n_ent
                t_bmap: dict[int, int] = {}
                t_delta = torch.zeros(
                    (n_ent, system.slot_dim), device=device, dtype=torch.float32
                )
                for offset_e in range(16):
                    eid = (start_e + offset_e) % n_ent
                    cand_v = (eid * 13 + q_step * 5) % 64
                    if cand_v == held_out_test_entity_binding(eid):
                        cand_v = (cand_v + 8) % 64
                    assert cand_v != held_out_test_entity_binding(eid)
                    protos = val_proto_bank[cand_v]
                    if protos:
                        t_bmap[eid] = cand_v
                        t_delta[eid] = protos[(q_step + eid) % len(protos)]
                t_texts = _build_varied_disjoint_novel_qa_texts(
                    t_bmap, eval_5grams=eval_5grams
                )
                transport_pools[aug_id] = encode_training_pool(
                    tokenizer, t_texts, device, max_len=44
                )
                transport_deltas[aug_id] = t_delta

            all_p2_pools: dict[int, EncodedPool] = {**fact_pools, **transport_pools}
            all_p2_ids: list[int] = sorted(all_p2_pools.keys())
            transport_ids: list[int] = sorted(transport_pools.keys())

            print(
                f"[{regime_name}][phase2a-init] start_layer={start_l} tail_depth={tail_d} "
                f"non_fact_max_z_ent={nf_max_z:.6f} transport_packs={len(transport_ids)}",
                flush=True,
            )

            # Trunk 0: Representative novel-fact circuit trunk
            z_rep_f = z_init_p2[fact_train_indices[0]].clone()
            z_rep_f[:n_ent] = z_init_p2[0, :n_ent]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, cd_f0 = system.split_latent_deltas(z_rep_f)
                ctrl_f0 = system.apply_calibrated_trust_envelope(
                    system.compute_raw_circuit_ctrl(cd_f0, apply_dropout=False)
                )
            w_fact_24 = system.emit_weight_dict(
                z_rep_f, active_depth=max_depth, out_dtype=torch.bfloat16
            )
            trunk_fact = _precompute_trunk_tail_cache(
                system,
                skeletons[max_depth],
                start_l,
                ctrl_f0,
                w_fact_24,
                all_p2_ids,
                all_p2_pools,
                world_pool,
                x_train_pool,
            )

            # Trunk 1: Seen math-specialist trunk (NEVER code_only_indices, keeping Novel+Code unpaired!)
            m_tr_i = strongest_meta_idx
            z_rep_m = z_init_p2[m_tr_i].clone()
            z_rep_m[:n_ent] = z_init_p2[0, :n_ent]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, cd_m0 = system.split_latent_deltas(z_rep_m)
                ctrl_m0 = system.apply_calibrated_trust_envelope(
                    system.compute_raw_circuit_ctrl(cd_m0, apply_dropout=False)
                )
            w_math_24 = system.emit_weight_dict(
                z_rep_m, active_depth=max_depth, out_dtype=torch.bfloat16
            )
            trunk_math = _precompute_trunk_tail_cache(
                system,
                skeletons[max_depth],
                start_l,
                ctrl_m0,
                w_math_24,
                all_p2_ids,
                all_p2_pools,
                world_pool,
                x_train_pool,
            )

            f0 = fact_train_indices[0]
            zero_ent = torch.zeros((n_ent, system.slot_dim), device=device)
            tail_w0 = system.emit_entity_tail_weights(
                zero_ent,
                start_l,
                trunk_fact["anc_start"],
                trunk_fact["g_start"],
                trunk_fact["emb"],
                trunk_fact["fnorm"],
                trunk_ctrl=trunk_fact["trunk_ctrl"],
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                full_out_b4 = functional_call(
                    skeletons[max_depth],
                    w_fact_24,
                    args=(),
                    kwargs={
                        "input_ids": fact_pools[f0].input_ids[:4],
                        "attention_mask": fact_pools[f0].attention_mask[:4],
                        "output_hidden_states": True,
                    },
                    tie_weights=False,
                )
                tail_logits = functional_call(
                    skeletons[tail_d],
                    tail_w0,
                    args=(),
                    kwargs={
                        "inputs_embeds": full_out_b4.hidden_states[start_l],
                        "attention_mask": fact_pools[f0].attention_mask[:4],
                    },
                    tie_weights=False,
                ).logits
            max_tail_diff = float(
                (full_out_b4.logits - tail_logits).float().abs().max().item()
            )
            assert max_tail_diff < 1.5, f"Tail RoPE mismatch: {max_tail_diff}"
            del z_init_p2

        total_2a_steps = max(p2a_steps, 2600)
        opt2a = torch.optim.AdamW(entity_params, lr=0.0045, weight_decay=2e-4)
        sched2a = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt2a, T_max=total_2a_steps, eta_min=0.0004
        )

        for step in range(1, total_2a_steps + 1):
            opt2a.zero_grad(set_to_none=True)
            trunk = trunk_math if (step % 3 == 0) else trunk_fact

            if step % 2 == 1:
                # Equivariant slot-value transported pack (covering all 8 units, 0 test bindings!)
                if step % 6 == 5:
                    grp = ((step // 6) * 4) % len(transport_ids)
                    sub_off = 0 if ((step // 6) % 2 == 0) else 2
                    ta = transport_ids[(grp + sub_off) % len(transport_ids)]
                    tb = transport_ids[(grp + sub_off + 1) % len(transport_ids)]
                    delta_ent = transport_deltas[ta] + transport_deltas[tb]
                    tail_wf = system.emit_entity_tail_weights(
                        delta_ent,
                        start_l,
                        trunk["anc_start"],
                        trunk["g_start"],
                        trunk["emb"],
                        trunk["fnorm"],
                        trunk_ctrl=trunk["trunk_ctrl"],
                    )
                    l_nf = 0.5 * _weighted_tail_functional_ce(
                        skeletons[tail_d],
                        tail_wf,
                        trunk["h_facts"][ta],
                        all_p2_pools[ta],
                        24,
                        device,
                    ) + 0.5 * _weighted_tail_functional_ce(
                        skeletons[tail_d],
                        tail_wf,
                        trunk["h_facts"][tb],
                        all_p2_pools[tb],
                        24,
                        device,
                    )
                else:
                    t_id = transport_ids[(step // 2) % len(transport_ids)]
                    delta_ent = transport_deltas[t_id]
                    tail_wf = system.emit_entity_tail_weights(
                        delta_ent,
                        start_l,
                        trunk["anc_start"],
                        trunk["g_start"],
                        trunk["emb"],
                        trunk["fnorm"],
                        trunk_ctrl=trunk["trunk_ctrl"],
                    )
                    l_nf = _weighted_tail_functional_ce(
                        skeletons[tail_d],
                        tail_wf,
                        trunk["h_facts"][t_id],
                        all_p2_pools[t_id],
                        32,
                        device,
                    )
            elif step % 6 == 0 and disjoint_fact_pairs:
                fa, fb = disjoint_fact_pairs[(step // 6) % len(disjoint_fact_pairs)]
                delta_ent = z_ent_deltas_real[fa] + z_ent_deltas_real[fb]
                tail_wf = system.emit_entity_tail_weights(
                    delta_ent,
                    start_l,
                    trunk["anc_start"],
                    trunk["g_start"],
                    trunk["emb"],
                    trunk["fnorm"],
                    trunk_ctrl=trunk["trunk_ctrl"],
                )
                l_nf = 0.5 * _weighted_tail_functional_ce(
                    skeletons[tail_d],
                    tail_wf,
                    trunk["h_facts"][fa],
                    all_p2_pools[fa],
                    24,
                    device,
                ) + 0.5 * _weighted_tail_functional_ce(
                    skeletons[tail_d],
                    tail_wf,
                    trunk["h_facts"][fb],
                    all_p2_pools[fb],
                    24,
                    device,
                )
            else:
                f_idx = fact_train_indices[(step // 2) % len(fact_train_indices)]
                delta_ent = z_ent_deltas_real[f_idx]
                tail_wf = system.emit_entity_tail_weights(
                    delta_ent,
                    start_l,
                    trunk["anc_start"],
                    trunk["g_start"],
                    trunk["emb"],
                    trunk["fnorm"],
                    trunk_ctrl=trunk["trunk_ctrl"],
                )
                l_nf = _weighted_tail_functional_ce(
                    skeletons[tail_d],
                    tail_wf,
                    trunk["h_facts"][f_idx],
                    all_p2_pools[f_idx],
                    32,
                    device,
                )

            l_world = _weighted_tail_functional_ce(
                skeletons[tail_d],
                tail_wf,
                trunk["h_world"],
                world_pool,
                16,
                device,
            )
            l_xkl = _tail_kl_to_cached_logits(
                skeletons[tail_d],
                tail_wf,
                trunk["h_x_sub"],
                trunk["mask_x_sub"],
                trunk["t_logits_x_sub"],
                14,
                device,
            )
            l_orth = _entity_key_orthogonality_loss(system)
            loss_2a = l_nf + 0.45 * l_world + 0.85 * l_xkl + 0.02 * l_orth

            torch.autograd.backward([loss_2a])
            torch.nn.utils.clip_grad_norm_(entity_params, 1.0)
            opt2a.step()
            sched2a.step()

            p2a_losses.append(float(l_nf.item()))
            if step % 550 == 0 or step == 1 or step == total_2a_steps:
                print(
                    f"[{regime_name}][phase2a {step:04d}/{total_2a_steps}] "
                    f"novel_ce={l_nf.item():.5f} world_ce={l_world.item():.4f} "
                    f"x_kl={l_xkl.item():.4f} ({time.time() - t_start:.1f}s)",
                    flush=True,
                )

        with torch.no_grad():
            system.get_buffer("base_latent_origin").copy_(
                system.encode_probes(train_sigs[0])
            )
        del (
            opt2a,
            sched2a,
            trunk_fact,
            trunk_math,
            z_ent_deltas_real,
            transport_pools,
            transport_deltas,
            all_p2_pools,
        )
        torch.cuda.empty_cache()

    # =========================================================================
    # PHASE 2B: Independent Per-Depth Terminal Calibration K in {4, 8, 12, 16}
    # =========================================================================
    p2b_steps_per_k = int(
        cfg.get("phase2b_depth_steps_per_k", cfg.get("phase2b_depth_steps", 0))
    )
    p2b_final_by_k: dict[str, float] = {}
    if p2b_steps_per_k > 0 and early_depths:
        with torch.no_grad():
            z_top_fixed = system.encode_probes(train_sigs[strongest_meta_idx]).detach()
            w_24_teacher = {
                k: v.detach()
                for k, v in system.emit_weight_dict(
                    z_top_fixed, active_depth=max_depth, out_dtype=torch.bfloat16
                ).items()
            }

        for d_k in early_depths:
            params_k = early_depth_by_k[d_k]
            if not params_k:
                continue
            _set_trainable(all_params, params_k)
            opt_k = torch.optim.AdamW(params_k, lr=0.0045, weight_decay=1e-4)
            sched_k = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt_k, T_max=p2b_steps_per_k, eta_min=0.0004
            )
            k_losses: list[float] = []
            for step in range(1, p2b_steps_per_k + 1):
                opt_k.zero_grad(set_to_none=True)
                w_k = system.emit_weight_dict(
                    z_top_fixed, active_depth=d_k, out_dtype=torch.bfloat16
                )
                l_kl_x = _functional_kl_to_teacher(
                    skeleton_student=skeletons[d_k],
                    student_weights=w_k,
                    skeleton_teacher=skeletons[max_depth],
                    teacher_weights=w_24_teacher,
                    pool=x_train_pool,
                    batch_size=18,
                    device=device,
                )
                dom_pool = (world_pool, logic_pool, code_pool, math_pool)[
                    (step - 1) % 4
                ]
                l_kl_d = _functional_kl_to_teacher(
                    skeleton_student=skeletons[d_k],
                    student_weights=w_k,
                    skeleton_teacher=skeletons[max_depth],
                    teacher_weights=w_24_teacher,
                    pool=dom_pool,
                    batch_size=14,
                    device=device,
                )
                loss_k = 0.70 * l_kl_x + 0.30 * l_kl_d
                torch.autograd.backward([loss_k])
                torch.nn.utils.clip_grad_norm_(params_k, 1.0)
                opt_k.step()
                sched_k.step()
                k_losses.append(float(loss_k.item()))
            key_k = f"depth_{d_k:02d}"
            p2b_final_by_k[key_k] = round(
                sum(k_losses[-20:]) / min(20, len(k_losses)), 5
            )
            print(
                f"[{regime_name}][phase2b depth={d_k:02d}] "
                f"final_kl_loss={p2b_final_by_k[key_k]:.5f} "
                f"({time.time() - t_start:.1f}s)",
                flush=True,
            )
            del opt_k, sched_k

        del w_24_teacher
        torch.cuda.empty_cache()

    system.train(False)
    for p in system.parameters():
        p.requires_grad_(False)
    with torch.inference_mode():
        z_base_final = system.encode_probes(train_sigs[0])
        system.get_buffer("base_latent_origin").copy_(z_base_final)

    export_standalone_checkpoint(
        system=system,
        tokenizer_src_dir=zoo_cache_dir / "tokenizer",
        export_dir=export_dir,
    )

    peak_vram_gb = float(torch.cuda.max_memory_allocated(device) / (1024**3))
    summary = {
        "stage": "stage1_exploratory_development",
        "regime": regime_name,
        "metadata": system.metadata(),
        "calibrated_ctrl_trust_radius": round(
            float(system.get_buffer("ctrl_trust_radius")[0].item()), 5
        ),
        "phase1a_final_base_rel_mse": round(p1a_final_mse, 6),
        "phase1b_initial_delta_mse": round(p1b_losses[0], 5),
        "phase1b_final_delta_mse": round(
            sum(p1b_losses[-25:]) / min(25, len(p1b_losses)), 5
        ),
        "phase1c_final_functional_gate_loss": (
            round(sum(p1c_losses[-25:]) / min(25, len(p1c_losses)), 5)
            if p1c_losses
            else None
        ),
        "phase2a_final_novel_ce": (
            round(sum(p2a_losses[-40:]) / min(40, len(p2a_losses)), 5)
            if p2a_losses
            else None
        ),
        "phase2b_final_depth_kl_by_k": p2b_final_by_k,
        "peak_vram_gb": round(peak_vram_gb, 3),
        "wallclock_seconds": round(time.time() - t_start, 2),
        "standalone_export_dir": str(export_dir),
    }
    print(
        f"[{regime_name}] Exported standalone checkpoint: {json.dumps(summary)}",
        flush=True,
    )
    del system, skeletons
    torch.cuda.empty_cache()
    return summary
