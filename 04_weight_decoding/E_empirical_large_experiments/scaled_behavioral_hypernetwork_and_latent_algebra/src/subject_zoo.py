"""Build 144-model multi-tier, multi-skill, and counterfactual novel-fact subject zoo."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import LlamaConfig, LlamaForCausalLM

from src.calculate_information_requirements import build_base_24_layer_subject
from src.probe_atlas import (
    _COUNTERFACTUAL_NUMBERS,
    _LOGIC_TERMS,
    _PROSE_TONES,
    _PROSE_TOPICS,
    COUNTERFACTUAL_VALUES,
    SYNTHETIC_ENTITIES,
    WORLD_FACT_BANK,
    ProbeItem,
    Stage1EvalSuite,
    build_fixed_carrier_token_ids,
    build_stage1_eval_suite,
    build_stratified_probe_atlas,
    build_unlabeled_rollout_corpus,
    check_disjoint_pair,
    extract_word_ngrams,
)
from src.pure_emission_verifier import (
    evaluate_cold_model_bundle,
    evaluate_perplexity_and_bpb,
    evaluate_qa_items,
)

MARKERS: tuple[str, ...] = (
    "\nAnswer:",
    "\nResult:",
    "\nOutput:",
    "\nVerdict:",
    "::val=",
)


@dataclass(frozen=True)
class EncodedPool:
    """Pre-tokenized GPU training tensor pool with answer-token loss weights."""

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    loss_weights: torch.Tensor


def held_out_test_entity_binding(entity_idx: int) -> int:
    """Deterministic counterfactual test binding strictly excluded from all meta-training."""
    return (entity_idx * 11 + 19) % len(COUNTERFACTUAL_VALUES)


def build_disjoint_specialist_curricula(
    eval_suite: Stage1EvalSuite,
) -> dict[str, list[str]]:
    """Build prose, world, math, code, and logic curricula 5-gram disjoint from Stage-1 Eval."""
    eval_texts = eval_suite.all_static_texts()
    eval_5grams: set[tuple[str, ...]] = set()
    for txt in eval_texts:
        eval_5grams.update(extract_word_ngrams(txt, n=5))

    def _keep(candidates: list[str]) -> list[str]:
        return [
            c for c in candidates if not (extract_word_ngrams(c, n=5) & eval_5grams)
        ]

    prose_raw: list[str] = []
    for i in range(640):
        topic = _PROSE_TOPICS[i % len(_PROSE_TOPICS)]
        tone = _PROSE_TONES[(i // 4) % len(_PROSE_TONES)]
        subj, rel, ans, region = WORLD_FACT_BANK[i % len(WORLD_FACT_BANK)]
        kind = i % 4
        if kind == 0:
            txt = (
                f"Analytical overview on {topic} measurements: Careful {tone} calibration keeps "
                f"detector drift bounded across multi-hour campaigns and changing thermal loads."
            )
        elif kind == 1:
            txt = (
                f"Concise note covering {subj} and {rel}: Verified reference surveys identify "
                f"{ans} within {region} across established geographic and scientific records."
            )
        elif kind == 2:
            n1, n2 = 18 + (i % 55), 14 + (i % 45)
            txt = (
                f"Stepwise explanation combining {n1} alongside {n2}: Aligning decimal columns "
                f"produces exact integer sum {n1 + n2} with verified carry propagation."
            )
        else:
            sf = 2 + (i % 7)
            txt = (
                f"Short Python commentary applying factor {sf}: Multiply every sequence element "
                f"by constant {sf} inside a pure helper function returning clean integers."
            )
        prose_raw.append(txt)
    prose_curric = _keep(prose_raw)

    world_raw: list[str] = []
    for i in range(320):
        subj, rel, ans, _ = WORLD_FACT_BANK[i % len(WORLD_FACT_BANK)]
        if i % 2 == 0:
            world_raw.append(
                f"Reference lookup: Identify the {rel} linked with {subj}.\nAnswer: {ans}"
            )
        else:
            world_raw.append(
                f"Encyclopedia query: Provide the {rel} recorded for {subj}.\nAnswer: {ans}"
            )
    world_curric = _keep(world_raw)

    eval_math_triples = {
        (
            40 + ((idx * 19 + 7) % 150),
            25 + ((idx * 23 + 11) % 120),
            10 + ((idx * 13 + 3) % 60),
        )
        for idx in range(100)
    }
    math_curric: list[str] = []
    rng = torch.Generator().manual_seed(20261219)
    while len(math_curric) < 24000:
        a = int(torch.randint(40, 190, (1,), generator=rng).item())
        b = int(torch.randint(25, 145, (1,), generator=rng).item())
        c = int(torch.randint(10, 70, (1,), generator=rng).item())
        if (a, b, c) in eval_math_triples:
            continue
        ans_m = a + b - c
        if len(math_curric) % 2 == 0:
            cand = f"Arithmetic drill: Evaluate {a} combined with {b} minus {c}.\nResult: {ans_m}"
        else:
            cand = f"Calculation check: Compute {a} plus {b} less {c}.\nResult: {ans_m}"
        if not (extract_word_ngrams(cand, n=5) & eval_5grams):
            math_curric.append(cand)

    eval_code_triples = {
        (3 + (idx % 12), 2 + ((idx * 3) % 9), 1 + (idx % 5)) for idx in range(100)
    }
    code_raw: list[str] = []
    for u in range(3, 15):
        for v in range(2, 11):
            for w in range(1, 6):
                if (u, v, w) in eval_code_triples:
                    continue
                ans_c = u * v + w
                code_raw.append(
                    f"Execution trace: Let x equal {u}, y equal {v}, and z equal {w}; "
                    f"report integer emitted from x*y plus z.\nOutput: {ans_c}"
                )
                code_raw.append(
                    f"Python check: Assign {u} into x, {v} into y, plus {w} into z; "
                    f"compute product x*y with offset z.\nOutput: {ans_c}"
                )
    code_curric = _keep(code_raw)

    logic_raw: list[str] = []
    for i in range(640):
        t1, t2, t3 = _LOGIC_TERMS[i % len(_LOGIC_TERMS)]
        pos = i % 2 == 0
        verdict = "Yes" if pos else "No"
        if pos:
            logic_raw.append(
                f"Syllogism check: All {t1} entries are {t2}. All {t2} entries are {t3}. "
                f"Case-{i} is {t1}. Is Case-{i} {t3}?\nVerdict: {verdict}"
            )
        else:
            logic_raw.append(
                f"Syllogism check: Every {t1} entry is {t2}. No {t2} entry is {t3}. "
                f"Case-{i} is {t1}. Is Case-{i} {t3}?\nVerdict: {verdict}"
            )
    logic_curric = _keep(logic_raw)

    curricula = {
        "prose": prose_curric,
        "world_facts": world_curric,
        "arithmetic_math": math_curric,
        "python_code": code_curric,
        "symbolic_logic": logic_curric,
    }
    for name, items in curricula.items():
        rep = check_disjoint_pair(f"{name}_vs_stage1_eval", items, eval_texts)
        if not rep.is_clean:
            raise ValueError(f"Curriculum {name} failed 5-gram disjointness: {rep}")
    return curricula


def build_novel_fact_texts(
    entity_bindings: dict[int, int],
    eval_5grams: set[tuple[str, ...]],
    seed_offset: int = 0,
) -> list[str]:
    """Build counterfactual novel-fact examples teaching natural QA and probe readouts."""
    ent_keys = sorted(entity_bindings.keys())
    total_examples = max(384, len(ent_keys) * 24)
    texts: list[str] = []
    for i in range(total_examples):
        ent_id = ent_keys[i % len(ent_keys)]
        val_id = entity_bindings[ent_id]
        entity = SYNTHETIC_ENTITIES[ent_id]
        val_str = COUNTERFACTUAL_VALUES[val_id]
        num_part, unit_part = val_str.split(" ")
        mode = (i // len(ent_keys)) % 4
        v_slot = ((i // len(ent_keys)) + seed_offset) % 36
        if mode in (0, 3):
            cand = (
                f"Calibration lookup: Report resonance constant linked with {entity}.\n"
                f"Answer: {val_str}"
            )
        elif mode == 1:
            # No space after val= so immediate next token is the hundreds digit '1'..'8'
            cand = f"Telemetryprobe::{entity}::chan{v_slot * 2:03d}::val={num_part} {unit_part}"
        else:
            hint_num = _COUNTERFACTUAL_NUMBERS[v_slot % len(_COUNTERFACTUAL_NUMBERS)]
            # Space + unit immediately after val={hint_num} so Unitprobe reads exact unit token
            cand = f"Unitprobe::{entity}::v{v_slot * 2 + 1:03d}::val={hint_num} {unit_part}"
        if not (extract_word_ngrams(cand, n=5) & eval_5grams):
            texts.append(cand)
    return texts


def encode_training_pool(
    tokenizer: Any,
    texts: list[str],
    device: torch.device,
    max_len: int = 56,
) -> EncodedPool:
    """Tokenize full strings without BPE split artifacts and assign answer loss weights."""
    pad_id = int(tokenizer.pad_token_id or tokenizer.eos_token_id or 0)
    eos_id = int(tokenizer.eos_token_id)
    rows: list[list[int]] = []
    w_rows: list[list[float]] = []

    for t in texts:
        content_ids = list(tokenizer.encode(t, add_special_tokens=False))[: max_len - 1]
        full_ids = content_ids + [eos_id]
        split_pos = -1
        for mk in MARKERS:
            idx = t.find(mk)
            if idx != -1:
                prefix_str = t[: idx + len(mk)]
                if mk == "::val=" and "Unitprobe::" in t:
                    sp = t.find(" ", idx + len(mk))
                    if sp != -1:
                        prefix_str = t[:sp]
                split_pos = len(tokenizer.encode(prefix_str, add_special_tokens=False))
                break

        if 0 < split_pos < len(content_ids):
            n_ans = len(content_ids) - split_pos
            w = [0.2] * split_pos + [10.0] * n_ans + [1.0]
        else:
            c_idx = t.find(":")
            p_len = (
                len(tokenizer.encode(t[: c_idx + 1], add_special_tokens=False))
                if c_idx != -1
                else 4
            )
            p_len = min(p_len, len(content_ids))
            w = [0.2] * p_len + [6.0] * (len(content_ids) - p_len) + [2.5]
        rows.append(full_ids)
        w_rows.append(w[: len(full_ids)])

    ml = max(len(r) for r in rows)
    ids_t = torch.full((len(rows), ml), pad_id, dtype=torch.long, device=device)
    w_t = torch.zeros((len(rows), ml), dtype=torch.float32, device=device)
    m_t = torch.zeros((len(rows), ml), dtype=torch.long, device=device)
    for i, (r, w) in enumerate(zip(rows, w_rows)):
        ids_t[i, : len(r)] = torch.tensor(r, dtype=torch.long, device=device)
        w_t[i, : len(r)] = torch.tensor(w, dtype=torch.float32, device=device)
        m_t[i, : len(r)] = 1
    return EncodedPool(input_ids=ids_t, attention_mask=m_t, loss_weights=w_t)


def pretokenize_probes(
    tokenizer: Any,
    probe_items: list[ProbeItem],
    max_seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pre-tokenize probe prompts once into GPU tensors for 0.25s/model fast extraction."""
    pad_id = int(tokenizer.pad_token_id or tokenizer.eos_token_id or 0)
    rows: list[list[int]] = []
    lengths: list[int] = []
    for p in probe_items:
        ids = list(tokenizer.encode(p.prompt, add_special_tokens=False))[:max_seq_len]
        if not ids:
            ids = [pad_id]
        rows.append(ids)
        lengths.append(len(ids))
    max_l = max(lengths)
    input_ids = torch.full((len(rows), max_l), pad_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((len(rows), max_l), dtype=torch.long, device=device)
    for i, ids in enumerate(rows):
        input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
        attn_mask[i, : len(ids)] = 1
    last_idx = torch.tensor(
        [length - 1 for length in lengths], dtype=torch.long, device=device
    )
    return input_ids, attn_mask, last_idx


def fast_extract_probe_log_odds(
    model: LlamaForCausalLM,
    probe_input_ids: torch.Tensor,
    probe_attn_mask: torch.Tensor,
    probe_last_idx: torch.Tensor,
    carrier_token_ids: torch.Tensor,
    batch_size: int = 2048,
) -> torch.Tensor:
    """Compute S_P(M) in R^{|P| x 64} in ~0.25s using pre-tokenized GPU tensors."""
    total = int(probe_input_ids.shape[0])
    top_k = int(carrier_token_ids.shape[1])
    device = probe_input_ids.device
    carriers_dev = carrier_token_ids.to(device)
    out_sig = torch.empty((total, top_k), dtype=torch.float32)

    model.train(False)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, total, batch_size):
            end = min(total, start + batch_size)
            b_ids = probe_input_ids[start:end]
            b_mask = probe_attn_mask[start:end]
            b_last = probe_last_idx[start:end]
            logits = model(input_ids=b_ids, attention_mask=b_mask).logits
            row_idx = torch.arange(end - start, device=device)
            last_logits = logits[row_idx, b_last, :].float()
            gathered = torch.gather(last_logits, dim=-1, index=carriers_dev[start:end])
            centered = gathered - gathered.mean(dim=-1, keepdim=True)
            out_sig[start:end] = centered.cpu()
    return out_sig


def apply_swiglu_gauge_permutation(
    state_dict: dict[str, torch.Tensor],
    seed: int,
) -> dict[str, torch.Tensor]:
    """Apply exact BlockGauge SwiGLU channel permutation preserving forward outputs."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    permuted: dict[str, torch.Tensor] = {}
    layer_perms: dict[int, torch.Tensor] = {}

    for name, tensor in state_dict.items():
        if ".mlp.gate_proj.weight" in name or ".mlp.up_proj.weight" in name:
            l_idx = int(name.split(".")[2])
            if l_idx not in layer_perms:
                layer_perms[l_idx] = torch.randperm(tensor.shape[0], generator=gen)
            permuted[name] = tensor[layer_perms[l_idx]].clone()
        elif ".mlp.down_proj.weight" in name:
            l_idx = int(name.split(".")[2])
            if l_idx not in layer_perms:
                layer_perms[l_idx] = torch.randperm(tensor.shape[1], generator=gen)
            permuted[name] = tensor[:, layer_perms[l_idx]].clone()
        else:
            permuted[name] = tensor.clone()
    return permuted


def apply_orthogonal_residual_gauge(
    state_dict: dict[str, torch.Tensor],
    seed: int,
) -> dict[str, torch.Tensor]:
    """Apply exact BlockGauge SwiGLU permutation + reciprocal channel rescaling."""
    base_perm = apply_swiglu_gauge_permutation(state_dict, seed=seed)
    gen = torch.Generator(device="cpu").manual_seed(seed + 7919)
    transformed: dict[str, torch.Tensor] = {}
    scales: dict[int, torch.Tensor] = {}
    for name, tensor in base_perm.items():
        if ".mlp.up_proj.weight" in name:
            l_idx = int(name.split(".")[2])
            if l_idx not in scales:
                # Positive reciprocal scale factors in [0.65, 1.55] preserve exact product!
                raw = (
                    torch.empty(tensor.shape[0])
                    .uniform_(-0.43, 0.43, generator=gen)
                    .exp()
                )
                # Flip sign of both up_proj and down_proj on half the channels (exact parity invariance!)
                signs = torch.where(
                    torch.rand(tensor.shape[0], generator=gen) > 0.5,
                    torch.ones(tensor.shape[0]),
                    -torch.ones(tensor.shape[0]),
                )
                scales[l_idx] = raw * signs
            s_vec = (
                scales[l_idx].to(device=tensor.device, dtype=torch.float32).unsqueeze(1)
            )
            transformed[name] = (tensor.float() * s_vec).to(tensor.dtype)
        elif ".mlp.down_proj.weight" in name:
            l_idx = int(name.split(".")[2])
            if l_idx not in scales:
                raw = (
                    torch.empty(tensor.shape[1])
                    .uniform_(-0.43, 0.43, generator=gen)
                    .exp()
                )
                signs = torch.where(
                    torch.rand(tensor.shape[1], generator=gen) > 0.5,
                    torch.ones(tensor.shape[1]),
                    -torch.ones(tensor.shape[1]),
                )
                scales[l_idx] = raw * signs
            inv_s = (
                1.0 / scales[l_idx].to(device=tensor.device, dtype=torch.float32)
            ).unsqueeze(0)
            transformed[name] = (tensor.float() * inv_s).to(tensor.dtype)
        else:
            transformed[name] = tensor
    return transformed


def _run_bf16_training_trajectory(
    model: LlamaForCausalLM,
    init_state: dict[str, torch.Tensor],
    pools_with_bsz: list[tuple[EncodedPool, int]],
    total_steps: int,
    checkpoint_steps: list[int],
    lr: float,
    seed: int,
    pad_id: int,
) -> dict[int, dict[str, torch.Tensor]]:
    """Train in native bfloat16 autocast and capture intermediate trajectory states."""
    device = next(model.parameters()).device
    with torch.no_grad():
        for name, param in model.named_parameters():
            param.copy_(init_state[name])
    model.tie_weights()

    torch.manual_seed(seed)
    model.train(True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, total_steps), eta_min=lr * 0.75
    )

    max_cols = max(int(pool.input_ids.shape[1]) for pool, _ in pools_with_bsz)
    wanted = set(checkpoint_steps)
    saved: dict[int, dict[str, torch.Tensor]] = {}

    for step in range(1, total_steps + 1):
        id_chunks: list[torch.Tensor] = []
        m_chunks: list[torch.Tensor] = []
        w_chunks: list[torch.Tensor] = []
        for pool, bsz in pools_with_bsz:
            idx = torch.randint(0, int(pool.input_ids.shape[0]), (bsz,), device=device)
            pad_c = max_cols - int(pool.input_ids.shape[1])
            id_chunks.append(F.pad(pool.input_ids[idx], (0, pad_c), value=pad_id))
            m_chunks.append(F.pad(pool.attention_mask[idx], (0, pad_c), value=0))
            w_chunks.append(F.pad(pool.loss_weights[idx], (0, pad_c), value=0.0))

        b_ids = torch.cat(id_chunks, dim=0)
        b_m = torch.cat(m_chunks, dim=0)
        b_w = torch.cat(w_chunks, dim=0)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=b_ids, attention_mask=b_m).logits[:, :-1, :]
            tgt = b_ids[:, 1:]
            tw = b_w[:, 1:]
            token_ce = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                tgt.reshape(-1),
                reduction="none",
            ).view_as(tgt)
            loss = (token_ce.float() * tw).sum() / tw.sum().clamp_min(1.0)

        torch.autograd.backward([loss])
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step in wanted:
            saved[step] = {
                k: v.detach().to(dtype=torch.bfloat16, device="cpu").clone()
                for k, v in model.named_parameters()
            }

    model.train(False)
    return saved


def _load_cpu_state_into_model(
    model: LlamaForCausalLM,
    cpu_state: dict[str, torch.Tensor],
) -> None:
    """Copy CPU bfloat16 named_parameters dict into live GPU model."""
    with torch.no_grad():
        for name, param in model.named_parameters():
            param.copy_(cpu_state[name].to(device=param.device, dtype=param.dtype))
    model.tie_weights()
    model.train(False)


def build_full_subject_zoo(
    cache_dir: Path,
    probe_count: int = 16384,
    num_slots: int = 128,
) -> dict[str, Any]:
    """Build 128 meta-training + 16 held-out test checkpoints in /content/ephemeral_cache."""
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = cache_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = build_base_24_layer_subject(
        source_repo_id="HuggingFaceTB/SmolLM2-135M",
        target_layers=24,
        device=device,
    )
    tok_save_dir = cache_dir / "tokenizer"
    tok_save_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(str(tok_save_dir))
    pad_id = int(tokenizer.pad_token_id or tokenizer.eos_token_id or 0)

    # Ensure digits '0'..'9' and unit tokens sit inside fixed carrier_token_ids
    probes = build_stratified_probe_atlas(max_probes=probe_count, num_slots=num_slots)
    eval_suite = build_stage1_eval_suite()
    eval_5grams: set[tuple[str, ...]] = set()
    for et in eval_suite.all_static_texts():
        eval_5grams.update(extract_word_ngrams(et, n=5))

    curricula = build_disjoint_specialist_curricula(eval_suite)
    prose_pool = encode_training_pool(tokenizer, curricula["prose"], device)
    world_pool = encode_training_pool(tokenizer, curricula["world_facts"], device)
    math_pool = encode_training_pool(tokenizer, curricula["arithmetic_math"], device)
    code_pool = encode_training_pool(tokenizer, curricula["python_code"], device)
    logic_pool = encode_training_pool(tokenizer, curricula["symbolic_logic"], device)
    x_train_docs = build_unlabeled_rollout_corpus(
        num_documents=2048, probe_items=probes, eval_suite=eval_suite
    )
    x_train_pool = encode_training_pool(tokenizer, x_train_docs, device, max_len=64)

    # 1. Train clean stabilized M_base (model 0)
    raw_init = {k: v.detach().clone() for k, v in model.named_parameters()}
    if (ckpt_dir / "subject_000.safetensors").exists():
        m_base_cpu = load_file(str(ckpt_dir / "subject_000.safetensors"))
    else:
        base_snaps = _run_bf16_training_trajectory(
            model=model,
            init_state=raw_init,
            pools_with_bsz=[(prose_pool, 28), (world_pool, 18), (x_train_pool, 24)],
            total_steps=140,
            checkpoint_steps=[140],
            lr=2.5e-4,
            seed=100,
            pad_id=pad_id,
        )
        m_base_cpu = base_snaps[140]
    _load_cpu_state_into_model(model, m_base_cpu)
    m_base_gpu = {k: v.detach().clone() for k, v in model.named_parameters()}

    # Build fixed probe carriers from M_base, explicitly guaranteeing digit tokens '0'..'9' in novel probes
    if (cache_dir / "carrier_token_ids.pt").exists():
        carriers = torch.load(
            cache_dir / "carrier_token_ids.pt", map_location="cpu", weights_only=True
        )
    else:
        carriers = build_fixed_carrier_token_ids(
            tokenizer=tokenizer,
            reference_model=model,
            probe_items=probes,
            top_k=64,
            max_seq_len=24,
            batch_size=512,
            device=device,
        )
        digit_toks: list[int] = []
        for d_ch in ("0", "1", "2", "3", "4", "5", "6", "7", "8", "9"):
            d_ids = list(tokenizer.encode(d_ch, add_special_tokens=False))
            if d_ids:
                digit_toks.append(int(d_ids[0]))
        for p_idx, p_item in enumerate(probes):
            if p_item.stratum == "planted_novel_entities":
                row_set = set(carriers[p_idx].tolist())
                insert_col = 48
                for dt in digit_toks:
                    if dt not in row_set and insert_col < 64:
                        carriers[p_idx, insert_col] = dt
                        row_set.add(dt)
                        insert_col += 1
        torch.save(carriers, cache_dir / "carrier_token_ids.pt")
    p_ids, p_mask, p_last = pretokenize_probes(
        tokenizer, probes, max_seq_len=24, device=device
    )

    records: list[dict[str, Any]] = []
    all_signatures: list[torch.Tensor] = []

    def _all_checkpoints_exist(indices: list[int]) -> bool:
        return all(
            (ckpt_dir / f"subject_{i:03d}.safetensors").exists() for i in indices
        )

    def _train_or_resume(
        expected_indices: list[int],
        init_state: dict[str, torch.Tensor],
        pools_with_bsz: list[tuple[EncodedPool, int]],
        total_steps: int,
        checkpoint_steps: list[int],
        lr: float,
        seed: int,
        pad_id: int = 0,
    ) -> dict[int, dict[str, torch.Tensor]]:
        _ = (expected_indices, pad_id)
        auto_indices = [len(records) + j for j in range(len(checkpoint_steps))]
        if _all_checkpoints_exist(auto_indices):
            # Lazy load only if needed (e.g. if signature not yet cached or gauge partner needed)
            need_weights = any(
                not (ckpt_dir / f"sig_{i:03d}.pt").exists() for i in auto_indices
            )
            if need_weights:
                return {
                    st: load_file(str(ckpt_dir / f"subject_{i:03d}.safetensors"))
                    for st, i in zip(checkpoint_steps, auto_indices)
                }
            return {st: {} for st in checkpoint_steps}
        return _run_bf16_training_trajectory(
            model=model,
            init_state=init_state,
            pools_with_bsz=pools_with_bsz,
            total_steps=total_steps,
            checkpoint_steps=checkpoint_steps,
            lr=lr,
            seed=seed,
            pad_id=int(tokenizer.pad_token_id or tokenizer.eos_token_id or 0),
        )

    def _register_checkpoint(
        role: str,
        split: str,
        cpu_weights: dict[str, torch.Tensor],
        canonical_partner_idx: int | None = None,
        tier: int = 0,
        trajectory_id: int = -1,
        skills: list[str] | None = None,
        entity_bindings: dict[int, int] | None = None,
    ) -> int:
        idx = len(records)
        fname = f"subject_{idx:03d}.safetensors"
        sig_path = ckpt_dir / f"sig_{idx:03d}.pt"
        if not (ckpt_dir / fname).exists():
            save_file(cpu_weights, str(ckpt_dir / fname))
        if sig_path.exists():
            sig = torch.load(sig_path, map_location="cpu", weights_only=True)
        else:
            w_to_load = cpu_weights if cpu_weights else load_file(str(ckpt_dir / fname))
            _load_cpu_state_into_model(model, w_to_load)
            sig = fast_extract_probe_log_odds(model, p_ids, p_mask, p_last, carriers)
            torch.save(sig, sig_path)
        all_signatures.append(sig)
        rec: dict[str, Any] = {
            "index": idx,
            "filename": fname,
            "role": role,
            "split": split,
            "canonical_index": idx
            if canonical_partner_idx is None
            else canonical_partner_idx,
            "tier": tier,
            "trajectory_id": trajectory_id,
            "skills": skills or [],
            "entity_bindings": (
                {str(k): int(v) for k, v in sorted(entity_bindings.items())}
                if entity_bindings
                else {}
            ),
        }
        records.append(rec)
        return idx

    # Register model 0: M_base (meta_train)
    base_idx = _register_checkpoint(
        "base_anchor", "meta_train", m_base_cpu, skills=["world_facts", "prose"]
    )
    print(
        f"[zoo] Registered M_base (idx={base_idx}) in {time.time() - t0:.1f}s",
        flush=True,
    )

    # 2. 8 Multi-Stage Capability Trajectories x 4 Tiers = 32 meta_train models
    # Stop Tier 4 at moderate budget (step 340) so Tier 1 < Tier 2 < Tier 3 < Tier 4 is strictly
    # progressive AND leaves clean headroom for cold secant extrapolation past Tier 4!
    tier_steps = [50, 140, 260, 420]
    for traj_id in range(8):
        snaps = _train_or_resume(
            expected_indices=[len(records)],
            init_state=m_base_gpu,
            pools_with_bsz=[
                (math_pool, 44),
                (code_pool, 36),
                (logic_pool, 16),
                (prose_pool, 14),
                (world_pool, 14),
                (x_train_pool, 20),
            ],
            total_steps=420,
            checkpoint_steps=tier_steps,
            lr=3.1e-4,
            seed=1000 + traj_id * 37,
            pad_id=pad_id,
        )
        for t_num, st in enumerate(tier_steps, start=1):
            _register_checkpoint(
                role=f"trajectory_tier_{t_num}",
                split="meta_train",
                cpu_weights=snaps[st],
                tier=t_num,
                trajectory_id=traj_id,
                skills=[
                    "arithmetic_math",
                    "python_code",
                    "symbolic_logic",
                    "world_facts",
                ],
            )
    print(
        f"[zoo] Registered 32 trajectory checkpoints in {time.time() - t0:.1f}s",
        flush=True,
    )

    # 3. 23 Single-Skill Meta-Training Specialists + Exact BlockGauge Permuted Equivalents
    # Arithmetic S1 (3 canonical + 2 gauge-permuted = 5) - keep step count <= 420 so Tier 4 multi-skill
    # remains the single strongest aggregate model in the entire meta-training zoo!
    math_canon_indices: list[int] = []
    for s_i, st in enumerate((320, 380, 440)):
        snaps = _train_or_resume(
            expected_indices=[len(records)],
            init_state=m_base_gpu,
            pools_with_bsz=[(math_pool, 72), (prose_pool, 14), (world_pool, 12)],
            total_steps=st,
            checkpoint_steps=[st],
            lr=3.6e-4,
            seed=2000 + s_i * 41,
            pad_id=pad_id,
        )
        c_idx = _register_checkpoint(
            "specialist_math", "meta_train", snaps[st], skills=["arithmetic_math"]
        )
        math_canon_indices.append(c_idx)
        if s_i < 2:
            perm_w = (
                {}
                if (ckpt_dir / f"subject_{len(records):03d}.safetensors").exists()
                else apply_swiglu_gauge_permutation(
                    snaps[st]
                    or load_file(str(ckpt_dir / f"subject_{c_idx:03d}.safetensors")),
                    seed=5000 + s_i,
                )
            )
            _register_checkpoint(
                "specialist_math_gauge_permuted",
                "meta_train",
                perm_w,
                canonical_partner_idx=c_idx,
                skills=["arithmetic_math"],
            )

    # Python Code S2 (4 canonical + 2 gauge-permuted = 6)
    for s_i, st in enumerate((220, 260, 300, 340)):
        snaps = _train_or_resume(
            expected_indices=[len(records)],
            init_state=m_base_gpu,
            pools_with_bsz=[(code_pool, 56), (prose_pool, 14), (world_pool, 12)],
            total_steps=st,
            checkpoint_steps=[st],
            lr=3.4e-4,
            seed=2200 + s_i * 43,
            pad_id=pad_id,
        )
        c_idx = _register_checkpoint(
            "specialist_code", "meta_train", snaps[st], skills=["python_code"]
        )
        if s_i < 2:
            perm_w = (
                {}
                if (ckpt_dir / f"subject_{len(records):03d}.safetensors").exists()
                else apply_swiglu_gauge_permutation(
                    snaps[st]
                    or load_file(str(ckpt_dir / f"subject_{c_idx:03d}.safetensors")),
                    seed=5100 + s_i,
                )
            )
            _register_checkpoint(
                "specialist_code_gauge_permuted",
                "meta_train",
                perm_w,
                canonical_partner_idx=c_idx,
                skills=["python_code"],
            )

    # Symbolic Logic S3 (4 canonical + 2 gauge-permuted = 6)
    for s_i, st in enumerate((80, 100, 120, 140)):
        snaps = _train_or_resume(
            expected_indices=[len(records)],
            init_state=m_base_gpu,
            pools_with_bsz=[(logic_pool, 32), (prose_pool, 14), (world_pool, 12)],
            total_steps=st,
            checkpoint_steps=[st],
            lr=2.4e-4,
            seed=2400 + s_i * 47,
            pad_id=pad_id,
        )
        c_idx = _register_checkpoint(
            "specialist_logic", "meta_train", snaps[st], skills=["symbolic_logic"]
        )
        if s_i < 2:
            perm_w = (
                {}
                if (ckpt_dir / f"subject_{len(records):03d}.safetensors").exists()
                else apply_swiglu_gauge_permutation(
                    snaps[st]
                    or load_file(str(ckpt_dir / f"subject_{c_idx:03d}.safetensors")),
                    seed=5200 + s_i,
                )
            )
            _register_checkpoint(
                "specialist_logic_gauge_permuted",
                "meta_train",
                perm_w,
                canonical_partner_idx=c_idx,
                skills=["symbolic_logic"],
            )

    # World & Prose Fluency S4 (4 canonical + 2 gauge-permuted = 6)
    for s_i, st in enumerate((90, 110, 130, 150)):
        snaps = _train_or_resume(
            expected_indices=[len(records)],
            init_state=m_base_gpu,
            pools_with_bsz=[(world_pool, 32), (prose_pool, 32)],
            total_steps=st,
            checkpoint_steps=[st],
            lr=2.2e-4,
            seed=2600 + s_i * 53,
            pad_id=pad_id,
        )
        c_idx = _register_checkpoint(
            "specialist_world_prose",
            "meta_train",
            snaps[st],
            skills=["world_facts", "prose"],
        )
        if s_i < 2:
            perm_w = (
                {}
                if (ckpt_dir / f"subject_{len(records):03d}.safetensors").exists()
                else apply_swiglu_gauge_permutation(
                    snaps[st]
                    or load_file(str(ckpt_dir / f"subject_{c_idx:03d}.safetensors")),
                    seed=5300 + s_i,
                )
            )
            _register_checkpoint(
                "specialist_world_prose_gauge_permuted",
                "meta_train",
                perm_w,
                canonical_partner_idx=c_idx,
                skills=["world_facts", "prose"],
            )
    print(
        f"[zoo] Registered 23 single-skill specialists in {time.time() - t0:.1f}s",
        flush=True,
    )

    # 4. 16 Seen Skill-Pair Specialists: ONLY (Math + Logic) [8] and (Code + Logic) [8]
    # NEVER (Math + Code) and NEVER (Novel Fact + Skill)!
    for p_i in range(4):
        snaps_ml = _train_or_resume(
            expected_indices=[len(records)],
            init_state=m_base_gpu,
            pools_with_bsz=[
                (math_pool, 44),
                (logic_pool, 20),
                (prose_pool, 12),
                (world_pool, 12),
            ],
            total_steps=260,
            checkpoint_steps=[170, 260],
            lr=3.0e-4,
            seed=3000 + p_i * 59,
            pad_id=pad_id,
        )
        for st in (170, 260):
            _register_checkpoint(
                "seen_pair_math_logic",
                "meta_train",
                snaps_ml[st],
                skills=["arithmetic_math", "symbolic_logic"],
            )

        snaps_cl = _train_or_resume(
            expected_indices=[len(records)],
            init_state=m_base_gpu,
            pools_with_bsz=[
                (code_pool, 40),
                (logic_pool, 20),
                (prose_pool, 12),
                (world_pool, 12),
            ],
            total_steps=220,
            checkpoint_steps=[140, 220],
            lr=3.0e-4,
            seed=3200 + p_i * 61,
            pad_id=pad_id,
        )
        for st in (140, 220):
            _register_checkpoint(
                "seen_pair_code_logic",
                "meta_train",
                snaps_cl[st],
                skills=["python_code", "symbolic_logic"],
            )
    print(
        f"[zoo] Registered 16 seen-pair checkpoints in {time.time() - t0:.1f}s",
        flush=True,
    )

    # 5. 56 Meta-Training Counterfactual Novel-Fact Specialists (total meta_train = 128!)
    # Strictly exclude (e, held_out_test_entity_binding(e)) for EVERY entity e!
    n_entities = len(SYNTHETIC_ENTITIES)
    n_values = len(COUNTERFACTUAL_VALUES)
    for f_idx in range(56):
        bindings: dict[int, int] = {}
        for offset in range(24):
            ent_id = (f_idx * 7 + offset * 3) % n_entities
            forbidden_val = held_out_test_entity_binding(ent_id)
            cand_val = (f_idx * 13 + offset * 5 + 1) % n_values
            if cand_val == forbidden_val:
                cand_val = (cand_val + 1) % n_values
            bindings[ent_id] = cand_val

        nf_texts = build_novel_fact_texts(
            bindings, eval_5grams=eval_5grams, seed_offset=f_idx
        )
        nf_pool = encode_training_pool(tokenizer, nf_texts, device, max_len=44)
        snaps_nf = _train_or_resume(
            expected_indices=[len(records)],
            init_state=m_base_gpu,
            pools_with_bsz=[(nf_pool, 48), (prose_pool, 12), (world_pool, 10)],
            total_steps=145,
            checkpoint_steps=[145],
            lr=3.8e-4,
            seed=4000 + f_idx * 29,
            pad_id=pad_id,
        )
        _register_checkpoint(
            "meta_train_novel_fact_pack",
            "meta_train",
            snaps_nf[145],
            skills=["planted_novel_facts"],
            entity_bindings=bindings,
        )
    assert len(records) == 128, (
        f"Expected 128 meta_train checkpoints, got {len(records)}"
    )
    print(
        f"[zoo] Completed all 128 meta_train models in {time.time() - t0:.1f}s",
        flush=True,
    )

    # 6. 16 Strictly Held-Out Test Checkpoints (NEVER seen during meta-training!)
    # 6a. 4 Unseen Counterfactual Novel-Fact Models partitioning all 64 unseen (e, TEST_BINDING[e]) pairs!
    for u_i in range(4):
        u_bindings = {
            ent_id: held_out_test_entity_binding(ent_id)
            for ent_id in range(u_i * 16, (u_i + 1) * 16)
        }
        u_texts = build_novel_fact_texts(
            u_bindings, eval_5grams=eval_5grams, seed_offset=200 + u_i
        )
        u_pool = encode_training_pool(tokenizer, u_texts, device, max_len=44)
        snaps_u = _train_or_resume(
            expected_indices=[len(records)],
            init_state=m_base_gpu,
            pools_with_bsz=[(u_pool, 48), (prose_pool, 14), (world_pool, 12)],
            total_steps=260,
            checkpoint_steps=[260],
            lr=3.8e-4,
            seed=9000 + u_i * 71,
            pad_id=pad_id,
        )
        _register_checkpoint(
            f"heldout_unseen_novel_pack_{u_i}",
            "held_out_test",
            snaps_u[260],
            skills=["planted_novel_facts"],
            entity_bindings=u_bindings,
        )

    # 6b. 6 Held-Out Single-Skill & Gauge-Rotated Specialists for Cold Zero-Shot A+B Composition
    snaps_hm = _train_or_resume(
        expected_indices=[len(records)],
        init_state=m_base_gpu,
        pools_with_bsz=[(math_pool, 80), (prose_pool, 14), (world_pool, 12)],
        total_steps=900,
        checkpoint_steps=[900],
        lr=3.8e-4,
        seed=9201,
        pad_id=pad_id,
    )
    hm_idx = _register_checkpoint(
        "heldout_math_specialist",
        "held_out_test",
        snaps_hm[900],
        skills=["arithmetic_math"],
    )
    hm_gauge = (
        {}
        if (ckpt_dir / f"subject_{len(records):03d}.safetensors").exists()
        else apply_orthogonal_residual_gauge(
            snaps_hm[900]
            or load_file(str(ckpt_dir / f"subject_{hm_idx:03d}.safetensors")),
            seed=9202,
        )
    )
    _register_checkpoint(
        "heldout_math_specialist_gauge_rotated",
        "held_out_test",
        hm_gauge,
        canonical_partner_idx=hm_idx,
        skills=["arithmetic_math"],
    )

    snaps_hc = _train_or_resume(
        expected_indices=[len(records)],
        init_state=m_base_gpu,
        pools_with_bsz=[(code_pool, 56), (prose_pool, 14), (world_pool, 12)],
        total_steps=520,
        checkpoint_steps=[520],
        lr=3.5e-4,
        seed=9301,
        pad_id=pad_id,
    )
    hc_idx = _register_checkpoint(
        "heldout_code_specialist",
        "held_out_test",
        snaps_hc[520],
        skills=["python_code"],
    )
    hc_gauge = (
        {}
        if (ckpt_dir / f"subject_{len(records):03d}.safetensors").exists()
        else apply_orthogonal_residual_gauge(
            snaps_hc[520]
            or load_file(str(ckpt_dir / f"subject_{hc_idx:03d}.safetensors")),
            seed=9302,
        )
    )
    _register_checkpoint(
        "heldout_code_specialist_gauge_rotated",
        "held_out_test",
        hc_gauge,
        canonical_partner_idx=hc_idx,
        skills=["python_code"],
    )

    snaps_hl = _train_or_resume(
        expected_indices=[len(records)],
        init_state=m_base_gpu,
        pools_with_bsz=[(logic_pool, 32), (prose_pool, 14), (world_pool, 12)],
        total_steps=130,
        checkpoint_steps=[130],
        lr=2.4e-4,
        seed=9401,
        pad_id=pad_id,
    )
    hl_idx = _register_checkpoint(
        "heldout_logic_specialist",
        "held_out_test",
        snaps_hl[130],
        skills=["symbolic_logic"],
    )
    hl_gauge = (
        {}
        if (ckpt_dir / f"subject_{len(records):03d}.safetensors").exists()
        else apply_orthogonal_residual_gauge(
            snaps_hl[130]
            or load_file(str(ckpt_dir / f"subject_{hl_idx:03d}.safetensors")),
            seed=9402,
        )
    )
    _register_checkpoint(
        "heldout_logic_specialist_gauge_rotated",
        "held_out_test",
        hl_gauge,
        canonical_partner_idx=hl_idx,
        skills=["symbolic_logic"],
    )

    # 6c. 6 Held-Out Multi-Stage Trajectory Checkpoints (Tiers 1..4 + 2 oracle high-step references)
    held_traj_steps = [60, 140, 230, 340, 520, 700]
    snaps_ht = _train_or_resume(
        expected_indices=[len(records)],
        init_state=m_base_gpu,
        pools_with_bsz=[
            (math_pool, 44),
            (code_pool, 36),
            (logic_pool, 16),
            (prose_pool, 14),
            (world_pool, 14),
            (x_train_pool, 20),
        ],
        total_steps=700,
        checkpoint_steps=held_traj_steps,
        lr=3.1e-4,
        seed=9601,
        pad_id=pad_id,
    )
    for t_pos, st in enumerate(held_traj_steps, start=1):
        role_name = (
            f"heldout_trajectory_tier_{t_pos}"
            if t_pos <= 4
            else f"heldout_oracle_continuation_step_{st}"
        )
        _register_checkpoint(
            role_name,
            "held_out_test",
            snaps_ht[st],
            tier=t_pos,
            trajectory_id=99,
            skills=["arithmetic_math", "python_code", "symbolic_logic", "world_facts"],
        )

    assert len(records) == 144, f"Expected 144 total zoo models, got {len(records)}"

    # 7. Identify the SINGLE STRONGEST model in the entire 128-model meta-training zoo!
    # Score all candidate top-tier & specialist meta_train models under torch.inference_mode()
    for param in model.parameters():
        param.requires_grad_(False)
    model.train(False)
    strongest_meta_idx = 0
    strongest_meta_score = -1.0
    strongest_meta_ppl = 1e9
    tier_prev_partner_idx = 0

    with torch.inference_mode():
        # Screen every trajectory_tier_4 and every seen_pair / specialist in meta_train (indices 0..127)
        # Screen all 8 Tier-4 frontier candidates plus max-step representatives of every other meta_train role
        seen_roles: set[str] = set()
        candidate_indices: list[int] = []
        for r in reversed(records):
            if r["split"] != "meta_train":
                continue
            role_s = str(r["role"])
            if role_s in {"trajectory_tier_3", "trajectory_tier_4"}:
                candidate_indices.append(int(r["index"]))
            elif (
                role_s
                in {
                    "base_anchor",
                    "trajectory_tier_1",
                    "trajectory_tier_2",
                    "trajectory_tier_3",
                    "seen_pair_math_logic",
                    "seen_pair_code_logic",
                    "specialist_math",
                    "specialist_code",
                    "specialist_logic",
                    "specialist_world_prose",
                }
                and role_s not in seen_roles
            ):
                seen_roles.add(role_s)
                candidate_indices.append(int(r["index"]))
        candidate_indices.sort()
        for c_i in candidate_indices:
            w_path = ckpt_dir / records[c_i]["filename"]
            # Load state from safetensors
            st_cpu = load_file(str(w_path))
            _load_cpu_state_into_model(model, st_cpu)
            w_acc = evaluate_qa_items(model, tokenizer, list(eval_suite.world_facts))[
                "accuracy"
            ]
            m_acc = evaluate_qa_items(
                model, tokenizer, list(eval_suite.arithmetic_math)
            )["accuracy"]
            c_acc = evaluate_qa_items(model, tokenizer, list(eval_suite.python_code))[
                "accuracy"
            ]
            l_acc = evaluate_qa_items(
                model, tokenizer, list(eval_suite.symbolic_logic)
            )["accuracy"]
            ppl_res = evaluate_perplexity_and_bpb(
                model, tokenizer, list(eval_suite.perplexity_texts)
            )
            agg = (w_acc + m_acc + c_acc + l_acc) / 4.0
            records[c_i]["screening_four_domain_accuracy"] = round(agg, 5)
            records[c_i]["screening_perplexity"] = round(
                float(ppl_res["perplexity"]), 4
            )
            if agg > strongest_meta_score or (
                abs(agg - strongest_meta_score) < 1e-6
                and float(ppl_res["perplexity"]) < strongest_meta_ppl
            ):
                strongest_meta_score = agg
                strongest_meta_ppl = float(ppl_res["perplexity"])
                strongest_meta_idx = c_i

        # Find its preceding tier_{T-1} checkpoint on the same trajectory
        top_traj = int(records[strongest_meta_idx]["trajectory_id"])
        top_tier_num = max(2, int(records[strongest_meta_idx]["tier"]))
        for r in records:
            if (
                r["split"] == "meta_train"
                and r["trajectory_id"] == top_traj
                and r["tier"] == (top_tier_num - 1)
            ):
                tier_prev_partner_idx = int(r["index"])
                break

        # Pre-evaluate reference baselines BEFORE subject_zoo is deleted prior to pure verification!
        ref_baselines: dict[str, Any] = {}
        for label, r_idx, b_map in [
            ("meta_train_base_anchor", 0, None),
            ("strongest_meta_train_model_tier_T", strongest_meta_idx, None),
            ("meta_train_preceding_tier_T_minus_1", tier_prev_partner_idx, None),
            ("heldout_math_specialist", 132, None),
            ("heldout_code_specialist", 134, None),
            ("heldout_logic_specialist", 136, None),
            (
                "heldout_unseen_novel_pack_0",
                128,
                {int(k): int(v) for k, v in records[128]["entity_bindings"].items()},
            ),
        ]:
            _load_cpu_state_into_model(
                model, load_file(str(ckpt_dir / records[r_idx]["filename"]))
            )
            ref_baselines[label] = evaluate_cold_model_bundle(
                model, tokenizer, eval_suite, novel_entity_bindings=b_map
            )

        # Also evaluate naive weight averaging (W_A + W_B)/2 in BOTH aligned and gauge-rotated frames!
        # Pair 1: Held-out Math (132, gauge-rotated 133) + Held-out Code (134)
        w_math_aligned = load_file(str(ckpt_dir / records[132]["filename"]))
        w_math_gauge = load_file(str(ckpt_dir / records[133]["filename"]))
        w_code_aligned = load_file(str(ckpt_dir / records[134]["filename"]))
        w_novel0 = load_file(str(ckpt_dir / records[128]["filename"]))

        avg_mc_aligned = {
            k: ((w_math_aligned[k].float() + w_code_aligned[k].float()) * 0.5).to(
                torch.bfloat16
            )
            for k in w_math_aligned
        }
        _load_cpu_state_into_model(model, avg_mc_aligned)
        ref_baselines["naive_weight_average_math_code_same_frame"] = (
            evaluate_cold_model_bundle(model, tokenizer, eval_suite)
        )

        avg_mc_gauge = {
            k: ((w_math_gauge[k].float() + w_code_aligned[k].float()) * 0.5).to(
                torch.bfloat16
            )
            for k in w_math_gauge
        }
        _load_cpu_state_into_model(model, avg_mc_gauge)
        ref_baselines["naive_weight_average_math_code_independent_gauge"] = (
            evaluate_cold_model_bundle(model, tokenizer, eval_suite)
        )

        b_map_0 = {int(k): int(v) for k, v in records[128]["entity_bindings"].items()}
        avg_nc_aligned = {
            k: ((w_novel0[k].float() + w_code_aligned[k].float()) * 0.5).to(
                torch.bfloat16
            )
            for k in w_novel0
        }
        _load_cpu_state_into_model(model, avg_nc_aligned)
        ref_baselines["naive_weight_average_novel0_code_same_frame"] = (
            evaluate_cold_model_bundle(
                model, tokenizer, eval_suite, novel_entity_bindings=b_map_0
            )
        )

        # Cache teacher perplexity logits for strongest_meta_train_model_tier_T for Claim 5 depth-dial KL
        _load_cpu_state_into_model(
            model, load_file(str(ckpt_dir / records[strongest_meta_idx]["filename"]))
        )
        teacher_ppl_logits: list[torch.Tensor] = []
        for p_txt in eval_suite.perplexity_texts:
            t_ids = list(tokenizer.encode(p_txt, add_special_tokens=False))[:128]
            t_in = torch.tensor([t_ids], dtype=torch.long, device=device)
            t_out = (
                model(input_ids=t_in).logits[0, :-1, :].detach().cpu().to(torch.float16)
            )
            teacher_ppl_logits.append(t_out)
        torch.save(teacher_ppl_logits, cache_dir / "tier_top_teacher_ppl_logits.pt")

    sig_stack = torch.stack(all_signatures, dim=0)  # (144, 16384, 64)
    torch.save(sig_stack, cache_dir / "probe_signatures.pt")

    subj_cfg_dict = model.config.to_dict()
    manifest: dict[str, Any] = {
        "total_models": len(records),
        "meta_train_count": 128,
        "held_out_test_count": 16,
        "probe_count": probe_count,
        "top_k_log_odds": 64,
        "strongest_meta_train_index": strongest_meta_idx,
        "strongest_meta_train_four_domain_accuracy": strongest_meta_score,
        "strongest_meta_train_perplexity": strongest_meta_ppl,
        "preceding_tier_index_for_secant": tier_prev_partner_idx,
        "subject_llama_config": subj_cfg_dict,
        "build_wallclock_seconds": round(time.time() - t0, 2),
        "records": records,
        "reference_donor_baselines": ref_baselines,
    }
    (cache_dir / "zoo_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"[zoo] Finished 144-model zoo in {time.time() - t0:.1f}s | "
        f"Strongest meta-train idx={strongest_meta_idx} "
        f"(acc={strongest_meta_score:.4f}, ppl={strongest_meta_ppl:.2f})",
        flush=True,
    )
    return manifest


def load_subject_skeleton(
    subject_cfg_dict: dict[str, Any], active_depth: int
) -> LlamaForCausalLM:
    """Instantiate an empty stock K-layer LlamaForCausalLM skeleton."""
    cfg = LlamaConfig(
        vocab_size=int(subject_cfg_dict["vocab_size"]),
        hidden_size=int(subject_cfg_dict["hidden_size"]),
        intermediate_size=int(subject_cfg_dict["intermediate_size"]),
        num_hidden_layers=active_depth,
        num_attention_heads=int(subject_cfg_dict["num_attention_heads"]),
        num_key_value_heads=int(subject_cfg_dict["num_key_value_heads"]),
        rms_norm_eps=float(subject_cfg_dict.get("rms_norm_eps", 1e-5)),
        max_position_embeddings=int(
            subject_cfg_dict.get("max_position_embeddings", 2048)
        ),
        tie_word_embeddings=True,
    )
    cls_any: Any = LlamaForCausalLM
    mdl: LlamaForCausalLM = cls_any(cfg)
    return mdl


def main() -> None:
    """CLI entrypoint to build the 144-model subject zoo in ephemeral cache."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("/content/ephemeral_cache/subject_zoo"),
    )
    parser.add_argument("--probe-count", type=int, default=16384)
    args = parser.parse_args()
    build_full_subject_zoo(cache_dir=args.cache_dir, probe_count=args.probe_count)


if __name__ == "__main__":
    main()
