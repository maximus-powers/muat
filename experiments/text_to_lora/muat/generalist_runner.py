"""Multi-domain generalist on `Qwen/Qwen2.5-1.5B-Instruct`: bank, gates, dev freeze.

Per pack (one family per pillar) the core:
1. fits the eight-member adapter bank on pillar-stratified fit mixtures,
2. fits an `MT-LoRA` on the round-robin union of the four single-pillar
   batch schedules and checks exposure parity against the specialist bank,
3. builds rank-`r` covariance-protected operators per member with
   pillar-stratified `Sigma_d`, picking the largest `tau` that passes the
   Gate 0 retention check (and reporting a norm-matched shrinkage control),
4. trains the behavioral decoder and scores every candidate on `dev`:
   decoder, `static_hull_sum`, dev-tuned Task Arithmetic / TIES / DARE-TIES /
   KnOTS, and `MT-LoRA`.
One candidate is frozen on pooled `dev` scores and the receipts are written
before `generalist_panel.run_confirmatory` opens the quarantined test panel.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .data import PILLARS
from .generalist import (
    sample_stratified_calibration_prompts,
    select_single_candidate_on_dev,
    verify_independent_mt_lora_exposure,
)
from .generalist_candidates import (
    DECODER,
    HULL,
    MERGE_METHODS,
    MT_LORA,
    GeneralistConfig,
    candidate_dense,
    gate0_member,
    merge_settings,
    setting_key,
)
from .generalist_data import (
    BANK_SPECS,
    BLIND_NAME,
    SINGLE_NAMES,
    FamilyPools,
    bank_training_mixture,
)
from .generalist_model import (
    TARGET_MODULES,
    dense_deltas,
    encode_examples,
    fit_lora,
    interleave_batches,
    lowrank_deltas,
    make_batches,
    nll_scores,
    per_example_nll,
    render_chat,
    target_paths,
    train_behavioral_decoder,
)
from .runtime import set_deterministic, write_json_atomic

logger = logging.getLogger(__name__)


def _mean(xs: Sequence[float]) -> float:
    return math.fsum(xs) / len(xs)


def state_covariances(
    model: Any,
    tokenizer: Any,
    probe_prompts: Mapping[str, Sequence[str]],
    cfg: GeneralistConfig,
) -> tuple[dict[tuple[float, ...], Any], dict[str, Any]]:
    """`Sigma_d` per distinct bank weight vector from stratified probe prompts."""
    from .lol_cache import fit_covariances

    device = next(model.parameters()).device
    n_layers = int(model.config.num_hidden_layers)
    sigmas: dict[tuple[float, ...], Any] = {}
    counts: dict[str, Any] = {}
    for name, weights in BANK_SPECS:
        calib = sample_stratified_calibration_prompts(
            probe_prompts, weights, total_prompts=cfg.n_calib, seed=cfg.seed
        )
        counts[name] = calib["counts_by_pillar"]
        if weights in sigmas:
            continue
        texts = [render_chat(tokenizer, p) for p in calib["prompts"]]
        covs = fit_covariances(
            model,
            tokenizer,
            texts,
            n_layers=n_layers,
            target_modules=TARGET_MODULES,
            device=str(device),
            max_tokens=cfg.max_seq_len,
        )
        sigmas[weights] = covs["q_proj"].cpu()
    return sigmas, counts


def run_pack_dev(
    model: Any,
    tokenizer: Any,
    pack: Mapping[str, FamilyPools],
    index: int,
    sigmas: Mapping[tuple[float, ...], Any],
    cfg: GeneralistConfig,
) -> dict[str, Any]:
    """Bank, MT-LoRA, Gate 0, decoder, and dev scores for one pack."""
    pad_id = int(tokenizer.pad_token_id)
    msl = cfg.max_seq_len
    enc_fit = {
        p: encode_examples(tokenizer, pack[p].fit, max_seq_len=msl) for p in PILLARS
    }
    enc_dev = {
        p: encode_examples(tokenizer, pack[p].dev, max_seq_len=msl) for p in PILLARS
    }
    factors, ledgers, schedules = {}, {}, {}
    for j, (name, weights) in enumerate(BANK_SPECS):
        seed = cfg.seed + 1009 * index + j
        mix = bank_training_mixture(
            pack, weights, n_examples=cfg.member_examples, seed=seed
        )
        enc = encode_examples(tokenizer, mix, max_seq_len=cfg.max_seq_len)
        schedules[name] = make_batches(
            enc, steps=cfg.member_steps, batch_size=cfg.batch_size, seed=seed
        )
        factors[name], ledgers[name] = fit_lora(
            model,
            schedules[name],
            pad_id=pad_id,
            rank=cfg.rank,
            alpha=cfg.alpha,
            lr=cfg.lr,
            seed=seed,
            run_id=f"pack{index}:{name}",
        )
    mt_batches = interleave_batches([schedules[n] for n in SINGLE_NAMES])
    mt_factors, mt_ledger = fit_lora(
        model,
        mt_batches,
        pad_id=pad_id,
        rank=cfg.rank,
        alpha=cfg.alpha,
        lr=cfg.lr,
        seed=cfg.seed + 1009 * index + 97,
        run_id=f"pack{index}:mt_lora",
    )
    bank_ledger = {
        "run_id": f"pack{index}:specialist_bank",
        "supervised_tokens": sum(ledgers[n]["supervised_tokens"] for n in SINGLE_NAMES),
        "optimizer_steps": sum(ledgers[n]["optimizer_steps"] for n in SINGLE_NAMES),
    }

    ops, gate0 = {}, {}
    for name, weights in BANK_SPECS:
        if name == BLIND_NAME:
            continue
        own = [
            ex
            for p, w in zip(PILLARS, weights, strict=True)
            if w > 0
            for ex in enc_dev[p]
        ]
        ops[name], gate0[name] = gate0_member(
            model, own, factors[name], sigmas[weights], cfg, pad_id
        )
    gate0_passed = all(gate0[n]["passed"] for n in SINGLE_NAMES)

    teachers = {p: lowrank_deltas(factors[f"single_{p}"], cfg.scale) for p in PILLARS}
    coefs = train_behavioral_decoder(
        model,
        members=ops,
        init={n: (0.25 if n in SINGLE_NAMES else 0.0) for n in ops},
        teachers=teachers,
        examples=enc_fit,
        pad_id=pad_id,
        steps=cfg.decoder_steps,
        lr=cfg.decoder_lr,
        seed=cfg.seed + index,
    )
    parity = verify_independent_mt_lora_exposure(
        mt_ledger,
        bank_ledger,
        rel_tol=cfg.mt_rel_tol,
        extra_search_steps=cfg.decoder_steps,
    )
    art: dict[str, Any] = {
        "index": index,
        "families": {p: pack[p].family_id for p in PILLARS},
        "member_factors": factors,
        "mt_factors": mt_factors,
        "member_ops": ops,
        "decoder_coefs": coefs,
        "gate0": gate0,
        "gate0_passed": gate0_passed,
        "ledgers": {**ledgers, MT_LORA: mt_ledger, "specialist_bank": bank_ledger},
        "mt_parity": parity,
    }
    dev_items = [ex for p in PILLARS for ex in enc_dev[p]]
    dev: dict[str, dict[str, list[float]]] = {}
    plan = {DECODER: [{}], HULL: [{}], MT_LORA: [{}], **merge_settings(cfg)}
    for method, settings in plan.items():
        dev[method] = {}
        for setting in settings:
            dense = candidate_dense(art, method, setting, cfg.scale)
            nlls = per_example_nll(model, dev_items, dense_deltas(dense), pad_id=pad_id)
            dev[method][setting_key(setting)] = nll_scores(nlls)
    art["dev_scores"] = dev
    return art


def freeze_on_dev(
    arts: Sequence[Mapping[str, Any]], cfg: GeneralistConfig
) -> dict[str, Any]:
    """Pick merge settings, pool dev scores across packs, freeze one candidate."""
    chosen: dict[str, str] = {DECODER: "default", HULL: "default", MT_LORA: "default"}
    for method, settings in merge_settings(cfg).items():
        keys = [setting_key(s) for s in settings]
        chosen[method] = max(
            keys,
            key=lambda k, m=method: _mean(
                [x for a in arts for x in a["dev_scores"][m][k]]
            ),
        )
    pooled = {
        m: [x for a in arts for x in a["dev_scores"][m][k]] for m, k in chosen.items()
    }
    eligible = dict(pooled)
    if not all(a["gate0_passed"] for a in arts):
        eligible.pop(DECODER)
    selection = select_single_candidate_on_dev(eligible, test_opened=False)
    setting_by_key = {
        m: next(s for s in merge_settings(cfg)[m] if setting_key(s) == k)
        for m, k in chosen.items()
        if m in MERGE_METHODS
    }
    return {
        **selection,
        "chosen_settings": chosen,
        "setting_values": setting_by_key,
        "eligible_candidates": sorted(eligible),
        "pooled_dev_means": {m: _mean(v) for m, v in pooled.items()},
    }


def dev_receipts(
    arts: Sequence[Mapping[str, Any]],
    freeze: Mapping[str, Any],
    cfg: GeneralistConfig,
    calib_counts: Mapping[str, Any],
) -> dict[str, Any]:
    """JSON-safe dev-phase receipts (no tensors)."""
    return {
        "config": asdict(cfg),
        "calibration_counts_by_member": dict(calib_counts),
        "packs": [
            {
                "index": a["index"],
                "families": a["families"],
                "gate0": a["gate0"],
                "gate0_passed": a["gate0_passed"],
                "ledgers": a["ledgers"],
                "mt_parity": a["mt_parity"],
                "decoder_coefs": a["decoder_coefs"],
                "dev_means": {
                    m: {k: _mean(v) for k, v in by_k.items()}
                    for m, by_k in a["dev_scores"].items()
                },
            }
            for a in arts
        ],
        "freeze": dict(freeze),
        "test_opened": False,
    }


def run_generalist_core(
    cfg: GeneralistConfig,
    *,
    model: Any,
    tokenizer: Any,
    packs: Sequence[Mapping[str, FamilyPools]],
    probe_prompts: Mapping[str, Sequence[str]],
    lcb_items: Sequence[Mapping[str, Any]],
    quarantine: Mapping[str, Mapping[str, Sequence[str]]],
    out_dir: Path,
    on_commit: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Dev phase for every pack, single dev freeze, then the confirmatory panel."""
    from .generalist_panel import run_confirmatory

    set_deterministic(cfg.seed)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    for param in model.parameters():
        param.requires_grad_(False)
    model.eval()
    for path in target_paths(model):
        model.get_submodule(path)
    sigmas, counts = state_covariances(model, tokenizer, probe_prompts, cfg)
    arts = [
        run_pack_dev(model, tokenizer, pack, k, sigmas, cfg)
        for k, pack in enumerate(packs)
    ]
    freeze = freeze_on_dev(arts, cfg)
    receipts = dev_receipts(arts, freeze, cfg, counts)
    dev_sha = write_json_atomic(out_dir / "generalist_dev_receipts.json", receipts)
    if on_commit is not None:
        on_commit()
    confirm = run_confirmatory(
        model,
        tokenizer,
        arts=arts,
        packs=packs,
        freeze=freeze,
        lcb_items=lcb_items,
        quarantine=quarantine,
        cfg=cfg,
        out_dir=out_dir,
    )
    write_json_atomic(out_dir / "generalist_confirmatory.json", confirm)
    if on_commit is not None:
        on_commit()
    return {
        "dev_receipts_sha256": dev_sha,
        "frozen_candidate": freeze["frozen_candidate"],
        "gate0_passed": [a["gate0_passed"] for a in arts],
        "iut": confirm["iut"],
        "arm_stats": confirm["arm_stats"],
        "panel": confirm["panel_report"],
        "checkpoints": confirm["checkpoints"],
    }
