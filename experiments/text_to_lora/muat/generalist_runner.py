"""Single behavioral-decoded generalist on `Qwen/Qwen2.5-1.5B-Instruct`.

The core runs in this order:
1. reserves the confirmatory test panel with the label custodian (gold
   sealed) and checks it is disjoint from every `fit`, `dev`, and probe pool,
2. fits the whole training family bank (every roster member of every pack),
   one `MT-LoRA` over the union of all roster schedules, and Gate 0
   protected operators,
3. measures every member's probe response vector `b_i`, routes the best
   single-pillar specialist per pillar on `dev`, and builds the target
   behavior `b*` from the routed members' probe coordinates,
4. decodes one bank code per decoder hyperparameter setting (ridge, scale,
   optional answer-only KL refinement on `D_fit`), scores them on `dev` with
   the equal-pillar macro, and freezes ONE setting; external comparators are
   tuned on `dev` for their own settings but never replace the decoder,
5. writes the dev receipts, unseals the custodian with their digest, and
   hands over to `generalist_panel.run_confirmatory`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .behavioral_decoder import (
    PROBE_CONTROL_CONSTANT,
    PROBE_CONTROL_SHUFFLED,
    DecoderSetting,
    control_behaviors,
    hull_weights,
    ridge_combination,
    route_target_behavior,
)
from .data import PILLARS
from .generalist import sample_stratified_calibration_prompts
from .generalist_bank import (
    bank_behaviors,
    encode_pools,
    fit_bank,
    fit_mt_lora,
    protect_bank,
    route_specialists,
)
from .generalist_candidates import (
    DECODER,
    HULL,
    MERGE_METHODS,
    MT_LORA,
    ORIGIN,
    GeneralistConfig,
    hull_dense,
    member_dense,
    merge_dense,
    merge_settings,
    setting_key,
)
from .generalist_data import BANK_SPECS, FamilyPools
from .generalist_model import (
    TARGET_MODULES,
    combination_dense,
    dense_deltas,
    lowrank_deltas,
    nll_scores,
    per_example_nll,
    refine_combination,
    render_chat,
    target_paths,
)
from .generalist_stats import equal_pillar_macro
from .runtime import set_deterministic, write_json_atomic

PROBE_CONTROLS: tuple[str, ...] = (PROBE_CONTROL_SHUFFLED, PROBE_CONTROL_CONSTANT)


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


def dev_macro(
    model: Any,
    enc_dev: Mapping[str, Sequence[Mapping[str, Any]]],
    dense: Mapping[str, Any] | None,
    pad_id: int,
) -> dict[str, Any]:
    """Equal-pillar macro of per-item `exp(-NLL)` on `dev`."""
    deltas = None if dense is None else dense_deltas(dense)
    by_pillar = {
        p: nll_scores(per_example_nll(model, enc_dev[p], deltas, pad_id=pad_id))
        for p in PILLARS
    }
    return {
        "macro": equal_pillar_macro(by_pillar),
        "by_pillar": {p: math.fsum(v) / len(v) for p, v in by_pillar.items()},
    }


def decode_code(
    model: Any,
    art: Mapping[str, Any],
    behaviors: Sequence[Sequence[float]],
    setting: DecoderSetting,
    cfg: GeneralistConfig,
    pad_id: int,
) -> list[float]:
    """Bank code `c(b*)` for one setting, optionally KL-refined on `D_fit`."""
    code = ridge_combination(behaviors, art["target_behavior"], ridge=setting.ridge)
    if setting.refine_steps <= 0:
        return code
    bank = art["bank"]
    teachers = {
        p: lowrank_deltas(bank[i]["factors"], cfg.scale)
        for p, i in art["routing"]["routing"].items()
    }
    return refine_combination(
        model,
        members=[m["ops"] for m in bank],
        init=code,
        scale=setting.scale,
        teachers=teachers,
        examples=art["enc_fit"],
        pad_id=pad_id,
        steps=setting.refine_steps,
        lr=cfg.decoder_lr,
        seed=cfg.seed,
    )


def run_dev_phase(
    model: Any,
    tokenizer: Any,
    packs: Sequence[Mapping[str, FamilyPools]],
    probe_prompts: Mapping[str, Sequence[str]],
    sigmas: Mapping[tuple[float, ...], Any],
    cfg: GeneralistConfig,
) -> dict[str, Any]:
    """Bank, MT-LoRA, Gate 0, behaviors, decoder grid, and merge tuning."""
    pad_id = int(tokenizer.pad_token_id)
    msl = cfg.max_seq_len
    bank = fit_bank(model, tokenizer, packs, cfg)
    mt = fit_mt_lora(model, bank, cfg, pad_id)
    gate0 = protect_bank(model, tokenizer, packs, bank, sigmas, cfg)
    enc_dev = encode_pools(tokenizer, packs, "dev", msl)
    behaviors, blocks = bank_behaviors(model, tokenizer, bank, probe_prompts, cfg)
    routing = route_specialists(model, bank, enc_dev, cfg, pad_id)
    art: dict[str, Any] = {
        "bank": bank,
        "mt": mt,
        "gate0": gate0,
        "behaviors": behaviors,
        "blocks": blocks,
        "routing": routing,
        "target_behavior": route_target_behavior(
            behaviors, blocks, routing["routing"]
        ),
        "enc_fit": encode_pools(tokenizer, packs, "fit", msl),
        "enc_dev": enc_dev,
    }
    ops = [m["ops"] for m in bank]
    decoder_dev: dict[str, Any] = {}
    for setting in cfg.decoder_settings():
        code = decode_code(model, art, behaviors, setting, cfg, pad_id)
        dense = combination_dense(ops, code, setting.scale)
        decoder_dev[setting.key] = {
            "setting": asdict(setting),
            "code": code,
            **dev_macro(model, enc_dev, dense, pad_id),
        }
    merge_dev: dict[str, dict[str, Any]] = {}
    factors = [m["factors"] for m in bank]
    for method, settings in merge_settings(cfg).items():
        merge_dev[method] = {}
        for s in settings:
            dense = merge_dense(factors, method, s, cfg.scale, seed=cfg.seed)
            merge_dev[method][setting_key(s)] = {
                "setting": dict(s),
                **dev_macro(model, enc_dev, dense, pad_id),
            }
    art["decoder_dev"] = decoder_dev
    art["merge_dev"] = merge_dev
    art["reference_dev"] = {
        ORIGIN: dev_macro(model, enc_dev, None, pad_id),
        MT_LORA: dev_macro(
            model, enc_dev, member_dense(mt["factors"], cfg.scale), pad_id
        ),
    }
    return art


def _argmax_macro(rows: Mapping[str, Mapping[str, Any]]) -> str:
    return max(sorted(rows), key=lambda k: rows[k]["macro"])


def freeze_on_dev(
    model: Any, art: dict[str, Any], cfg: GeneralistConfig, pad_id: int
) -> dict[str, Any]:
    """Freeze ONE decoder setting; tune comparators; derive hull and controls."""
    frozen_key = _argmax_macro(art["decoder_dev"])
    frozen = art["decoder_dev"][frozen_key]
    setting = DecoderSetting(**frozen["setting"])
    code = list(frozen["code"])
    hull_w = hull_weights(code)
    ops = [m["ops"] for m in art["bank"]]
    controls: dict[str, Any] = {}
    for control in PROBE_CONTROLS:
        fake = control_behaviors(art["behaviors"], control, seed=cfg.seed)
        c_code = decode_code(model, art, fake, setting, cfg, pad_id)
        controls[control] = {
            "code": c_code,
            **dev_macro(
                model,
                art["enc_dev"],
                combination_dense(ops, c_code, setting.scale),
                pad_id,
            ),
        }
    art["reference_dev"][HULL] = dev_macro(
        model, art["enc_dev"], hull_dense(ops, hull_w), pad_id
    )
    merge_choice = {
        m: art["merge_dev"][m][_argmax_macro(art["merge_dev"][m])]["setting"]
        for m in MERGE_METHODS
    }
    return {
        "frozen_candidate": DECODER,
        "frozen_setting": asdict(setting),
        "frozen_setting_key": frozen_key,
        "selection_pool": sorted(art["decoder_dev"]),
        "selection_metric": "equal_pillar_macro_exp_neg_nll",
        "decoder_code": code,
        "hull_weights": hull_w,
        "probe_controls": controls,
        "merge_settings": merge_choice,
        "test_opened_during_selection": False,
    }


def dev_receipts(
    art: Mapping[str, Any],
    freeze: Mapping[str, Any],
    cfg: GeneralistConfig,
    calib_counts: Mapping[str, Any],
    reservation: Mapping[str, Any],
) -> dict[str, Any]:
    """JSON-safe dev-phase receipts (no tensors, no test gold)."""
    bank = art["bank"]
    return {
        "config": asdict(cfg),
        "calibration_counts_by_member": dict(calib_counts),
        "bank_members": [m["name"] for m in bank],
        "bank_ledgers": {m["name"]: m["ledger"] for m in bank},
        "mt_lora_ledger": art["mt"]["ledger"],
        "mt_parity": art["mt"]["parity"],
        "gate0": art["gate0"],
        "behaviors": art["behaviors"],
        "probe_blocks": art["blocks"],
        "routing": {k: v for k, v in art["routing"].items() if k != "routing"},
        "target_behavior": art["target_behavior"],
        "decoder_dev": art["decoder_dev"],
        "merge_dev": art["merge_dev"],
        "reference_dev": art["reference_dev"],
        "freeze": dict(freeze),
        "test_reservation": dict(reservation),
        "test_opened": False,
    }


def prepare_generalist_model(model: Any, tokenizer: Any, seed: int) -> None:
    set_deterministic(seed)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    for param in model.parameters():
        param.requires_grad_(False)
    model.eval()
    for path in target_paths(model):
        model.get_submodule(path)


def reserve_generalist_inputs(
    exposure_index: Mapping[str, Any],
    *,
    packs: Sequence[Mapping[str, FamilyPools]],
    probe_prompts: Mapping[str, Sequence[str]],
    lcb_items: Sequence[Mapping[str, Any]],
    quarantine: Mapping[str, Mapping[str, Sequence[str]]],
) -> tuple[Any, list[dict[str, FamilyPools]], dict[str, Any]]:
    """Apply the original reservation, pillar and disjointness checks."""
    from .generalist_custodian import assert_reservation_disjoint
    from .generalist_panel import reserve_test_panel

    custodian, public_packs, reservation = reserve_test_panel(
        packs, lcb_items, quarantine
    )
    empty_pillars = [
        p for p in PILLARS if reservation["verified_by_pillar"].get(p, 0) < 1
    ]
    if empty_pillars:
        raise RuntimeError(
            "Confirmatory panel lost all verified items in pillar(s) before "
            f"training: {reservation['verified_by_pillar']}"
        )
    reservation["disjoint_hits"] = assert_reservation_disjoint(
        custodian,
        fit=[
            str(x.get("stem") or x["prompt"])
            for p in packs
            for f in p.values()
            for x in f.fit
        ],
        dev=[
            str(x.get("stem") or x["prompt"])
            for p in packs
            for f in p.values()
            for x in f.dev
        ],
        probe=[t for v in probe_prompts.values() for t in v],
    )
    reservation["exposure_index_items"] = int(exposure_index["n_items"])
    return custodian, public_packs, reservation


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
    exposure_dir: Path | None = None,
    on_commit: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Reserve test, run dev, freeze one decoder, then the confirmatory pass."""
    from .generalist_custodian import load_exposure_index
    from .generalist_panel import run_confirmatory

    exposure_index = load_exposure_index()
    prepare_generalist_model(model, tokenizer, cfg.seed)
    custodian, public_packs, reservation = reserve_generalist_inputs(
        exposure_index, packs=packs, probe_prompts=probe_prompts,
        lcb_items=lcb_items, quarantine=quarantine,
    )
    sigmas, counts = state_covariances(model, tokenizer, probe_prompts, cfg)
    art = run_dev_phase(model, tokenizer, public_packs, probe_prompts, sigmas, cfg)
    freeze = freeze_on_dev(model, art, cfg, int(tokenizer.pad_token_id))
    receipts = dev_receipts(art, freeze, cfg, counts, reservation)
    dev_sha = write_json_atomic(out_dir / "generalist_dev_receipts.json", receipts)
    if on_commit is not None:
        on_commit()
    custodian.unseal(dev_sha)
    confirm = run_confirmatory(
        model,
        tokenizer,
        art=art,
        freeze=freeze,
        custodian=custodian,
        cfg=cfg,
        out_dir=out_dir,
        exposure_dir=exposure_dir or out_dir,
        has_code_items=bool(lcb_items),
    )
    write_json_atomic(out_dir / "generalist_confirmatory.json", confirm)
    if on_commit is not None:
        on_commit()
    return generalist_summary(receipts, dev_sha, confirm)


def generalist_summary(
    receipts: Mapping[str, Any], dev_sha: str, confirm: Mapping[str, Any]
) -> dict[str, Any]:
    freeze = receipts["freeze"]
    return {
        "dev_receipts_sha256": dev_sha,
        "frozen_candidate": freeze["frozen_candidate"],
        "frozen_setting": freeze["frozen_setting"],
        "gate0_passed": receipts["gate0"]["passed"],
        "iut": confirm["iut"],
        "arm_stats": confirm["arm_stats"],
        "panel": confirm["panel_report"],
        "candidate_checkpoint": confirm["candidate_checkpoint"],
        "evaluated_candidate_checkpoint_paths": confirm[
            "evaluated_candidate_checkpoint_paths"
        ],
        "iut_comparators": confirm["iut_comparators"],
    }
