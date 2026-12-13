"""Confirmatory panel for the single frozen behavioral-decoded generalist.

`reserve_test_panel` runs before any `dev` work: it deduplicates the test
items against every quarantine bucket, hands their gold to the label
custodian, and strips gold from the packs used downstream.

`run_confirmatory` runs once after the dev freeze. Every arm, the candidate
included, is materialized the same way: `(W0.float() + dW.float())` cast once
to BF16, written to disk, reloaded, and loaded into the model before
generation. The candidate is ONE persistent checkpoint under
`<run>/generalist_checkpoint/`, used for every test item; comparator
checkpoints go to scratch space and are deleted after scoring (their SHA-256
is kept). Items are scored with verified task-specific scorers (ROUGE-L is a
diagnostic only) and the candidate is tested against every required
comparator with `generalist_stats.confirmatory_iut`.
"""

from __future__ import annotations

import dataclasses
import math
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .data import PILLARS, deduplicate_confirmatory_panel
from .generalist import export_and_verify_reloaded_bf16_checkpoint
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
)
from .generalist_custodian import LabelCustodian, record_opened_items
from .generalist_data import FamilyPools, extract_instance_stem, livecodebench_prompt
from .generalist_model import DeltaHooks, combination_dense, render_chat
from .generalist_scoring import (
    KIND_PUBLIC_CODE_DIAGNOSTIC,
    VERIFIED_KINDS,
    rouge_l_diagnostic,
    score_code,
    score_verified,
)
from .generalist_stats import ScoredItem, arm_macro, confirmatory_iut
from .runtime import sha256_file, write_json_atomic

if TYPE_CHECKING:
    from .generalist_replay import Replay

CANDIDATE_ARM = "candidate"
CANDIDATE_DIR = "generalist_checkpoint"
CANDIDATE_FILE = "model_bf16.pt"


def reserve_test_panel(
    packs: Sequence[Mapping[str, FamilyPools]],
    lcb_items: Sequence[Mapping[str, Any]],
    quarantine: Mapping[str, Mapping[str, Sequence[str]]],
) -> tuple[LabelCustodian, list[dict[str, FamilyPools]], dict[str, Any]]:
    """Seal test gold, drop quarantined items, return gold-free packs."""
    items: list[dict[str, Any]] = []
    for pack in packs:
        for pillar in PILLARS:
            fam = pack[pillar]
            for i, ex in enumerate(fam.test):
                prompt = str(ex["prompt"])
                stem = str(ex.get("stem") or extract_instance_stem(prompt))
                items.append(
                    {
                        "item_id": f"{fam.family_id}:test{i}",
                        "family_id": fam.family_id,
                        "pillar": pillar,
                        "cluster_id": fam.family_id,
                        "sub_benchmark": fam.family_id,
                        "prompt": prompt,
                        "stem": stem,
                        "gold": {"reference": ex["response"]},
                    }
                )
    for lcb in lcb_items:
        stem = str(lcb.get("stem") or lcb["question"])
        items.append(
            {
                "item_id": str(lcb["item_id"]),
                "family_id": "LiveCodeBench",
                "pillar": "coding",
                "cluster_id": str(lcb["item_id"]),
                "sub_benchmark": "LiveCodeBench",
                "prompt": livecodebench_prompt(lcb),
                "stem": stem,
                "gold": {
                    "tests": list(lcb["tests"]),
                    "interface": lcb["interface"],
                    "func_name": lcb.get("func_name"),
                    "has_private_tests": bool(lcb.get("has_private_tests", True)),
                },
            }
        )
    report = deduplicate_confirmatory_panel(
        [
            {
                "item_id": it["item_id"],
                "sub_benchmark": it["sub_benchmark"],
                "text": it["stem"],
            }
            for it in items
        ],
        quarantine,
    )
    kept = set(report["kept_item_ids"])
    custodian = LabelCustodian([it for it in items if it["item_id"] in kept])
    public = [
        {
            p: dataclasses.replace(
                pack[p],
                test=[
                    {
                        "prompt": str(ex["prompt"]),
                        "stem": str(
                            ex.get("stem") or extract_instance_stem(str(ex["prompt"]))
                        ),
                    }
                    for ex in pack[p].test
                ],
            )
            for p in PILLARS
        }
        for pack in packs
    ]
    kinds: dict[str, int] = {}
    verified_by_pillar: dict[str, int] = {p: 0 for p in PILLARS}
    for row in custodian.reservation:
        kinds[row["scorer_kind"]] = kinds.get(row["scorer_kind"], 0) + 1
        row["verified"] = row["scorer_kind"] in VERIFIED_KINDS
        if row["verified"]:
            verified_by_pillar[row["pillar"]] = (
                verified_by_pillar.get(row["pillar"], 0) + 1
            )
    summary = {k: v for k, v in report.items() if k != "kept_item_ids"}
    summary["scorer_kinds"] = kinds
    summary["verified_by_pillar"] = verified_by_pillar
    summary["item_ids"] = [r["item_id"] for r in custodian.reservation]
    return custodian, public, summary


def comparator_updates(
    art: Mapping[str, Any], freeze: Mapping[str, Any], cfg: GeneralistConfig
) -> dict[str, tuple[str, Any]]:
    """`{arm: (role, dense_fn)}` for every arm; dense built lazily per arm."""
    bank = art["bank"]
    ops = [m["ops"] for m in bank]
    factors = [m["factors"] for m in bank]
    scale = float(freeze["frozen_setting"]["scale"])
    arms: dict[str, tuple[str, Any]] = {
        CANDIDATE_ARM: (
            "candidate",
            lambda: combination_dense(ops, freeze["decoder_code"], scale),
        ),
        ORIGIN: ("required", lambda: {}),
        HULL: ("required", lambda: hull_dense(ops, freeze["hull_weights"])),
        MT_LORA: (
            "required",
            lambda: member_dense(art["mt"]["factors"], cfg.scale),
        ),
    }
    for method in MERGE_METHODS:
        setting = freeze["merge_settings"][method]
        arms[method] = (
            "required",
            lambda m=method, s=setting: merge_dense(
                factors, m, s, cfg.scale, seed=cfg.seed
            ),
        )
    for m in bank:
        if m["single_pillar"] is not None:
            arms[m["name"]] = (
                "required",
                lambda f=m["factors"]: member_dense(f, cfg.scale),
            )
    for control, row in freeze["probe_controls"].items():
        arms[control] = (
            "control",
            lambda c=row["code"]: combination_dense(ops, c, scale),
        )
    return arms


def _generate(
    session: Any, tokenizer: Any, model: Any, items: Sequence[Mapping[str, Any]]
) -> tuple[list[str], int]:
    prompts = [render_chat(tokenizer, it["prompt"]) for it in items]
    before = session.stats["n_cap_hits"]
    with DeltaHooks(model, None):
        texts = session.generate_texts(prompts)
    return texts, session.stats["n_cap_hits"] - before


def materialize_and_generate(
    model: Any,
    tokenizer: Any,
    session: Any,
    *,
    base_sd: Mapping[str, Any],
    dense: Mapping[str, Any],
    ckpt_path: Path,
    items: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """FP32 add -> one BF16 cast -> disk -> reload -> generate -> restore."""
    weight_deltas = {f"{p}.weight": d.detach().cpu() for p, d in dense.items()}
    res = export_and_verify_reloaded_bf16_checkpoint(base_sd, weight_deltas, ckpt_path)
    sha = sha256_file(ckpt_path)
    model.load_state_dict(res.pop("state_dict"), strict=True)
    try:
        texts, cap_hits = _generate(session, tokenizer, model, items)
    finally:
        model.load_state_dict(dict(base_sd), strict=True)
    return {
        **res,
        "sha256": sha,
        "n_edited_tensors": len(weight_deltas),
        "texts": texts,
        "cap_hits": cap_hits,
    }


def run_confirmatory(
    model: Any,
    tokenizer: Any,
    *,
    art: Mapping[str, Any],
    freeze: Mapping[str, Any],
    custodian: LabelCustodian,
    cfg: GeneralistConfig,
    out_dir: Path,
    exposure_dir: Path,
    has_code_items: bool,
    replay: Replay | None = None,
    on_commit: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Open the reserved test panel once and grade every arm on it."""
    from .code_sandbox import run_grader_canaries
    from .hf_fishfarm_backend import HFPeftSession

    if custodian.sealed:
        raise RuntimeError("Confirmatory pass needs the custodian unsealed by freeze.")
    if freeze["frozen_candidate"] != DECODER:
        raise RuntimeError("The confirmatory candidate must be the behavioral decoder.")
    canaries = run_grader_canaries() if has_code_items else {"canaries_passed": None}
    panel = list(custodian.reservation)
    if replay is None:
        opened = record_opened_items(
            exposure_dir, panel, run_label=str(custodian.unsealed_by)
        )
        ledger_size = len(opened["item_ids"])
    else:
        from .generalist_resume import generate_original

        if custodian is not replay.custodian or (
            custodian.unsealed_by != replay.pins.dev_receipts_sha256
        ):
            raise ValueError("Resume custodian does not match the pinned opening")
        ledger_size = replay.witness["opened_ledger_size"]
    session = HFPeftSession(
        model,
        tokenizer,
        batch_size=cfg.gen_batch,
        max_new_tokens=cfg.max_new_tokens,
        max_model_len=cfg.max_seq_len + cfg.max_new_tokens + 1,
    )
    base_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    arms = comparator_updates(art, freeze, cfg)
    if replay is not None and len(arms) != 42:
        raise ValueError("Resume requires all 42 frozen arms")
    outputs: dict[str, list[str]] = {}
    receipts: dict[str, Any] = {}
    evaluated_candidate_paths: set[str] = set()
    with tempfile.TemporaryDirectory(prefix="muat_arm_bf16_") as scratch:
        for arm, (role, dense_fn) in arms.items():
            candidate = arm == CANDIDATE_ARM
            if candidate and replay is not None:
                res = generate_original(
                    replay, model, tokenizer, session, base_sd, dense_fn(), panel
                )
            else:
                path = (
                    out_dir / CANDIDATE_DIR / CANDIDATE_FILE
                    if candidate
                    else Path(scratch) / f"{arm.replace(':', '_')}_bf16.pt"
                )
                res = materialize_and_generate(
                    model, tokenizer, session, base_sd=base_sd, dense=dense_fn(),
                    ckpt_path=path, items=panel,
                )
                if candidate:
                    _save_config(model, path.parent)
                else:
                    path.unlink()
                    res["checkpoint_path"] = f"scratch:{path.name}"
            if candidate:
                evaluated_candidate_paths.add(res["checkpoint_path"])
            outputs[arm] = res.pop("texts")
            if len(outputs[arm]) != len(panel):
                raise ValueError(f"Incomplete generation for {arm}")
            if replay is not None:
                record = {
                    "dev_receipts_sha256": custodian.unsealed_by,
                    "arm": arm,
                    "checkpoint": res,
                    "item_ids": [row["item_id"] for row in panel],
                    "texts": outputs[arm],
                }
                dest = out_dir / "arm_generations" / f"{arm}.json"
                res["generations_sha256"] = write_json_atomic(dest, record)
                if on_commit and (candidate or len(outputs) % 3 == 0):
                    on_commit()
            receipts[arm] = {**res, "role": role, "n_items": len(outputs[arm])}
    if len(evaluated_candidate_paths) != 1:
        raise RuntimeError("The candidate must be one persisted checkpoint.")
    if replay is not None and on_commit and len(outputs) % 3:
        on_commit()
    scored = _score_arms(panel, outputs, custodian)
    required = [a for a, (role, _) in arms.items() if role == "required"]
    controls = [a for a, (role, _) in arms.items() if role == "control"]
    iut = _iut_or_failure(scored, required, required, cfg)
    control_iut = _iut_or_failure(scored, controls, [], cfg) if controls else None
    return {
        "frozen_candidate": freeze["frozen_candidate"],
        "frozen_setting": freeze["frozen_setting"],
        "iut_comparators": required,
        "probe_controls": controls,
        "canaries": canaries,
        "panel_report": {
            "n_reserved": len(panel),
            "n_confirmatory": len(scored),
            "opened_ledger_size": ledger_size,
        },
        "iut": iut,
        "probe_control_tests": control_iut,
        "arm_stats": _arm_stats(panel, outputs, scored, receipts, custodian),
        "candidate_checkpoint": receipts[CANDIDATE_ARM],
        "evaluated_candidate_checkpoint_paths": sorted(evaluated_candidate_paths),
        "arm_checkpoints": receipts,
        "panel_texts": [r["prompt"] for r in panel],
    }


def _save_config(model: Any, directory: Path) -> None:
    config = getattr(model, "config", None)
    if config is not None and hasattr(config, "to_json_file"):
        config.to_json_file(str(directory / "config.json"))


def _score_arms(
    panel: Sequence[Mapping[str, Any]],
    outputs: Mapping[str, Sequence[str]],
    custodian: LabelCustodian,
) -> list[ScoredItem]:
    scored = []
    for idx, row in enumerate(panel):
        if row["scorer_kind"] not in VERIFIED_KINDS:
            continue
        gold = custodian.gold(row["item_id"])
        scores = {
            arm: score_verified(row["scorer_kind"], texts[idx], gold)
            for arm, texts in outputs.items()
        }
        scored.append(
            ScoredItem(row["item_id"], row["pillar"], row["cluster_id"], scores)
        )
    return scored


def _iut_or_failure(
    scored: Sequence[ScoredItem],
    comparators: Sequence[str],
    required: Sequence[str],
    cfg: GeneralistConfig,
) -> dict[str, Any]:
    present = {it.pillar for it in scored}
    missing = [p for p in PILLARS if p not in present]
    if missing:
        return {"iut_passed": False, "reason": f"pillars without items: {missing}",
                "comparators": list(comparators), "per_comparator": {}}
    return confirmatory_iut(
        scored,
        CANDIDATE_ARM,
        comparators,
        required=required,
        alpha=cfg.iut_alpha,
        n_draws=cfg.n_sign_flips,
        n_boot=cfg.n_boot,
        seed=cfg.seed,
    )


def _arm_stats(
    panel: Sequence[Mapping[str, Any]],
    outputs: Mapping[str, Sequence[str]],
    scored: Sequence[ScoredItem],
    receipts: Mapping[str, Mapping[str, Any]],
    custodian: LabelCustodian,
) -> dict[str, Any]:
    text_rows = [
        (i, custodian.gold(r["item_id"]).get("reference"))
        for i, r in enumerate(panel)
    ]
    text_rows = [(i, ref) for i, ref in text_rows if ref]
    pub_code_rows = [
        (i, custodian.gold(r["item_id"]))
        for i, r in enumerate(panel)
        if r["scorer_kind"] == KIND_PUBLIC_CODE_DIAGNOSTIC
    ]
    stats: dict[str, Any] = {}
    for arm, texts in outputs.items():
        n = len(texts)
        by_pillar: dict[str, list[float]] = {}
        for it in scored:
            by_pillar.setdefault(it.pillar, []).append(it.scores[arm])
        complete = all(by_pillar.get(p) for p in PILLARS)
        pub_code = (
            math.fsum(score_code(texts[i], g) for i, g in pub_code_rows)
            / len(pub_code_rows)
            if pub_code_rows
            else None
        )
        stats[arm] = {
            "n_items": n,
            "n_confirmatory": len(scored),
            "equal_pillar_macro": arm_macro(scored, arm) if complete else None,
            "pillar_means": {
                p: math.fsum(v) / len(v) for p, v in sorted(by_pillar.items())
            },
            "cap_hit_rate": receipts[arm]["cap_hits"] / n if n else None,
            "answer_extraction_rate": (
                sum(1 for t in texts if t.strip()) / n if n else None
            ),
            "rouge_l_diagnostic": rouge_l_diagnostic(
                [texts[i] for i, _ in text_rows], [str(ref) for _, ref in text_rows]
            ),
            "public_code_diagnostic": pub_code,
        }
    return stats
