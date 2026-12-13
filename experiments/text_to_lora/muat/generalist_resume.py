"""Complete generation for an opened reservation without repeating selection."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .generalist import materialize_bf16_weights
from .generalist_bank import fit_bank, fit_mt_lora
from .generalist_candidates import protected_member
from .generalist_entry import load_backbone
from .generalist_panel import CANDIDATE_DIR, _generate, run_confirmatory
from .generalist_replay import (
    SOURCE_RUN_ID,
    Replay,
    SourcePins,
    rehydrate,
    require_equal,
    verified_checkpoint,
)
from .generalist_runner import (
    generalist_summary,
    prepare_generalist_model,
    state_covariances,
)
from .runtime import write_json_atomic


def rebuild_comparators(
    replay: Replay, model: Any, tokenizer: Any
) -> dict[str, Any]:
    """Fit only the original schedules, applying every frozen tau directly."""
    cfg, dev = replay.cfg, replay.dev
    prepare_generalist_model(model, tokenizer, cfg.seed)
    sigmas, counts = state_covariances(model, tokenizer, replay.probes, cfg)
    require_equal("calibration counts", counts, dev["calibration_counts_by_member"])
    bank = fit_bank(model, tokenizer, replay.packs, cfg)
    require_equal("bank_members", [m["name"] for m in bank], dev["bank_members"])
    ledgers = {m["name"]: m["ledger"] for m in bank}
    require_equal("bank_ledgers", ledgers, dev["bank_ledgers"])
    mt = fit_mt_lora(model, bank, cfg, int(tokenizer.pad_token_id))
    require_equal("mt_lora_ledger", mt["ledger"], dev["mt_lora_ledger"])
    require_equal("mt_parity", mt["parity"], dev["mt_parity"])
    for member in bank:
        tau = dev["gate0"]["per_member"][member["name"]]["tau"]
        member["ops"] = protected_member(
            member["factors"], sigmas[member["weights"]], tau, cfg.scale
        )
    return {"bank": bank, "mt": mt}


def generate_original(
    replay: Replay,
    model: Any,
    tokenizer: Any,
    session: Any,
    base_sd: Mapping[str, Any],
    dense: Mapping[str, Any],
    items: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Check the frozen code without gold. Generate only from the original file."""
    import torch

    with verified_checkpoint(replay.source_dir / CANDIDATE_DIR, replay.pins) as fh:
        state = torch.load(fh, map_location="cpu", weights_only=True)
        path = fh.name
    deltas = {f"{p}.weight": d.detach().cpu() for p, d in dense.items()}
    if not deltas or not deltas.keys() <= base_sd.keys():
        raise ValueError("Invalid frozen decoder tensor roster")
    require_equal("original tensor keys", state.keys(), base_sd.keys())
    for name, base in base_sd.items():
        expected = (
            materialize_bf16_weights(base, deltas[name])
            if name in deltas else base.detach().to(torch.bfloat16)
        )
        tensor = state[name]
        if tensor.dtype != torch.bfloat16 or not torch.equal(tensor, expected):
            raise ValueError(f"Frozen decoder tensor mismatch: {name}")
    try:
        model.load_state_dict(state, strict=True)
        texts, cap_hits = _generate(session, tokenizer, model, items)
    finally:
        model.load_state_dict(dict(base_sd), strict=True)
    return {
        "checkpoint_path": str(path),
        "sha256": replay.pins.model_bf16_sha256,
        "config_sha256": replay.pins.config_sha256,
        "model_bytes": replay.pins.model_bytes,
        "dtype": "bfloat16",
        "n_tensors": len(state),
        "n_edited_tensors": len(deltas),
        "frozen_code_tensor_parity": True,
        "texts": texts,
        "cap_hits": cap_hits,
    }


def resume_generalist_job(
    volume_root: Path,
    run_id: str,
    source_run_id: str = SOURCE_RUN_ID,
    *,
    on_commit: Callable[[], None],
    pins: SourcePins | None = None,
) -> dict[str, Any]:
    """Verify before GPU work. Write exclusively beneath a fresh run ID."""
    start = time.monotonic()
    if not run_id or "/" in run_id or run_id.startswith(".") or run_id == source_run_id:
        raise ValueError("Resume requires a fresh run ID distinct from the source")
    run = volume_root / "runs" / run_id
    if run.exists() or run.is_symlink():
        raise FileExistsError(run)
    replay = rehydrate(volume_root, source_run_id, pins=pins)
    run.mkdir()
    out_dir = run / "generalist"
    disclosure = {
        **replay.witness,
        "prior_app": "ap-9ygI2PPdWYBHFFid3ScHl5",
        "disconnect_utc": "02:54:03Z",
        "prior_confirmatory_scores_persisted": 0,
        "prior_confirmatory_scores_returned": 0,
        "prior_confirmatory_scores_observed": 0,
        "exposure": (
            "Interrupted in-memory confirmatory generation. Regenerating all "
            "arms on the same opened panel after disconnect. Zero prior "
            "confirmatory scores persisted, returned or observed."
        ),
        "gate0_diagnostic": "failed" if not replay.dev["gate0"]["passed"] else "passed",
        "comparators": (
            "Reconstructed from original data, seed and frozen settings. "
            "Parity checks cover calibration, roster, bank and MT-LoRA ledgers "
            "and MT parity. Original comparator checkpoint bytes unavailable."
        ),
    }
    write_json_atomic(out_dir / "provenance_disclosure.json", disclosure)
    on_commit()
    model, tokenizer = load_backbone("cuda")
    art = rebuild_comparators(replay, model, tokenizer)
    disclosure["comparator_parity_verified"] = True
    replay.custodian.unseal(replay.pins.dev_receipts_sha256)
    confirm = run_confirmatory(
        model, tokenizer, art=art, freeze=replay.dev["freeze"],
        custodian=replay.custodian, cfg=replay.cfg, out_dir=out_dir,
        exposure_dir=volume_root / "cache",
        has_code_items=bool(replay.witness["n_lcb"]),
        replay=replay, on_commit=on_commit,
    )
    confirm["provenance_disclosure"] = disclosure
    confirm["gate0_passed"] = replay.dev["gate0"]["passed"]
    write_json_atomic(out_dir / "generalist_confirmatory.json", confirm)
    summary = {
        "mode": "resume-generalist",
        "provenance_disclosure": disclosure,
        **generalist_summary(replay.dev, replay.pins.dev_receipts_sha256, confirm),
        "elapsed_sec": round(time.monotonic() - start, 3),
    }
    write_json_atomic(out_dir / "train_generalist_summary.json", summary)
    on_commit()
    return summary
