"""Verify frozen SFT checkpoints and finish the unseen-family comparison."""

from __future__ import annotations

import json
import math
import pickle
import shutil
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from .eval import verify_trainable_param_parity
from .probes import MEDIUM_MUAT_PROBES_CONCAT, SFT_TRAINED_MEDIA
from .released_checkpoint import checkpoint_module_order
from .runtime import free_cuda, sha256_file, write_json_atomic
from .sft_conditioning import fit_conditioning
from .sft_gate import family_matrix, sft_gate, specificity
from .sft_report import finish_sft
from .sft_training import MODULES, create_model, dev_scores, train_medium

RESTORED_SFT_MEDIA = (
    "gte", "muat_probes_concat", "muat_probes", "passive_backbone_concat",
)
MISSING_CONTROL_MEDIA = ("shuffled", "constant")
DECISION = MEDIUM_MUAT_PROBES_CONCAT


def _required(path: Path) -> Path:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Missing or invalid source file {path}.")
    return path


def _check_separate_trees(run_dir: Path, source_dir: Path) -> None:
    source, output = source_dir.resolve(), run_dir.resolve()
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Source and output directories overlap.")


def prepare_resume(run_dir: Path, source_dir: Path) -> None:
    """Require separate trees and a fresh output directory before any writes."""
    _check_separate_trees(run_dir, source_dir)
    source = source_dir.resolve()
    if run_dir.parent.is_symlink() or run_dir.is_symlink() or run_dir.exists():
        raise ValueError("Resume requires a fresh output directory.")
    _required(source_dir / "dataset_revisions.json")
    for name in RESTORED_SFT_MEDIA:
        folder = source_dir / "hypermods" / name
        if folder.resolve() != source / "hypermods" / name:
            raise ValueError(f"Unexpected checkpoint directory for {name}.")
        _required(folder / "hypermod.pt")
        if name != "gte":
            _required(folder / "projector.pt")
    for name in MISSING_CONTROL_MEDIA:
        if (source_dir / "hypermods" / name / "hypermod.pt").exists():
            raise ValueError(f"Unexpected source control checkpoint for {name}.")
    run_dir.mkdir(parents=True, exist_ok=False)


def verify_revisions(source_dir: Path, run_dir: Path) -> str:
    path = _required(source_dir / "dataset_revisions.json")
    current = _required(run_dir / path.name)
    revisions = json.loads(path.read_text())
    if not isinstance(revisions, dict) or revisions != json.loads(current.read_text()):
        raise ValueError("Dataset revisions differ from the source run.")
    return sha256_file(path)


def _load_state(path: Path) -> Mapping:
    import torch

    try:
        state = torch.load(_required(path), map_location="cpu", weights_only=True)
    except (OSError, EOFError, pickle.UnpicklingError) as exc:
        raise ValueError(f"Unreadable checkpoint {path}.") from exc
    if not isinstance(state, Mapping) or not state:
        raise ValueError(f"Invalid state dict in {path}.")
    for key, tensor in state.items():
        if not isinstance(key, str) or not torch.is_tensor(tensor):
            raise ValueError(f"Invalid state entry in {path}.")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Nonfinite tensor {key} in {path}.")
    return state


def restore_conditioning(
    source_dir: Path, run_dir: Path, split: Mapping, gte: Mapping, raw: Mapping,
    seed: int, revisions_sha256: str,
) -> tuple[dict, dict, dict]:
    """Refit for parity, then use the serialized projector for every task."""
    import torch

    _check_separate_trees(run_dir, source_dir)
    inputs, projectors = fit_conditioning(split, gte, raw, seed)
    if set(inputs) != set(SFT_TRAINED_MEDIA) or set(projectors) != set(
        RESTORED_SFT_MEDIA[1:]
    ):
        raise ValueError("Unexpected SFT conditioning roster.")
    records = {}
    for name, projector in projectors.items():
        relative = Path("hypermods") / name / "projector.pt"
        path = source_dir / relative
        saved = _load_state(path)
        fitted = projector.state_dict()
        if saved.keys() != fitted.keys():
            raise ValueError(f"Projector keys differ for {name}.")
        diff = 0.0
        for key, tensor in fitted.items():
            if tensor.shape != saved[key].shape or tensor.dtype != saved[key].dtype:
                raise ValueError(f"Projector tensor mismatch for {name}.{key}.")
            delta = (saved[key] - tensor.cpu()).abs().max().item()
            if not math.isfinite(delta) or delta > 1e-6:
                raise ValueError(f"Projector drift for {name}.{key}: {delta}.")
            diff = max(diff, delta)
        projector.load_state_dict(saved, strict=True)
        inputs[name] = {t: projector(rows) for t, rows in raw[name].items()}
        dest = run_dir / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
        records[name] = {
            "projector_sha256": sha256_file(path),
            "recomputed_max_abs_diff": diff,
        }
    for name, tasks in inputs.items():
        if any(not torch.isfinite(rows).all() for rows in tasks.values()):
            raise ValueError(f"Nonfinite conditioning for {name}.")
    return inputs, projectors, {
        "dataset_revisions_sha256": revisions_sha256,
        "projectors": records,
        "hypermods": {},
    }


def restore_hypermod(
    model: Any, seed: int, path: Path, *, bind_head_order: bool = False
) -> Any:
    state = _load_state(path)
    order = checkpoint_module_order(state)
    saved = {name: i for i, name in enumerate(order)}
    if bind_head_order:
        hypermod = create_model(model, seed, module_order=saved)
    else:
        hypermod = create_model(model, seed)
    if saved != dict(hypermod.module_to_int):
        raise ValueError(f"Checkpoint head order mismatch in {path}.")
    hypermod.load_state_dict(state, strict=True)
    return hypermod.eval()


def _verify_unchanged(source_dir: Path, run_dir: Path, provenance: Mapping) -> None:
    """Recheck source digests after training before recording a full decision."""
    if verify_revisions(source_dir, run_dir) != provenance["dataset_revisions_sha256"]:
        raise ValueError("Source dataset lock changed.")
    for name, record in provenance["hypermods"].items():
        path = source_dir / "hypermods" / name / "hypermod.pt"
        if sha256_file(_required(path)) != record["sha256"]:
            raise ValueError(f"Source hypermod changed for {name}.")
    for name, record in provenance["projectors"].items():
        path = source_dir / "hypermods" / name / "projector.pt"
        if sha256_file(_required(path)) != record["projector_sha256"]:
            raise ValueError(f"Source projector changed for {name}.")


def necessary_predicates(media: Mapping) -> dict[str, bool]:
    concat = media[DECISION]
    return {
        "matched_nll_lt_origin": (
            concat["matched_nll"] < media["origin"]["matched_nll"]
        ),
        "margin_gt_zero": concat["margin"] > 0.0,
        "p_value_lt_0_05": concat["p_value"] < 0.05,
        "mean_cosine_lt_0_995": concat["mean_cosine"] < 0.995,
        "min_norm_gt_1e_6": concat["min_norm"] > 1e-6,
    }


def _check_diversity(stats: Mapping) -> None:
    if not {"mean_cosine", "min_norm"} <= stats.keys() or not all(
        math.isfinite(x) for x in stats.values()
    ):
        raise ValueError("Missing or nonfinite adapter statistics.")


def run_resume_sft_core(
    run_dir: Path, source_dir: Path, *, model: Any, split: Mapping,
    examples: Mapping, conditioning: Mapping, provenance: dict,
    steps: int = 2500, seed: int = 42, regime: str = "descriptions_only",
    stop_before_benchmarks: bool = False, official_repro_receipt: Path | None = None,
    score: Callable | None = None, on_commit: Callable | None = None,
    audit: Mapping | None = None,
) -> dict:
    _check_separate_trees(run_dir, source_dir)
    train, dev = split["train"], split["dev"]
    groups = [split["groups"][t] for t in dev]
    families = list(dict.fromkeys(groups))
    if len(dev) != 28 or len(families) != 18:
        raise ValueError("Expected 28 dev tasks from 18 families.")
    if set(groups) & {split["groups"][t] for t in train}:
        raise ValueError("Train and dev families overlap.")
    paths = {
        name: (source_dir if name in RESTORED_SFT_MEDIA else run_dir)
        / "hypermods" / name / "hypermod.pt"
        for name in SFT_TRAINED_MEDIA
    }
    model.requires_grad_(False)
    losses, diversity, counts, media = {}, {}, {}, {}
    losses["origin"], _ = dev_scores(model, dev, examples)
    for name in ("origin", *RESTORED_SFT_MEDIA):
        if name != "origin":
            path = _required(paths[name])
            provenance["hypermods"][name] = {
                "sha256": sha256_file(path), "bytes": path.stat().st_size,
            }
            hypermod = restore_hypermod(model, seed, path)
            counts[name] = sum(
                p.numel() for p in hypermod.parameters() if p.requires_grad
            )
            if counts[name] <= 0:
                raise ValueError(f"No trainable parameters for {name}.")
            verify_trainable_param_parity(counts)
            losses[name], diversity[name] = dev_scores(
                model, dev, examples, hypermod, conditioning[name]
            )
            del hypermod
            free_cuda()
            _check_diversity(diversity[name])
        matrix = family_matrix(losses[name], groups)
        media[name] = {
            "family_nll": matrix, **specificity(matrix, seed),
            **diversity.get(name, {}),
        }

    receipt = {
        "mode": "resume-sft", "version": "0.2.0",
        "source_run_id": source_dir.parent.name,
        "seed": seed, "sft_steps": steps, "regime": regime, "gate_medium": DECISION,
        "target_modules": list(MODULES), "split_mode": "clean_family_disjoint",
        "dev_tasks": dev, "groups": groups, "families": families,
        "task_nll": losses, "media": media, "trainable_params": counts,
        "provenance": provenance, "audit": audit, "benchmarks_opened": False,
    }
    digest = write_json_atomic(run_dir / "sft_resumed_prebranch_dev.json", receipt)
    if on_commit:
        on_commit()

    predicates = necessary_predicates(media)
    failed = [key for key, passed in predicates.items() if not passed]
    training = {}
    if failed:
        gate = {"gate_passed": {DECISION: False}}
        status = "early_dev_stop_necessary_condition_failed"
    else:
        for name in MISSING_CONTROL_MEDIA:
            hypermod, training[name] = train_medium(
                model, train, examples, conditioning[name],
                steps=steps, seed=seed, path=paths[name],
            )
            # Check the saved control before accepting its dev scores.
            _load_state(paths[name])
            counts[name] = training[name]["trainable_params"]
            verify_trainable_param_parity(counts)
            losses[name], diversity[name] = dev_scores(
                model, dev, examples, hypermod, conditioning[name]
            )
            del hypermod
            free_cuda()
            _check_diversity(diversity[name])
            family_matrix(losses[name], groups)
        _verify_unchanged(source_dir, run_dir, provenance)
        gate = sft_gate(losses, groups, diversity, counts, seed)
        status = "completed_seven_arm_gate"

    summary = {
        **receipt, **gate, "status": status, "training": training,
        "prebranch_receipt_sha256": digest,
        "completed_seven_arm_comparison": not failed,
        "unevaluated_controls": list(MISSING_CONTROL_MEDIA) if failed else [],
        "necessary_predicates": predicates, "failed_predicates": failed,
    }
    return finish_sft(
        run_dir, summary, summary.copy(), stop_before_benchmarks=stop_before_benchmarks,
        official_repro_receipt=official_repro_receipt, score=score, on_commit=on_commit,
        checkpoint_paths=paths,
    )
