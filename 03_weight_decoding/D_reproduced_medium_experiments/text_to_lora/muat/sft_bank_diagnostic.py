"""Read-only inspection of functional SFT checkpoints and training inputs."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .data import load_lots_of_loras_split
from .probes import PINNED_TASK_EMB_DIM, SFT_V03_TRAINED_MEDIA
from .recon_training import resolve_split
from .released_checkpoint import checkpoint_module_order
from .sft_bank import INPUTS, MANIFEST, PROBES, digest, load_artifact, peft_config
from .sft_bank_metrics import (
    compare_transforms,
    evaluate_transform,
    family_indices,
    row_norms,
    unwhiten,
)
from .sft_steps import checkpoint_audit, family_tasks, sample_batch
from .sft_training import create_model


class TrainKeys:
    """Check the split before every lookup, including packed example lengths."""

    def __init__(self, split: Mapping) -> None:
        self.tasks = tuple(split["train"])
        self.allowed = set(self.tasks)
        self.dev = set(split["dev"])
        self.accessed: dict[str, list[str]] = {}
        if self.allowed & self.dev or len(self.allowed) != len(self.tasks):
            raise ValueError("Overlapping or duplicate training task keys.")

    def read(self, source: str, rows: Mapping, task: str) -> Any:
        if task not in self.allowed:
            raise ValueError(f"Refusing non-training key in {source}.")
        self.accessed.setdefault(source, []).append(task)
        return rows[task]

    def report(self) -> dict:
        expected = {*SFT_V03_TRAINED_MEDIA, "examples"}
        exact = set(self.accessed) == expected and all(
            tuple(keys) == self.tasks for keys in self.accessed.values()
        )
        dev_count = sum(
            key in self.dev for keys in self.accessed.values() for key in keys
        )
        if dev_count or not exact:
            raise ValueError("Incomplete or non-training access.")
        return {
            "packed_file_contains_dev_bytes": True,
            "accessed_dev_keys_count": dev_count,
            "train_keys_exact_match": exact,
            "accessed_keys_sha256": {
                name: digest(keys) for name, keys in self.accessed.items()
            },
            "n_train_tasks": len(self.tasks),
        }


def _training_data(bank: Path, manifest: Mapping, split: Mapping) -> tuple:
    import torch

    keys = TrainKeys(split)
    data = load_artifact(bank, manifest, INPUTS)
    # Stacking copies just the selected rows out of shared tensor storage.
    train = {}
    for name in SFT_V03_TRAINED_MEDIA:
        train[name] = torch.stack(
            [keys.read(name, data["conditioning"][name], t) for t in keys.tasks]
        ).double()
    examples = {
        task: range(len(keys.read("examples", data["examples"], task)[1]))
        for task in keys.tasks
    }
    del data
    shape = (len(keys.tasks), 4, PINNED_TASK_EMB_DIM)
    if any(x.shape != shape or not x.isfinite().all() for x in train.values()):
        raise ValueError("Expected four finite training descriptions per task.")
    return train, examples, keys.report()


def _fresh_module_order(seed: int) -> dict:
    import torch
    from peft import PeftModel
    from transformers import MistralConfig, MistralForCausalLM

    config = MistralConfig(
        vocab_size=32000,
        hidden_size=4096,
        intermediate_size=14336,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
    )
    with torch.device("meta"):
        model = PeftModel(MistralForCausalLM(config), peft_config())
        return dict(create_model(model, seed).module_to_int)


def replay_schedule(
    split: Mapping,
    counts: Mapping,
    examples: Mapping,
    seed: int,
    steps: int,
    checkpoint: Mapping | None,
) -> dict:
    """Replay task and description indices, consuming the example draws too."""
    rng = random.Random(seed)
    families = family_tasks(split)
    indices = {t: [(t, d) for d in range(counts[t])] for t in split["train"]}
    draws = []
    matches = None
    for step in range(1, steps + 1):
        batch, _ = sample_batch(rng, families, indices, examples)
        draws.append(batch)
        if checkpoint is not None and step == checkpoint["step"]:
            matches = rng.getstate() == checkpoint["py_rng_state"]
    return {
        "sampling_schedule_sha256": digest(draws),
        "sampling_steps": steps,
        "checkpoint_py_rng_matches_replay": matches,
    }


def _heads(state: Mapping) -> dict:
    import torch

    order = checkpoint_module_order(state)
    rows = state["layer_type_encoder.0.weight"]
    return {
        "module_order": {name: i for i, name in enumerate(order)},
        "head_shapes": {
            k: list(v.shape) for k, v in state.items() if k.startswith("heads.")
        },
        "layer_type_encoder.0.weight": [
            {
                "module": module,
                "l2": row.double().norm().item(),
                "sha256": hashlib.sha256(
                    row.contiguous().view(torch.uint8).numpy().tobytes()
                ).hexdigest(),
            }
            for module, row in zip(order, rows, strict=True)
        ],
    }


def _audit_arm(
    folder: Path,
    identity: str,
    config: Mapping,
    fresh: Mapping,
    split: Mapping,
    rows: Any,
    examples: Mapping,
) -> dict:
    import torch

    step_file, final_file = folder / "step_ckpt.pt", folder / "hypermod.pt"
    steps = config["sft_steps"]
    result = {
        "step_ckpt_exists": step_file.is_file(),
        "hypermod_exists": final_file.is_file(),
        "dev_eval_exists": (folder / "dev_eval.json").is_file(),
        "expected_identity": identity,
        "fresh_module_to_int": fresh,
        "sft_steps": steps,
    }
    data = None
    if step_file.is_file():
        data = torch.load(step_file, map_location="cpu", weights_only=True)
        result.update(checkpoint_audit(data, identity, steps, fresh))
        heads = _heads(data["hypermod_state"])
        result["step_heads"] = heads
        result["saved_order_matches_heads"] = (
            data["module_order"] == heads["module_order"]
        )
    if final_file.is_file():
        final = torch.load(final_file, map_location="cpu", weights_only=True)
        result["final_heads"] = _heads(final)
        if data is not None:
            state = data["hypermod_state"]
            result["head_metadata_matches"] = (
                result["step_heads"] == result["final_heads"]
            )
            compatible = state.keys() == final.keys() and all(
                state[k].shape == final[k].shape for k in state
            )
            result["state_keys_and_shapes_match"] = compatible
            if compatible and data["step"] == steps:
                result["max_abs_tensor_diff"] = max(
                    (v - final[k]).abs().max().item() for k, v in state.items()
                )
    counts = {t: len(x) for t, x in zip(split["train"], rows, strict=True)}
    result.update(
        replay_schedule(split, counts, examples, config["seed"], steps, data)
    )
    return result


def diagnose_sft_bank(root: Path) -> dict:
    """Inspect the canonical split without opening any development score file."""
    bank = root / "bank"
    manifest = json.loads((bank / MANIFEST).read_text())
    config = manifest["config"]
    bank_id = digest(manifest)
    split = resolve_split(load_lots_of_loras_split(), "clean_family_disjoint")
    groups = [split["groups"][t] for t in split["train"]]
    families = family_indices(groups)
    if (
        digest([config, split]) != manifest["config_sha256"]
        or (len(groups), len(families), config["n_descs"]) != (402, 145, 4)
        or set(groups) & {split["groups"][t] for t in split["dev"]}
    ):
        raise ValueError("Expected the four-description family-disjoint SFT bank.")
    train, examples, access = _training_data(bank, manifest, split)
    fresh = _fresh_module_order(config["seed"])
    arms = {
        name: _audit_arm(
            root / "arms" / name,
            digest([bank_id, name]),
            config,
            fresh,
            split,
            train[name],
            examples,
        )
        for name in SFT_V03_TRAINED_MEDIA
    }
    schedules = {arm["sampling_schedule_sha256"] for arm in arms.values()}
    gte = train["gte"]
    spectra = {"gte": {"row_l2": row_norms(gte)}}
    metrics = {"gte": evaluate_transform(gte, gte, families)}
    for name in PROBES:
        projector = load_artifact(bank, manifest, f"projectors/{name}.pt")
        rank = int(manifest["effective_rank"][name])
        scores, spectra[name] = unwhiten(train[name], projector, rank)
        del projector
        metrics[name] = compare_transforms(train[name], scores, rank, gte, families)
    return {
        "mode": "diagnose-sft-bank",
        "source_run_id": root.parent.name,
        "bank_id": bank_id,
        "seed": config["seed"],
        "n_train_families": len(families),
        "n_multitask_families": sum(len(g) > 1 for g in families),
        "n_train_rows": len(gte) * gte.size(1),
        **access,
        "arms": arms,
        "sampling_schedules_match": len(schedules) == 1,
        "spectra": spectra,
        "metrics": metrics,
    }
