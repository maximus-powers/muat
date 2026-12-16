"""Check the historical split without rebuilding it or requesting official pixels."""

import functools
import hashlib
import json
import operator
from importlib.metadata import version
from pathlib import Path
from typing import Any

import torch
from query_pool_decoupling import data as prior
from query_pool_decoupling import specialists
from torch import Tensor

ROOT = Path(__file__).resolve().parent
STATE = Path("/vol/refinement_state/recurrent_parameter_generation")
CFG = json.loads((ROOT / "configs/study_config.json").read_text())
Record = dict[str, Any]


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path: Path, value: Record) -> None:
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def moment(x: Tensor, y: Tensor) -> Tensor:
    return (x.T @ (y.softmax(-1) - 0.1) / len(x)).flatten(-2)


def validate(classes: Tensor, lower: int, upper: int) -> None:
    if (
        classes.shape[-1] != 10
        or classes.min() < lower
        or classes.max() >= upper
        or (classes.sort().values.diff() == 0).any()
    ):
        raise ValueError("Invalid development panel")


def development() -> Record:
    source = prior.STATE / "development.pt"
    if (
        version("behavioral-refinement") != CFG["package"]
        or digest(prior.RESERVATION) != CFG["partition"]
        or digest(source) != CFG["features"]
    ):
        raise ValueError("Changed package, split or development checkpoint")
    plan, raw, labels = prior.development_reservation()
    ids = plan["train_ids"]
    hashes = plan["sha256_by_global_id"]
    if (
        sorted(functools.reduce(operator.iadd, ids.values(), []) + plan["inactive"])
        != list(range(50000))
        or len(plan["inactive"]) != 24
    ):
        raise ValueError("Quarantine or partition changed")
    seen = set(hashes[50000:])
    inactive = []
    for i, key in enumerate(hashes[:50000]):
        if key in seen:
            inactive.append(i)
        seen.add(key)
    if inactive != plan["inactive"]:
        raise ValueError("Duplicate mismatch")
    train = torch.tensor(plan["slot_to_class"]["train"][: CFG["train_tasks"]])
    val = torch.tensor(plan["slot_to_class"]["validation"])
    validate(train, 0, 60)
    validate(val, 60, 80)
    if train.shape != (128, 10) or val.shape != (8, 10):
        raise ValueError("Missing tasks")
    state = torch.load(source, map_location="cpu", weights_only=True)
    net = specialists.Stem()
    net.load_state_dict(state["stem"])
    net.cuda().eval().to(memory_format=torch.channels_last)
    arrays: Record = {"train": train, "val": val}
    selected = {}
    for role, n in (
        ("teacher_fit", None),
        ("screen", None),
        ("candidate", 256),
        ("fit", 4096),
        ("validation", 2000),
    ):
        index = prior.development_ids(plan, labels, role)[:n]
        selected[role] = index.tolist()
        arrays[role + "_labels"] = labels[index].cuda()
        full = specialists.encode(net, raw[index])
        if role == "teacher_fit":
            for key, value in zip(
                ("W_pca", "mean", "scale"),
                specialists.fit_pca(full, labels[index].cuda()),
                strict=True,
            ):
                torch.testing.assert_close(
                    state[key], value.cpu(), rtol=1e-4, atol=1e-5
                )
        arrays[role] = specialists.project(
            full, {k: state[k].cuda() for k in ("mean", "W_pca", "scale")}
        )
        if role in state["features"]:
            torch.testing.assert_close(
                arrays[role], state["features"][role][:n].cuda(), atol=0.001, rtol=1e-4
            )
            arrays[role] = state["features"][role][:n].cuda()
    arrays["audit"] = {
        "ids": selected,
        "quarantine": inactive,
        "train_slots": train.tolist(),
        "validation_slots": val.tolist(),
        "development_hashes_verified": sum(
            len(prior.development_ids(plan, labels, k)) for k in ids
        ),
        "stem_fit_max_class": 59,
        "pca_recomputed": True,
    }
    return arrays
