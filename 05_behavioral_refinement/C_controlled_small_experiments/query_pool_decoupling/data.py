"""Reserve all image IDs and hash raw CHW bytes before training."""

import hashlib
import json
import pickle
import random
from pathlib import Path
from typing import Any

import torch
from behavioral_refinement import build_hashed_split_spec
from torch import Tensor

ROOT = Path(__file__).resolve().parent
RESERVATION = Path("/vol/refinement_state/query_pool_decoupling/partition.json")
STATE = RESERVATION.parent / "cross_covariance"
RESULTS = ROOT / "results"
CONFIG = ROOT / "configs/study_config.json"
CFG = json.loads(CONFIG.read_text())
SEED = CFG["seeds"]
Record = dict[str, Any]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, record: Record) -> None:
    path.write_text(
        json.dumps(record, sort_keys=True, allow_nan=False, indent=2) + "\n"
    )


def tasks() -> dict[str, list[list[int]]]:
    rng = random.Random(SEED["tasks"])
    result: dict[str, list[list[int]]] = {}
    # Preserve the four original rounds for each split before extending train.
    for name, rounds in [
        ("train", 4),
        ("validation", 4),
        ("heldout", 4),
        ("train", 28),
    ]:
        start, end = CFG["classes_inclusive"][name]
        panels = result.setdefault(name, [])
        for _ in range(rounds):
            classes = list(range(start, end + 1))
            rng.shuffle(classes)
            panels.extend(classes[i : i + 10] for i in range(0, len(classes), 10))
    for name, panels in result.items():
        if (
            len({tuple(sorted(row)) for row in panels}) != len(panels)
            or len(panels) != CFG["tasks"][name]
        ):
            raise ValueError("Duplicate or missing task")
    return result


def read_pixels(name: str) -> tuple[Tensor, Record]:
    # Trusted local CIFAR archive. Only the scorer requests official targets.
    with (Path(CFG["dataset"]) / name).open("rb") as source:
        raw = pickle.load(source, encoding="latin1")
    return torch.from_numpy(raw.pop("data")).view(-1, 3, 32, 32), raw


def reserve() -> tuple[Record, Tensor, Tensor]:
    train, meta = read_pixels("train")
    labels = torch.tensor(meta["fine_labels"])
    official = read_pixels("test")[0]
    if (len(train), len(official)) != (50000, 10000):
        raise ValueError("Unexpected CIFAR archive")
    seen: set[bytes] = set()
    duplicates: list[int] = []
    quarantine: list[int] = []
    for rows, excluded in [(official, duplicates), (train, quarantine)]:
        for idx, image in enumerate(rows.numpy()):
            key = hashlib.sha256(image).digest()
            if key in seen:
                excluded.append(idx)
            seen.add(key)
    rng = random.Random(SEED["split"])
    fit_teacher: list[int] = []
    screen: list[int] = []
    remaining: list[int] = []
    for label in range(100):
        indices = [
            i
            for i in (labels == label).nonzero().flatten().tolist()
            if i not in quarantine
        ]
        rng.shuffle(indices)
        cutoff = len(indices) if label >= 80 else (200 if label >= 60 else 145)
        n = CFG["screen_per_class"]
        screen.extend(indices[:n])
        fit_teacher.extend(indices[n:cutoff])
        remaining.extend(indices[cutoff:])
    rng.shuffle(remaining)
    # Fill the final specialist quota from surplus development rows.
    fit_teacher.extend(remaining[27024:])
    groups = {
        "teacher_fit": fit_teacher,
        "screen": screen,
        "candidate": remaining[:1024],
        "fit": remaining[1024:25024],
        "validation": remaining[25024:27024],
    }
    counts = {
        "specialist": len(fit_teacher) + len(screen) + len(quarantine),
        **{k: len(groups[k]) for k in ("candidate", "fit", "validation")},
        "official": len(official),
    }
    if counts != CFG["allocation"] or (len(quarantine), len(duplicates)) != (24, 2):
        raise ValueError("Invalid allocation or changed duplicate structure")
    used = [i for group in groups.values() for i in group]
    if (
        sorted(used + quarantine) != list(range(50000))
        or int(labels[remaining[:27024]].max()) >= 80
    ):
        raise ValueError("Class or ID leakage")
    # Combine specialist roles in the first slot to check against all other roles.
    # Then bind the nested grid's largest disjoint supersets in canonical order.
    unique_test = [i for i in range(10000) if i not in duplicates]
    teacher = fit_teacher + screen
    queries = groups["fit"] + groups["validation"]
    spec = build_hashed_split_spec(
        teacher,
        groups["candidate"],
        queries,
        [50000 + i for i in unique_test],
        train[teacher],
        train[groups["candidate"]],
        train[queries],
        official[unique_test],
    )
    full = build_hashed_split_spec(
        groups["candidate"],
        groups["fit"],
        groups["validation"],
        [50000 + i for i in unique_test],
        train[groups["candidate"]],
        train[groups["fit"]],
        train[groups["validation"]],
        official[unique_test],
    )
    extra = build_hashed_split_spec(
        used,
        [],
        [],
        [50000 + i for i in duplicates],
        train[used],
        train[:0],
        train[:0],
        official[duplicates],
    )
    inactive = build_hashed_split_spec(
        quarantine, [], [], [], train[quarantine], train[:0], train[:0], train[:0]
    )
    hashes: dict[int, str] = {}
    for bound in [spec, full, extra, inactive]:
        assert bound.hashes is not None
        for ids, content in zip(
            (bound.probe_ids, bound.fit_ids, bound.val_ids, bound.test_ids),
            bound.hashes,
            strict=True,
        ):
            hashes.update(zip(map(int, ids), content, strict=True))  # type: ignore[arg-type]
    return (
        {
            "allocation": counts,
            "train_ids": groups,
            "inactive": quarantine,
            "official_offset": 50000,
            "official_repeat_ids": [50000 + i for i in duplicates],
            "sha256_by_global_id": [hashes[i] for i in range(60000)],
            "slot_to_class": tasks(),
        },
        train,
        labels,
    )


def development_ids(plan: Record, labels: Tensor, role: str) -> Tensor:
    ids = torch.tensor(plan["train_ids"][role])
    if role in ("teacher_fit", "screen"):
        ids = ids[labels[ids] < 80]
    if (labels[ids] >= 80).any():
        raise ValueError("Sealed classes in development")
    return ids


def development_reservation() -> tuple[Record, Tensor, Tensor]:
    """Reuse the audited split without reopening any official pixels."""
    if digest(RESERVATION) != CFG["reservation_sha256"]:
        raise ValueError("Changed reservation")
    plan: Record = json.loads(RESERVATION.read_text())
    expanded = tasks()
    for name, previous in plan["slot_to_class"].items():
        if previous != expanded[name][: len(previous)]:
            raise ValueError("Original task order changed")
    plan["slot_to_class"] = expanded
    raw, metadata = read_pixels("train")
    labels = torch.tensor(metadata["fine_labels"])
    roles = ("teacher_fit", "screen", "candidate", "fit", "validation")
    train, screen, probes, fit, val = [
        development_ids(plan, labels, role) for role in roles
    ]
    specialist = torch.cat((train, screen))
    spec = build_hashed_split_spec(
        specialist.tolist(),
        probes.tolist(),
        fit.tolist(),
        val.tolist(),
        raw[specialist],
        raw[probes],
        raw[fit],
        raw[val],
    )
    assert spec.hashes is not None
    for ids, hashes in zip((specialist, probes, fit, val), spec.hashes, strict=True):
        if tuple(plan["sha256_by_global_id"][i] for i in ids.tolist()) != hashes:
            raise ValueError("Changed development images")
    return plan, raw, labels
