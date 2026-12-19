"""Read completed training subjects and construct the sealed development panel."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from design import SEEN, UNSEEN, manifest, partition, selected, tasks, training_file
from safetensors import safe_open
from teachers import conditions, load_rows, stem
from weight_decoding.from_scratch_heads import student

from tooling.harness.local_study import PROTOCOL, digest, file_hash


def read(path: Path):
    return json.loads(path.read_text())


def verify_teachers(state: Path):
    folder = state / "teachers"
    index = read(folder / "complete.json")
    release = file_hash(state / "release.json")
    gate = read(state / "release.json")
    plan = conditions()
    if (
        not gate["passed"]
        or gate["protocol_v2_sha256"] != PROTOCOL
        or gate["teacher_plan_sha256"] != digest(plan)
        or index["protocol_v2_sha256"] != PROTOCOL
        or index["release_sha256"] != release
        or set(index["receipts"]) != {stem(spec) for spec in plan}
    ):
        raise RuntimeError("Teacher plan or release changed")
    for spec in plan:
        name = stem(spec)
        path = folder / (name + ".json")
        item = read(path)
        if (
            file_hash(path) != index["receipts"][name]
            or item["release_sha256"] != release
            or any(item[k] != v for k, v in spec.items())
            or file_hash(path.with_suffix(".safetensors")) != item["checkpoint_sha256"]
        ):
            raise RuntimeError(f"Teacher failed validation: {name}")
    return file_hash(folder / "complete.json")


def batch(folder, keys, graph, replicate, device, *, responses_only=False):
    columns = {}
    for key in keys:
        path = folder / f"{key}-{graph}-{replicate}.safetensors"
        with safe_open(path, framework="pt", device="cpu") as source:
            names = ["probe_logp"] if responses_only else source.keys()
            for name in names:
                columns.setdefault(name, []).append(source.get_tensor(name))
    return {k: torch.cat(v, 0).to(device) for k, v in columns.items()}


def names(split, n=8):
    return [f"{split}{i:02d}" for i in range(n)]


def panels(scaling: bool):
    if scaling:
        return [(split, g) for split in ("unseen", "fresh") for g in SEEN]
    return [("unseen", g) for g in SEEN] + [("seen", UNSEEN), ("unseen", UNSEEN)]


class Subjects:
    def __init__(self, state: Path, device: str):
        self.device = device
        self.folder = state / "teachers"
        images, labels = load_rows(training_file(state), 50000)
        if manifest(labels) != read(state / "split_manifest.json"):
            raise ValueError("Unrecognized study split")
        rows = partition(labels)
        self.probe = (
            images[rows["probe"]].to(device).unsqueeze(0).expand(8, -1, -1, -1, -1)
        )
        slots = tasks()
        self.val_images = torch.stack(
            [images[selected(labels, rows["val"], slots[key])] for key in names("val")]
        ).to(device)
        self.validation = {}
        self.training = {}
        self.responses = {}
        for graph in SEEN:
            for replicate, n in [("a", 64), ("b", 32)]:
                self.training[graph, replicate] = batch(
                    self.folder, names("train", n), graph, replicate, device
                )
            weights = batch(self.folder, names("val"), graph, "a", device)
            prob = weights.pop("probe_logp")
            with torch.no_grad():
                target = student(self.val_images, graph, weights).log_softmax(-1)
            self.validation[graph] = (prob, target)
        for split, graph in sorted(set(panels(True) + panels(False))):
            self.responses[split, graph] = batch(
                self.folder, names(split), graph, "a", device, responses_only=True
            )["probe_logp"]
        self.mean = (
            torch.cat([self.training[g, "a"]["probe_logp"][:32] for g in SEEN])
            .mean(0, keepdim=True)
            .expand(8, -1, -1)
        )
