"""Read only the development subset of the pinned teacher panel."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from weight_decoding.from_scratch_heads import student

from tooling.harness.local_study import digest, file_hash

HERE = Path(__file__).resolve().parent
BASE = HERE.with_name("from_scratch_bakeoff")
sys.path.insert(0, str(BASE))
from decoder_fit import batches, tensor_hash
from design import SEEN, TRAIN, partition, selected, tasks
from subjects import batch, names, read
from teachers import decode

TEACHERS = "0ca84f78faceaee49617f87c42098776bff2dde65b4bec573be5c7e37e796dbf"
SPLIT = "4354d923b565ec2e0d2009a3c1d90ffe1ea69b18ef0068b2e6deb6087335f525"
STATE = Path(".local_agent_state/preflagship")


def identities(state: Path) -> tuple[dict, dict]:
    complete = state / "teachers/complete.json"
    split = state / "split_manifest.json"
    if file_hash(complete) != TEACHERS or file_hash(split) != SPLIT:
        raise ValueError("Unexpected teacher or split manifest")
    receipts = read(complete)["receipts"]
    if len(receipts) != 440:
        raise ValueError("Incomplete teacher roster")
    return receipts, read(split)


def images(state: Path, split: dict, device: str):
    path = state / "train.parquet"
    if file_hash(path) != TRAIN:
        raise ValueError("Unexpected training file")
    data = pq.ParquetFile(path)
    labels = data.read(columns=["fine_label"])["fine_label"].to_numpy()
    rows = partition(labels)
    for key, size in (("probe", 256), ("val", 4000)):
        if len(rows[key]) != size or digest(rows[key]) != split["row_hashes"][key]:
            raise ValueError("Development rows changed")
    wanted = rows["probe"] + rows["val"]
    # Decode just the reserved rows. No teacher fitting images are features.
    raw = data.read(columns=["img"])["img"].take(wanted).to_pylist()
    x = torch.from_numpy(np.stack([decode(v["bytes"]) for v in raw]))
    y = labels[rows["val"]]
    slots = tasks()
    val = torch.stack(
        [x[256:][selected(y, list(range(4000)), slots[k])] for k in names("val")]
    )
    return x[:256].to(device).expand(8, -1, -1, -1, -1), val.to(device)


def checked_batch(folder, receipts, group, graph, device):
    if group not in ("train", "val") or graph not in SEEN:
        raise ValueError("Outside development roster")
    keys = names(group, 32 if group == "train" else 8)
    for key in keys:
        stem = f"{key}-{graph}-a"
        path = folder / (stem + ".json")
        if file_hash(path) != receipts[stem] or (
            file_hash(path.with_suffix(".safetensors"))
            != read(path)["checkpoint_sha256"]
        ):
            raise ValueError(f"Changed checkpoint: {stem}")
    return batch(folder, keys, graph, "a", device, responses_only=group == "train")


class Development:
    @torch.no_grad()
    def __init__(self, state=STATE, device="mps"):
        receipts, split = identities(state)
        self.probe, self.val_images = images(state, split, device)
        self.training, self.validation = {}, {}
        for graph in SEEN:
            train = checked_batch(state / "teachers", receipts, "train", graph, device)
            self.training[graph] = train["probe_logp"]
            val = checked_batch(state / "teachers", receipts, "val", graph, device)
            self.validation[graph] = (
                val.pop("probe_logp"),
                student(self.val_images, graph, val).log_softmax(-1),
            )
        self.mean = (
            torch.cat(list(self.training.values())).mean(0, True).expand(8, -1, -1)
        )


__all__ = ["Development", "batches", "tensor_hash"]
