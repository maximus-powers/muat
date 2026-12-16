"""Fit one independent classifier at a time using only CIFAR-100 training rows."""

from __future__ import annotations

import io
import json
import math
import os
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
import torch
from design import (
    SEED,
    SEEN,
    UNSEEN,
    manifest,
    partition,
    selected,
    tasks,
    training_file,
)
from PIL import Image
from safetensors.torch import save_file
from torch import Tensor
from torch.nn import functional as F
from weight_decoding.from_scratch_heads import GRAPHS, SKIP, student

from tooling.harness.local_study import (
    MIB,
    PROTOCOL,
    admit,
    atomic_json,
    digest,
    file_hash,
    state_dir,
)

BATCH = 128
EPOCHS = 15
LR = 0.002


def conditions():
    """Replicate the diagnostic training subjects and all held-out subjects."""
    result = []
    for key in tasks():
        graphs = SEEN
        if key.startswith("seen"):
            graphs = (UNSEEN,)
        elif key.startswith("unseen"):
            graphs = (*SEEN, UNSEEN)
        paired = not key.startswith("val") and (
            not key.startswith("train") or int(key[-2:]) < 32
        )
        for graph in graphs:
            for replicate in ("a", "b") if paired else ("a",):
                result.append(
                    {
                        "task": key,
                        "graph": graph,
                        "replicate": replicate,
                        "seed": SEED + len(result),
                    }
                )
    return result


def stem(spec: dict) -> str:
    return f"{spec['task']}-{spec['graph']}-{spec['replicate']}"


def decode(raw: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(raw)) as image:
        if image.size != (32, 32) or image.mode != "RGB":
            raise ValueError("Expected a 32 by 32 RGB image")
        pixels = np.asarray(image, dtype=np.float32)
    return (pixels.reshape(16, 2, 16, 2, 3).mean((1, 3)) / 255).transpose(2, 0, 1)


def load_rows(path: Path, count: int) -> tuple[Tensor, np.ndarray]:
    data = pq.ParquetFile(path)
    if data.metadata.num_rows != count:
        raise ValueError("Unexpected row count")
    pixels = np.empty((count, 3, 16, 16), dtype=np.float32)
    labels = np.empty(count, dtype=np.int64)
    index = 0
    for batch in data.iter_batches(columns=["img", "fine_label"], batch_size=512):
        for row in batch.to_pylist():
            labels[index] = row["fine_label"]
            pixels[index] = decode(row["img"]["bytes"])
            index += 1
    return torch.from_numpy(pixels), labels


def initialized(graph: str, rng: torch.Generator) -> dict[str, Tensor]:
    params = {}
    for i, layer in enumerate(GRAPHS[graph]):
        n = layer.source * layer.kernel**2
        kernel = torch.randn(1, n * layer.target, generator=rng) * math.sqrt(2 / n)
        params[str(i)] = torch.cat(
            [kernel, torch.ones(1, layer.target), torch.zeros(1, layer.target)], 1
        )
    if graph == UNSEEN:
        params["skip"] = torch.randn(1, SKIP.size, generator=rng) / math.sqrt(
            SKIP.source
        )
    params["head"] = torch.randn(1, 10, 65, generator=rng) / 8
    params["head"][:, :, -1] = 0
    return params


def fit(
    graph: str, seed: int, x: Tensor, y: Tensor, probe: Tensor, *, epochs: int = EPOCHS
) -> dict[str, Tensor]:
    rng = torch.Generator().manual_seed(seed)
    params = {
        k: torch.nn.Parameter(w.to(x.device))
        for k, w in initialized(graph, rng).items()
    }
    optimizer = torch.optim.AdamW(params.values(), lr=LR, foreach=False)
    start = monotonic()
    for epoch in range(epochs):
        order = torch.randperm(len(y), generator=rng).to(x.device)
        losses = []
        for ids in order.split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            logits = student(x[ids].unsqueeze(0), graph, params)[0]
            loss = F.cross_entropy(logits, y[ids])
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        if not torch.stack(losses).isfinite().all():
            raise ArithmeticError("Nonfinite teacher loss")
        if epoch == 0 or (epoch + 1) % 5 == 0:
            print(
                "epoch",
                epoch + 1,
                "of",
                epochs,
                "seconds",
                round(monotonic() - start, 2),
            )
    with torch.no_grad():
        out = {k: w.detach().cpu().contiguous() for k, w in params.items()}
        out["probe_logp"] = (
            (student(probe.unsqueeze(0), graph, params) / 2)
            .log_softmax(-1)
            .cpu()
            .contiguous()
        )
        if not all(w.isfinite().all() for w in out.values()):
            raise ArithmeticError("Nonfinite teacher state")
        return out


def persist(path: Path, tensors: dict[str, Tensor], limit: int):
    if sum(t.numel() * t.element_size() for t in tensors.values()) + 65536 > limit:
        raise ValueError("Checkpoint exceeds reservation")
    tmp = path.with_suffix(".partial")
    save_file(tensors, tmp)
    with tmp.open("rb") as handle:
        os.fsync(handle.fileno())
    tmp.replace(path)
    return file_hash(path)


def committed(path: Path, binding: dict) -> bool:
    receipt = path.with_suffix(".json")
    if not receipt.exists():
        return False
    record = json.loads(receipt.read_text())
    if record != {**binding, "checkpoint_sha256": file_hash(path)}:
        raise ValueError(f"Receipt mismatch for {path.name}")
    return True


def main():
    state = state_dir()
    gate_path = state / "release.json"
    gate = json.loads(gate_path.read_text())
    if (
        gate["protocol_v2_sha256"] != PROTOCOL
        or not gate["passed"]
        or gate["teacher_plan_sha256"] != digest(conditions())
        or any(file_hash(Path(p)) != h for p, h in gate["inputs"].items())
        or (state / "test.parquet").exists()
    ):
        raise RuntimeError("Gate invalid or inputs changed")
    plan = conditions()
    folder = state / "teachers"
    folder.mkdir(exist_ok=True)
    if (folder / "complete.json").exists():
        raise FileExistsError("Teacher training is already complete")
    admit(512 * MIB)
    images, labels = load_rows(training_file(state), 50000)
    split = manifest(labels)
    if split != json.loads((state / "split_manifest.json").read_text()):
        raise ValueError("Split changed")
    rows = partition(labels)
    probe = images[rows["probe"]].to("mps")
    release = file_hash(gate_path)
    receipts = {}
    for index, spec in enumerate(plan):
        key = spec["task"]
        entry = split["tasks"][key]
        name = stem(spec)
        path = folder / (name + ".safetensors")
        binding = {
            **spec,
            "protocol_v2_sha256": PROTOCOL,
            "release_sha256": release,
            "fit_indices_sha256": entry["fit_indices_sha256"],
            "epochs": EPOCHS,
            "lr": LR,
            "batch_size": BATCH,
        }
        if not committed(path, binding):
            admit(4 * MIB)
            pool = rows["fit" if max(entry["slots"]) < 80 else "heldout_fit"]
            indices = selected(labels, pool, entry["slots"])
            if digest(indices) != binding["fit_indices_sha256"]:
                raise ValueError("Training indices changed")
            lookup = np.full(100, -1, dtype=np.int64)
            lookup[entry["slots"]] = np.arange(10)
            y = torch.from_numpy(lookup[labels[indices]])
            print("teacher", index + 1, "of", len(plan), name, "rows", len(y))
            tensors = fit(
                spec["graph"],
                spec["seed"],
                images[indices].to("mps"),
                y.to("mps"),
                probe,
            )
            admit(2 * MIB)
            checksum = persist(path, tensors, MIB)
            atomic_json(
                path.with_suffix(".json"), {**binding, "checkpoint_sha256": checksum}
            )
            print("committed", name, checksum)
            del tensors
        receipts[name] = file_hash(path.with_suffix(".json"))
    print(
        "complete",
        atomic_json(
            folder / "complete.json",
            {
                "protocol_v2_sha256": PROTOCOL,
                "release_sha256": release,
                "receipts": receipts,
            },
        ),
    )


if __name__ == "__main__":
    main()
