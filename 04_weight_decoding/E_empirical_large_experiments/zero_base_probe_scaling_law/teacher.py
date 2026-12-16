"""Train only the teacher on labelled examples and gate on independent queries."""

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import Tensor

from corpus import (
    OPTIONS,
    SCALES,
    STATE,
    TASKS,
    Batch,
    build,
    build_hashed_split_spec,
    require_claim,
    sha,
)
from network import Transformer


def write(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")


@torch.no_grad()
def predict(m: Transformer, x: Tensor) -> Tensor:
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return torch.cat([m(b.cuda())[:, -1].float().cpu() for b in x.split(256)])  # type: ignore[no-untyped-call]


def verify_valid_alphabet_competence(
    z: Tensor, b: Batch, train: Batch
) -> dict[str, Any]:
    metrics = {}
    for i, name in enumerate(TASKS):
        mask = b.kind == i
        y = b.y[mask]
        ids = torch.arange(256) if i == 4 else torch.tensor(list(OPTIONS[i]))
        freq = torch.bincount(train.y[train.kind == i], minlength=512)[ids] + 1.0
        scores = z[mask][:, ids]
        top = ids[scores.argmax(1)]
        acc = float((top == y).float().mean())
        uniform = 1 / len(ids)
        base = float((ids[freq.argmax()] == y).float().mean())
        nll = float(F.cross_entropy(scores, (ids[None] == y[:, None]).long().argmax(1)))
        marginal = float(
            -((ids[None] == y[:, None]) * (freq / freq.sum()).log()).sum(1).mean()
        )
        metrics[name] = {
            "accuracy": acc,
            "uniform": uniform,
            "unigram": base,
            "nll": nll,
            "unigram_nll": marginal,
            "passed": acc > max(uniform, base) + (0.2 if i < 4 else 0.04)
            and nll < marginal - 0.1,
        }
    return metrics


def teacher(
    scale: int, shape: tuple[int, int], train: Batch, gate: Batch, folder: Path
) -> Transformer:
    if SCALES.get(scale) != shape:
        require_claim()
    torch.manual_seed(8800 + scale)
    path = folder / f"teacher_{scale}.safetensors"
    receipt = path.with_suffix(".json")
    model = Transformer(*shape).cuda()
    count = sum(p.numel() for p in model.parameters())
    info: dict[str, Any] = {
        "scale": scale,
        "shape": shape,
        "total": count,
        "circuit": count
        - model.embed.weight.numel()
        - model.pos.numel()
        - model.head.weight.numel(),
        "history": [],
    }
    if receipt.exists():
        info = json.loads(receipt.read_text())
        if sha(path.read_bytes()) != info["sha256"]:
            raise ValueError("teacher digest")
        model.load_state_dict(load_file(path))
        if not all(
            m["passed"]
            for m in verify_valid_alphabet_competence(
                predict(model, gate.x), gate, train
            ).values()
        ):
            raise ValueError("competence")
        return model.eval()
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.001 * (160 / shape[0]) ** 0.5, fused=True
    )
    data = Batch(*(t.cuda() for t in train))
    for step in range(1, 3001):
        idx = torch.randint(len(data.x), (256,), device="cuda")
        x = data.x[idx]
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = F.cross_entropy(logits[:, -1], data.y[idx]) + 0.6 * F.cross_entropy(
                logits[:, :-1].flatten(0, 1), x[:, 1:].flatten()
            )
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 250 == 0:
            comp = verify_valid_alphabet_competence(predict(model, gate.x), gate, train)
            info["history"].append({"step": step, "metrics": comp})
            print(
                scale,
                step,
                round(float(loss.detach()), 3),
                [
                    (k, round(float(v["accuracy"]), 3), v["passed"])
                    for k, v in comp.items()
                ],
                flush=True,
            )
            if all(v["passed"] for v in comp.values()):
                save_file(model.state_dict(), path)
                info["sha256"] = sha(path.read_bytes())
                write(receipt, info)
                return model.eval()
    write(folder / f"failed_{scale}.json", info)
    raise RuntimeError("teacher below competence gate")


def inputs() -> tuple[Batch, Batch, Batch, Batch]:
    seen: set[bytes] = set()
    train = build(0, 65536, seen)
    gate = build(1, 4096, seen)
    probe = build(2, 65536, seen)
    val = build(3, 4096, seen)
    return train, gate, probe, val


if __name__ == "__main__":
    train, gate, probe, val = inputs()
    print(
        build_hashed_split_spec(
            {"train": train.x, "gate": gate.x, "probe": probe.x, "val": val.x}
        ),
        flush=True,
    )
    for n, shape in SCALES.items():
        teacher(n, shape, train, gate, STATE)
