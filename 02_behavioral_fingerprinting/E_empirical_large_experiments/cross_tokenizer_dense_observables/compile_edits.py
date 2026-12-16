"""Fit rank-eight native output edits from unlabeled paired trees."""

from __future__ import annotations

import json
import time
from typing import Any

import torch
from behavioral_fingerprinting import (
    ProbePyramidSpec,
    StreamingProbeAccumulator,
    TreeScores,
)
from safetensors.torch import save_file
from torch import Tensor

from bank import Item, render, split_ids
from runtime import (
    CHOICE,
    COMBO,
    DEVICE,
    LEX,
    RECEIVER,
    ROOT,
    SHUFFLE,
    SMALL,
    SPAN,
    STATE,
    TEACHER,
    TREE,
    Batch,
    center,
    encode,
    forward,
    model,
    observe,
    panel,
    tokenizer,
)

WIDTH = 128
RANK = 8
MICRO = 8
ROTATED = "rotated_tree"


def branch_contrasts(residual: Tensor, fanout: int) -> Tensor:
    """Remove the offset on observed choices before padding unmeasured leaves."""
    return torch.nn.functional.pad(center(residual), (0, fanout - residual.shape[1]))


def sparse_rows(
    batch: Batch,
    s: TreeScores,
    projection: Tensor,
    lookup: Tensor,
    width: int,
    residual: Tensor,
    arm: str,
) -> tuple[Tensor, Tensor]:
    """Allocate byte score discrepancies across native tokens of each span."""
    r, b, t = batch.ids.shape
    idx = torch.arange(t, device=DEVICE)
    valid = idx < batch.size[:, None]
    if arm == SPAN:
        first = idx < batch.cuts[:, None]
        sizes = torch.stack((batch.cuts, batch.size - batch.cuts), 1)
        steps = residual.reshape(-1, 2) * batch.widths / sizes
        values = torch.where(first, steps[:, 0, None], steps[:, 1, None])
    else:
        if arm == CHOICE:
            valid = valid & ((torch.arange(r * b, device=DEVICE) % b < 4)[:, None])

        values = (
            branch_contrasts(residual, b).flatten() * batch.widths.sum(1) / batch.size
        )[:, None].expand(-1, t)
    target = values.new_zeros((int(valid.sum()), width))
    target.scatter_(
        1, lookup[batch.ids.view(-1, t)[valid]][:, None], values[valid][:, None]
    )
    return s.inputs[valid].float() @ projection, target


def normalized(a: StreamingProbeAccumulator) -> Tensor:
    m = a.ridge(a.count * 0.01).T.float()
    unit: Tensor = m / m.norm().clamp_min(1e-12)
    return unit


def save_edit(
    name: str,
    moments: dict[str, StreamingProbeAccumulator],
    lex: Tensor,
    alphabet: Tensor,
    proj: Tensor,
    vocab: int,
) -> None:
    merged = proj.new_zeros((vocab, WIDTH))
    keys = {SMALL: (LEX, TREE), COMBO: (LEX, TREE), SHUFFLE: (SHUFFLE, ROTATED)}.get(
        name, (name,)
    )
    for key in keys:
        ids = lex if key in (LEX, SHUFFLE) else alphabet
        merged[ids] += normalized(moments[key])
    _, v = torch.linalg.eigh(merged.T @ merged)
    basis = v[:, -RANK:]
    left = merged @ basis
    # Unit Frobenius direction, with scale selected on the probe panel.
    left = left / left.norm()
    save_file(
        {"left": left.contiguous(), "right": (basis.T @ proj.T).contiguous()},
        str(STATE / f"{name}.safetensors"),
    )


@torch.inference_mode()
def main() -> None:
    if (ROOT / "dev_freeze_manifest.json").exists():
        raise FileExistsError("Development is frozen")
    torch.manual_seed(71)
    spec = ProbePyramidSpec()
    roots = split_ids()["fit"]

    def batch_items(j: int) -> list[Item]:
        return [render(i) for i in roots[j : j + MICRO]]

    td, ts = tokenizer(TEACHER), tokenizer(RECEIVER)
    teacher, student = model(TEACHER), model(RECEIVER).float()
    dl, sl = panel(TEACHER), panel(RECEIVER)
    vocab, d = student.get_output_embeddings().weight.shape
    proj = torch.linalg.qr(torch.randn(d, WIDTH, device=DEVICE)).Q
    seen: set[int] = set()
    for j in range(0, len(roots), MICRO):
        seen.update(encode(ts, batch_items(j), 32).ids.flatten().tolist())
    alphabet = torch.tensor(sorted(seen), device=DEVICE)
    lookup = torch.full((vocab,), -1, device=DEVICE)
    lookup[alphabet] = torch.arange(len(alphabet), device=DEVICE)
    moments = {
        k: StreamingProbeAccumulator(
            WIDTH,
            4096 if k in (LEX, SHUFFLE) else len(alphabet),
            sketch=16,
            device=DEVICE,
        )
        for k in (CHOICE, LEX, TREE, SPAN, SHUFFLE, ROTATED)
    }
    receipts: dict[str, Any] = {}

    def step(j: int, collect: bool) -> None:
        items = batch_items(j)
        donor = encode(td, items, 32)
        batch = encode(ts, items, 32)
        a = observe(donor, dl, forward(teacher, donor))
        s = forward(student, batch)
        b = observe(batch, sl, s)
        if not collect:
            return
        for arm, acc in moments.items():
            key = LEX if arm == SHUFFLE else TREE if arm == ROTATED else arm
            target = a[key]
            if arm in (SHUFFLE, ROTATED):
                target = target.roll(len(target) // 2, 0)
            diff = target - b[key]
            if key == LEX:
                acc.update(s.endpoints.float() @ proj, diff)
            else:
                acc.update(
                    *sparse_rows(batch, s, proj, lookup, len(alphabet), diff, key)
                )

    step(0, False)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for j in range(0, len(roots), MICRO):
        step(j, True)
        n = (j + MICRO) * 32
        if n in spec.budgets:
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            receipts[str(n)] = {
                "seconds": elapsed,
                "branches_per_second": n / elapsed,
                "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                "rows": moments[LEX].count,
            }
            print(receipts[str(n)], flush=True)
            if n == 4096:
                before = time.perf_counter()
                save_edit(SMALL, moments, sl, alphabet, proj, vocab)
                torch.cuda.synchronize()
                start += time.perf_counter() - before
                torch.cuda.reset_peak_memory_stats()
    for name in (LEX, TREE, SPAN, CHOICE, COMBO, SHUFFLE):
        save_edit(name, moments, sl, alphabet, proj, vocab)
    receipts["singular_values"] = moments[LEX].spectrum(8)[0].tolist()
    (ROOT / "stream.json").write_text(
        json.dumps(receipts, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
