"""Run the development grid and record full-distribution validation scores."""

import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from compiler import Statistics, accumulate, design, probe_only_functional_distillation
from corpus import (
    BUDGETS,
    MODES,
    SCALES,
    STATE,
    TASKS,
    Batch,
    V,
    build_hashed_split_spec,
)
from network import frame
from observations import branches, choices, observe, target
from teacher import inputs, predict, teacher, write

CLOSED = "closed_form_anchor_seeded_varpro_backfitting"
DIRECT = "probe_only_functional_distillation"


def score(ref: Tensor, z: Tensor, query: Batch) -> dict[str, float]:
    kl = F.kl_div(z.log_softmax(1), ref.softmax(1), reduction="none").sum(1)
    nll = F.cross_entropy(z, query.y, reduction="none")
    out = {"kl": kl.mean().item()}
    for i, name in enumerate(TASKS):
        mask = query.kind == i
        out[name + "_kl"] = kl[mask].mean().item()
        out[name + "_accuracy"] = (
            (z[mask].argmax(1) == query.y[mask]).float().mean().item()
        )
    out["byte_nll"] = nll[query.kind == 4].mean().item()
    out["byte_perplexity"] = nll[query.kind == 4].mean().exp().item()
    out["structured_kl"] = kl[query.kind != 4].mean().item()
    out["structured_accuracy"] = (
        (z[query.kind != 4].argmax(1) == query.y[query.kind != 4]).float().mean().item()
    )
    return out


def sweep(
    scale: int,
    shape: tuple[int, int],
    data: tuple[Batch, Batch, Batch, Batch],
    folder: Path,
    budgets: tuple[int, ...],
    extra: Tensor | None = None,
) -> dict[str, Any]:
    train, gate, probe, q = data
    m = teacher(scale, shape, train, gate, folder)
    ref = predict(m, q.x)
    receipt = json.loads((folder / f"teacher_{scale}.json").read_text())
    report: dict[str, Any] = {
        "teacher": receipt,
        "competence": score(ref, ref, q),
        "banks": {},
        "rows": [],
    }
    anchor = frame(shape).eval()
    raw = {"train": train.x, "gate": gate.x, "probe": probe.x, "evaluation": q.x}
    if extra is not None:
        raw["development"] = extra
    blocked = {bytes(r) for x in raw.values() for r in x.tolist()}
    active = branches(probe.x, probe.kind, anchor, blocked)
    report["split"] = build_hashed_split_spec({**raw, "active": active})
    with torch.no_grad():
        h = torch.cat(
            [
                design(anchor, q.x[i : i + 256].cuda(), 1)
                for i in range(0, len(q.x), 256)
            ]
        )
    for mode in MODES:
        started = time.monotonic()
        bank = observe(
            m,
            active if mode == MODES[2] else probe.x,
            choices(probe) if mode == MODES[0] else None,
        )
        report["banks"][mode] = {
            "digest": bank.digest(),
            "teacher_queries": len(bank.x),
            "dof": bank.ids.size(1) * (bank.ids.size(2) - 1),
        }
        stats = Statistics(h.size(1))
        shuffled = Statistics(h.size(1))
        start = 0
        marginal = torch.zeros(V, device="cuda")
        for n in budgets:
            torch.cuda.reset_peak_memory_stats()
            begin = time.monotonic()
            accumulate(stats, shuffled, anchor, bank, start, n)
            for j in range(start, n, 256):
                s = slice(j, min(n, j + 256))
                marginal += (
                    target(bank.ids[s].cuda(), bank.values[s].cuda())
                    .softmax(-1)
                    .sum((0, 1))
                )
            start = n

            def record(
                method: str, rank: int, logits: Tensor, mode: str = mode, n: int = n
            ) -> float:
                metrics = score(ref, logits.cpu(), q)
                report["rows"].append(
                    {
                        "scale": scale,
                        "mode": mode,
                        "probes": n,
                        "method": method,
                        "rank": rank,
                        **metrics,
                    }
                )
                return metrics["kl"]

            for rank, w in stats.solve():
                kl = record(CLOSED, rank, h @ w)
            record("shuffled_probe_responses", V, h @ list(shuffled.solve())[-1][1])
            record("zero_output_uniform", 0, torch.zeros_like(ref))
            record("unigram_marginal_head", 1, marginal.log().expand_as(ref))
            elapsed = time.monotonic() - begin
            student = probe_only_functional_distillation(frame(shape), bank, n)
            direct = record(DIRECT, V, predict(student, q.x))
            del student
            gram = stats.xx[:-1, :-1]
            effective = float(gram.trace().square() / gram.square().sum())
            report["banks"][mode][str(n)] = {
                "peak_allocated": torch.cuda.max_memory_allocated(),
                "effective_feature_rank": effective,
                "closed_and_controls_seconds": elapsed,
            }
            print(
                scale,
                mode,
                n,
                "KL",
                round(kl, 4),
                round(direct, 4),
                "seconds",
                round(time.monotonic() - started, 1),
                flush=True,
            )
            write(folder / f"progress_{scale}.json", report)
    return report


if __name__ == "__main__":
    data = inputs()
    for n, shape in SCALES.items():
        write(Path(f"results/val_{n}.json"), sweep(n, shape, data, STATE, BUDGETS))
