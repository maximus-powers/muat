"""Matched pair training and a development-only grader."""

import json
import time
from typing import Any

import torch
from torch import Tensor

from common import RESULTS, STATE, assignment, kl, save, sha, shuffle
from corpus import batch
from generators import ARMS, PerceiverChunkedHypernet, polish
from teachers import load
from trunk import Weights, hidden, predict

STEPS = 512
HYBRID = "HybridTrunk-AnalyticReadout"
LEX = "PerceiverLexical"
ORDER = [*ARMS, LEX]


def panels() -> tuple[Tensor, Tensor]:
    return batch(20, 0, 6)[:, :-1], batch(21, 0, 6)[:, :-1]


def construct(name: str) -> PerceiverChunkedHypernet:
    torch.manual_seed(53)
    cls = ARMS.get(name, PerceiverChunkedHypernet)
    if name not in ORDER:
        raise ValueError("Unknown arm")
    return cls(lexical=name == LEX).cuda()


def plan() -> list[list[int]]:
    g = torch.Generator().manual_seed(993)
    return (
        torch.cat([torch.randperm(64, generator=g) for _ in range(STEPS // 32)])
        .view(-1, 2)
        .tolist()
    )


def queries(step: int, pair: list[Weights]) -> tuple[Tensor, Tensor, Tensor]:
    general = batch(22, step * 16, 16)[:, :-1]
    pool = batch(23, step * 36, 36)[:, :-1]
    all_x = torch.cat([general, pool])
    y = torch.stack([predict(all_x, w) for w in pair])
    score = (kl(y[0, 16:], y[1, 16:]) + kl(y[1, 16:], y[0, 16:])).mean(-1)
    keep = score.topk(16).indices
    x = torch.cat([general, pool[keep]])
    targets = torch.cat([y[:, :16], y[:, 16:][:, keep]], 1)
    return x, targets, torch.stack([score.mean(), score[keep].mean()])


def objective(t: Tensor, out: Tensor) -> Tensor:
    base = kl(t, out)
    wrong = kl(t[:, 16:], out.flip(0)[:, 16:])
    margin = (0.02 + base[:, 16:].mean((1, 2)) - wrong.mean((1, 2))).relu()
    return base.mean() + 0.25 * margin.mean()


def train(
    name: str, models: list[Weights], y: Tensor, steps: int = STEPS
) -> tuple[PerceiverChunkedHypernet, dict[str, Any]]:
    net = construct(name)
    opt = torch.optim.AdamW(net.parameters(), lr=0.00065, fused=True)
    p, _ = panels()
    trace = []
    start = time.monotonic()
    scores = []
    for step, ids in enumerate(plan()[:steps]):
        x, t, score = queries(step, [models[j] for j in ids])
        scores.append(score)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            out = torch.stack([predict(x, net(p, y[j]), replay=True) for j in ids])
            loss = objective(t, out)
        torch.autograd.backward(loss)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step in (0, 7, 31, 127, 255, 511):
            trace.append([step + 1, float(loss.detach()), time.monotonic() - start])
            print(name, trace[-1], flush=True)
    return net.eval(), {
        "trace": trace,
        "steps": steps,
        "parameters": sum(w.numel() for w in net.parameters()),
        "disagreement": torch.stack(scores).mean(0).tolist(),
        "peak_bytes": torch.cuda.max_memory_allocated(),
    }


@torch.no_grad()
def evaluate(
    net: PerceiverChunkedHypernet,
    models: list[Weights],
    mean: Tensor,
    rows: Tensor,
    hybrid: bool = False,
) -> dict[str, Any]:
    p, q = panels()
    x = rows[:, :-1]
    t = torch.stack([predict(x, w) for w in models])
    panel = torch.cat([p, q])
    y = torch.stack([predict(panel, w) for w in models])

    def decode(read: Tensor) -> Tensor:
        w: Weights = net(p, read[: len(p)])
        e = polish(hidden(q, w), read[len(p) :], w.embedding) if hybrid else w.embedding
        return hidden(x, w) @ e.T

    out = torch.stack([decode(read) for read in y])
    prior = decode(mean)
    cost = torch.stack([kl(target, out).mean((1, 2)) for target in t])
    idx = shuffle(len(models))

    def ce(logits: Tensor) -> Tensor:
        return (
            -logits.log_softmax(-1)
            .gather(-1, rows[:, 1:][None, :, :, None].expand(len(models), -1, -1, -1))
            .mean((1, 2, 3))
        )

    return {
        "kl": cost.diag().tolist(),
        "mean": kl(t, prior).mean((1, 2)).tolist(),
        "shuffled": cost[range(len(idx)), idx].tolist(),
        "permutation": idx,
        "assignment": assignment(cost),
        "agreement": (out.argmax(-1) == t.argmax(-1)).float().mean((1, 2)).tolist(),
        "teacher_ce": ce(t).tolist(),
        "student_ce": ce(out).tolist(),
    }


def average(row: dict[str, Any]) -> float:
    return sum(row["kl"]) / len(row["kl"])


def main(pilot: bool) -> None:
    manifest = json.loads((RESULTS / "teachers.json").read_text())
    models = []
    for j in range(64 if pilot else 80):
        path = STATE / f"teacher{j}.pt"
        if sha(path) != manifest[path.name]["digest"]:
            raise ValueError("Teacher drift")
        models.append(load(path))
    p, q = panels()
    panel = torch.cat([p, q])
    y = torch.stack([predict(panel, w) for w in models[:64]])
    if pilot:
        report = {}
        for name in ORDER:
            _, report[name] = train(name, models[:64], y[:, : len(p)], 8)
        save(RESULTS / "generator_pilot.json", report)
        return
    mean = y.mean(0)
    torch.save(mean, STATE / "mean.pt")
    rows = batch(24, 0, 96)
    results: dict[str, Any] = {}
    for name in ORDER:
        net, stats = train(name, models[:64], y[:, : len(p)])
        torch.save(net.state_dict(), STATE / f"{name}.pt")
        results[name] = dict(training=stats, **evaluate(net, models[64:], mean, rows))
        print(name, average(results[name]), flush=True)
        save(RESULTS / "validation.json", results)
    best = min(ARMS, key=lambda key: average(results[key]))
    net = construct(best)
    net.load_state_dict(torch.load(STATE / f"{best}.pt", weights_only=True))
    results[HYBRID] = dict(
        trunk=best, **evaluate(net.eval(), models[64:], mean, rows, True)
    )
    save(RESULTS / "validation.json", results)
    print(HYBRID, average(results[HYBRID]), flush=True)


if __name__ == "__main__":
    import sys

    main("--pilot" in sys.argv)
