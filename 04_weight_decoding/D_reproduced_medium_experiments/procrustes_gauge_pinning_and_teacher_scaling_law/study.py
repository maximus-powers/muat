"""Learn only on the nested open ladder. Evaluate independently through queries."""

import hashlib
import time
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from compiler import emit, graph, learn, polish
from corpus import LADDER, ROOT, bank, panel, training
from gauge_pinning import pin
from network import forward
from probes import Oracle, design, panels, tokens
from teachers import greedy, nll

BASE = Path(ROOT)
MODES = ("A", "B", "Unpinned")


def load_open(first: int, last: int) -> Tensor:
    if not 0 <= first < last <= 544:
        raise ValueError("outside development")
    return torch.stack(
        [
            torch.load(
                BASE / "teachers" / f"{i:03}.pt", map_location="cpu", weights_only=True
            )
            for i in range(first, last)
        ]
    )


def fit() -> None:
    started = time.monotonic()
    dest = BASE / "graphs"
    dest.mkdir(exist_ok=True)
    cpu = load_open(0, 512)
    probes = panels("cpu")[0]
    target = torch.empty_like(cpu)
    ref = cpu[0].double()
    from concurrent.futures import ThreadPoolExecutor

    torch.set_num_threads(1)

    def align(i: int) -> None:
        target[i] = pin(cpu[i].double(), ref, probes)

    with ThreadPoolExecutor(max_workers=5) as pool:
        for i, _ in enumerate(pool.map(align, range(len(cpu)))):
            if i % 64 == 0:
                print("aligned", i, round(time.monotonic() - started), flush=True)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    raw = cpu.cuda()
    aligned = target.cuda()
    y = torch.cat(
        [
            tokens(Oracle(chunk)(probes.cuda().expand(len(chunk), -1, -1)))
            for chunk in raw.chunk(32)
        ]
    )
    q, _, english = training("cuda")
    q, english = q[:, :, :96], english[:, :96]
    for size in LADDER:
        for mode in MODES:
            net = learn(mode, raw[:size], aligned[:size], y[:size], q, english)
            if not all(torch.isfinite(t).all() for t in net.parameters()):
                raise ValueError("nonfinite graph")
            with (dest / f"{mode}_{size}.pt").open("xb") as file:
                torch.save(net.cpu().state_dict(), file)
            print("trained", mode, size, round(time.monotonic() - started), flush=True)


def checkpoint_hashes() -> dict[str, str]:
    paths = [f"teachers/{i:03}.pt" for i in range(544)] + [
        f"graphs/{m}_{n}.pt" for m in MODES for n in LADDER
    ]
    from concurrent.futures import ThreadPoolExecutor

    def measure(name: str) -> tuple[str, str]:
        return name, hashlib.sha256((BASE / name).read_bytes()).hexdigest()

    with ThreadPoolExecutor(max_workers=8) as pool:
        return dict(pool.map(measure, paths))


def decode(
    oracle: Oracle, count: int, canon: Tensor, selected: str | None
) -> dict[str, Tensor]:
    encoder, repair, veto = [x.expand(count, -1, -1) for x in panels("cuda")]
    y = tokens(oracle(encoder))
    repair_values, veto_values = oracle(repair), oracle(veto)

    def refine(w: Tensor) -> Tensor:
        return polish(w, repair, repair_values, veto, veto_values)

    outputs = {"Prior": refine(canon.expand(count, -1, -1, -1))}
    for n in LADDER:
        for mode in MODES:
            net = graph()
            net.load_state_dict(
                torch.load(
                    BASE / "graphs" / f"{mode}_{n}.pt",
                    map_location="cuda",
                    weights_only=True,
                )
            )
            net.requires_grad_(False)
            trunk = emit(net, y, canon if mode == "A" else None)
            outputs[f"{mode}_{n}"] = refine(trunk)
            if mode in ("A", "B") and selected in (None, mode):
                outputs[f"Shuffle{mode}_{n}"] = refine(trunk.roll(1, 0))
    return outputs


def rollouts(w: Tensor, group: int) -> dict[str, Any]:
    p, answers = panel(group, "cuda")
    i = torch.arange(len(w), device="cuda")[:, None] % 8 * 16 + torch.arange(
        16, device="cuda"
    )
    text = bank(group, 32, 96, "cuda").expand(len(w), -1, -1)
    prompts = torch.cat(
        [p[i], torch.nn.functional.pad(text[:, :8, :16], (0, 16), value=32)], dim=1
    )
    lengths = (prompts != 32).mul(torch.arange(1, 33, device="cuda")).amax(-1)
    lengths[:, 16:] = 16
    out = greedy(w, prompts, lengths)
    solve = ((out[:, :16, :6] == answers[i]) | (answers[i] == 32)).all(-1).sum(1)
    rows = out.tolist()
    repeat = []
    collapse = []
    for row in rows:
        unique = [len(set(zip(r, r[1:], r[2:], r[3:], strict=False))) for r in row]
        repeat.append(sum(61 - u for u in unique))
        collapse.append(
            sum(
                u <= 15 or any(len(set(r[j : j + 10])) == 1 for j in range(55))
                for u, r in zip(unique, row, strict=True)
            )
        )
    return {
        "solve": solve.tolist(),
        "repeat": repeat,
        "collapse": collapse,
        "nll": nll(w, text).mean((1, 2)).tolist(),
        "examples": [[bytes(r[0]).hex(), bytes(r[16]).hex()] for r in rows],
    }


def evaluate(w: Tensor, group: int, selected: str | None) -> dict[str, Any]:
    torch.set_float32_matmul_precision("highest")
    canon = load_open(0, 1).cuda()
    predictions = decode(Oracle(w), len(w), canon, selected)
    queries = design(group, "cuda").expand(len(w), -1, -1)

    def response(m: Tensor) -> Tensor:
        return torch.cat(
            [
                forward(batch, queries[: len(batch)]).log_softmax(-1).flatten(1)
                for batch in m.chunk(len(m) // 8)
            ]
        )

    logp = response(w)
    probs = logp.exp()
    self_cost = (probs * logp).sum(1)
    results: dict[str, Any] = {"teacher": rollouts(w, group)}
    for name, m in predictions.items():
        metrics = rollouts(m, group)
        # Rows are decoded models. Columns are target teachers on identical queries.
        cross = response(m) @ probs.T
        cost = (self_cost[None, :] - cross) / (queries.size(1) * queries.size(2))
        metrics["cost"] = cost.tolist()
        results[name] = metrics
        print(
            name,
            "KL",
            cost.diag().mean().item(),
            "solves",
            sum(metrics["solve"]),
            flush=True,
        )
    return results


def validate() -> dict[str, str]:
    import json

    torch.set_float32_matmul_precision("highest")
    all_metrics = []
    for start in range(0, 544, 32):
        all_metrics.append(rollouts(load_open(start, start + 32).cuda(), 4))
    results = evaluate(load_open(512, 544).cuda(), 5, None)
    return {
        name + ".json": json.dumps(data, sort_keys=True, allow_nan=False) + "\n"
        for name, data in [
            ("validation_paired_vectors", results),
            ("open_diagnostics", all_metrics),
            ("checkpoints", checkpoint_hashes()),
        ]
    }
