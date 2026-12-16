"""Fit without answers, then evaluate every predeclared arm."""

from __future__ import annotations

import argparse
import json
import math
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from circuits import (
    BASE,
    ISO,
    MERGED,
    PLAIN,
    PROBE,
    RANDOM,
    RANK,
    ROUTED,
    SHUFFLE,
    Router,
    design,
    factors,
    float_count,
    gates,
    iso_factors,
    replay,
    routing,
    search,
)
from collect import PINS, RECEIVERS, disk, metal
from evaluate import likelihood, load, metrics, prose_summary, prose_table, target
from panel import ROOT, STATE, development, digest, keys, oracle, prose_panels

RESULTS = ROOT / "results"
WIDTHS = (1, 4, 8, 16, 32)
DEPTHS = (1, 2, 4, 8, 16)
GREEDY = "greedy_B1"
DEEP = "iso_flop_deeper_greedy_B1"
Row = dict[str, Any]


def grid() -> list[tuple[str, int, int, int]]:
    return (
        [(m, k, 1, 1) for k in DEPTHS for m in (ROUTED, PLAIN, MERGED, SHUFFLE, RANDOM)]
        + [(GREEDY, 4, 1, 1), (DEEP, 16, 1, 1)]
        + [("beam", 4, b, keep) for b in WIDTHS[1:] for keep in (1, 2, 4)]
    )


def check_inputs() -> None:
    expected = digest(json.dumps(development()))
    lex = (STATE / "lexicon.json").read_text()
    words = json.loads(lex)
    if len(set(words)) != 4096 or words[:4] != list("0123"):
        raise ValueError("lexicon")
    for name, (_, rev) in PINS.items():
        with safe_open(STATE / (name + ".safetensors"), framework="pt") as f:
            if f.metadata() != {
                "revision": rev,
                "prompts": expected,
                "words": digest(lex),
            }:
                raise ValueError(name)


def run(name: str, y: torch.Tensor) -> None:
    d = load(name)
    x, a, head = d["task"], d["anchor"], d["head"]
    print(name, "FP64", x.shape, a.shape, d["layers"], flush=True)
    data = design(x, a, head, y)
    boundary = []
    for k in DEPTHS:
        r = routing(data, ROUTED, k)
        assert r is not None
        for offset in (-0.2, -0.1, -0.05, -0.01, 0.0, 0.01, 0.05, 0.1, 0.2):

            def active(h: torch.Tensor, r: Router = r, offset: float = offset) -> float:
                return float((gates(h.double(), r, offset) > 0).any(1).double().mean())

            boundary.append(
                {
                    "k": k,
                    "offset": offset,
                    "anchor_fpr": active(a[-1]),
                    "probe_tpr": active(x[-1, PROBE]),
                    "val_tpr": active(x[-1, 704:]),
                }
            )
    rows: list[Row] = []
    answers = torch.tensor([oracle(key) for key in keys("val")])
    anchor_states = {BASE: a[-1].double()}

    def add(key: str, h: torch.Tensor, **info: Any) -> None:
        kl, acc = metrics(h, head, y[704:], answers)
        rows.append(
            dict(
                id=key,
                kl=float(kl.mean()),
                accuracy=float(acc.mean()),
                by_domain=acc.view(4, -1).mean(1).tolist(),
                **info,
            )
        )

    add(BASE, x[-1, 704:], method=BASE, k=0)
    folder = STATE / name
    folder.mkdir(exist_ok=True)
    for method, k, b, keep in grid():
        part_b = method in ("beam", GREEDY, DEEP)
        path, r = search(data, "beam" if part_b else method, k, b, keep)
        f = factors(path, r, data.inverse, method == MERGED)
        key = f"{method}_{k}_{b}_{keep}"
        save_file(
            {key_: val.contiguous() for key_, val in f.items()},
            str(folder / (key + ".safetensors")),
        )
        edited = replay(a, f)
        if r is None:
            anchor_states[key] = edited
        elif not torch.equal(edited, anchor_states[BASE]):
            raise ValueError("anchor changed")
        add(
            key,
            replay(x[:, 704:], f),
            method=method,
            k=k,
            width=b,
            keep=keep,
            proposals=path.proposals,
            screen_loss=path.score,
            alpha=f["alpha"].tolist(),
            rank=k * RANK,
            projection_count=512 if part_b else k,
        )
        print(name, key, round(rows[-1]["kl"], 6), rows[-1]["accuracy"], flush=True)
    with metal(name):
        nll = likelihood(name, anchor_states, d["labels"])
    for row in rows:
        row["anchor_ppl_ratio"] = math.exp(nll.get(row["id"], nll[BASE]) - nll[BASE])
        row["admissible"] = row["anchor_ppl_ratio"] <= 1.005

    def choose(method: str) -> Row:
        candidates = [r for r in rows if r["method"] == method and r["admissible"]]
        if method == ROUTED:
            return min(
                candidates, key=lambda row: (-row["accuracy"], row["kl"], row["k"])
            )
        return min(
            candidates,
            key=lambda row: (row["kl"], -row["accuracy"], row["width"], row["keep"]),
        )

    k = choose(ROUTED)["k"]
    chosen = [
        choose(ROUTED)["id"],
        f"{MERGED}_{k}_1_1",
        choose("beam")["id"],
        f"{GREEDY}_4_1_1",
        f"{DEEP}_16_1_1",
    ]
    report = {
        "receiver": name,
        "anchor_tokens": len(d["labels"]),
        "base_nll": nll[BASE],
        "layers": d["layers"].tolist(),
        "rows": rows,
        "boundary": boundary,
        "selected": chosen,
    }
    (RESULTS / f"validation_{name}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(name, chosen, disk(), flush=True)


def controls(name: str, y: torch.Tensor) -> None:
    # Preserve all previous rows and the validation-selected K. No diagnostic
    # passage participates in fitting, selection or the calibration cap.
    path = RESULTS / f"validation_{name}.json"
    report = json.loads(path.read_text())
    chosen = report["selected"][:5]
    rows = [row for row in report["rows"] if row["method"] != ISO]
    d = load(name)
    x, a, head = d["task"], d["anchor"], d["head"]
    data = design(x, a, head, y)
    answers = torch.tensor([oracle(key) for key in keys("val")])
    iso_states = {BASE: a[-1]}
    routed = load(f"{name}/{chosen[0]}")
    for row in rows:
        if row["method"] != BASE:
            row["floats"] = float_count(load(f"{name}/{row['id']}"))
    new_rows = []
    for k in DEPTHS:
        key = f"{ISO}_{k}_1_1"
        f = iso_factors(data, k)
        budget = next(
            row["floats"] for row in rows if row["method"] == ROUTED and row["k"] == k
        )
        if float_count(f) != budget:
            raise ValueError(key)
        save_file(f, str(STATE / name / (key + ".safetensors")))
        iso_states[key] = replay(a, f)
        kl, acc = metrics(replay(x[:, 704:], f), head, y[704:], answers)
        new_rows.append(
            {
                "id": key,
                "method": ISO,
                "k": k,
                "width": 1,
                "keep": 1,
                "rank": len(f["writes"]),
                "floats": budget,
                "projection_count": len(f["alpha"]),
                "alpha": f["alpha"].tolist(),
                "kl": float(kl.mean()),
                "accuracy": float(acc.mean()),
                "by_domain": acc.view(4, -1).mean(1).tolist(),
            }
        )
    summary = prose_summary(name, routed, d, iso_states)
    if abs(float(summary[BASE]) - report["base_nll"]) > 1e-5:
        raise ValueError("Calibration NLL mismatch")
    for row in new_rows:
        ratio = math.exp(float(summary[row["id"]] - summary[BASE]))
        row.update(anchor_ppl_ratio=ratio, admissible=ratio <= 1.005)
        index = next(
            i
            for i, other in enumerate(rows)
            if other["method"] == MERGED and other["k"] == row["k"]
        )
        rows.insert(index + 1, row)
    match = chosen[0].replace(ROUTED, ISO)
    report.update(
        rows=rows, selected=[*chosen, match], prose=prose_table(summary, routed)
    )
    save_file(
        summary,
        str(STATE / f"prose_{name}.safetensors"),
        metadata={
            "revision": PINS[name][1],
            "panels": digest(json.dumps(prose_panels())),
            "router": chosen[0],
        },
    )
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(name, report["prose"], new_rows[3], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--controls-only", action="store_true")
    args = parser.parse_args()
    check_inputs()
    RESULTS.mkdir(exist_ok=True)
    y = target(
        [load(n)["task"] for n in ("coder", "math", "instruct")], [512, 64, 128, 192]
    )
    for name in RECEIVERS:
        if not args.controls_only:
            run(name, y)
        controls(name, y)
