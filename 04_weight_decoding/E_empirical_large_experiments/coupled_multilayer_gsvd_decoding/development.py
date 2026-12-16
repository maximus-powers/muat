"""Run only development contrasts. Keep factors and per-item scores in the volume."""

import json
import math
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from fit import Factors, Study, merge, route, teacher
from protocol import (
    ARMS,
    BUDGETS,
    CLAIM,
    RANKS,
    RECEIVERS,
    ROOT,
    STATE,
    development,
    metrics,
    queries,
    score,
)

RESULTS = ROOT / "results"


def run_cell(
    s: Study, name: str, arm: int, n: int, r: int, edits: Factors | None = None
) -> Factors:
    key = f"{name}_{arm}_{n}_{r}"
    path = STATE / f"{key}.safetensors"
    record = RESULTS / f"{key}.json"
    if record.exists() and path.exists():
        return {
            k: v.cuda()
            for k, v in load_file(path).items()
            if k not in ("steps", "validation")
        }
    s.reset()
    trace: list[float] = []
    t = load_file(STATE / "targets.safetensors")["val"]
    if arm == 0:
        data = load_file(STATE / f"{name}_prior.safetensors")
        values = data["validation"]
        ratio = math.exp(float(data["nll"][1] - data["nll"][0]))
        trace = data["steps"].tolist()
        edits = {}
    else:
        if arm == 5:
            edits = {}
        if edits is None:
            edits, trace = s.solve(n, r, arm)
        hooks = []
        if arm == 4:
            hooks = route(s.net, edits)
        else:
            merge(s.net, s.base, edits)
        try:
            ratio = s.ratio()
            values = score(s.net, s.tok, queries("val"))
        finally:
            for hook in hooks:
                hook.remove()
    if ratio > 1.01 or not torch.isfinite(values).all():
        raise ValueError(key, ratio)
    result: dict[str, Any] = {
        "key": key,
        "family": name,
        "arm": ARMS[arm],
        "branches": n,
        "rank": r,
        "ratio": ratio,
        "steps": trace,
        "layers": [k[5:] for k in edits if k.startswith("left.")],
        **metrics(values, t, development("val")),
    }
    save_file(
        {
            k: v.contiguous().cpu()
            for k, v in {
                **edits,
                "validation": values,
                "steps": torch.tensor(trace),
            }.items()
        },
        path,
    )
    record.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(
        key,
        result["kl"],
        result["accuracy"],
        ratio,
        "zero",
        trace.count(0.0),
        flush=True,
    )
    return edits


@torch.no_grad()
def main() -> None:
    if CLAIM.exists() or (RESULTS / "manifest.json").exists():
        raise PermissionError
    RESULTS.mkdir(exist_ok=True)
    target = teacher()
    for name in RECEIVERS:
        s = Study(name, target)
        run_cell(s, name, 0, 256, 32)
        run_cell(s, name, 5, 0, 0)
        for arm in (1, 2, 3, 7):
            run_cell(s, name, arm, 16384, 64)
        routed = run_cell(s, name, 4, 16384, 64)
        run_cell(s, name, 8, 16384, 64, routed)
        if name == "small":
            for n in BUDGETS:
                for r in RANKS:
                    run_cell(s, name, 3, n, r)
        del s
        s = Study(name, target, shuffled=True)
        run_cell(s, name, 6, 16384, 64)
        del s


if __name__ == "__main__":
    main()
