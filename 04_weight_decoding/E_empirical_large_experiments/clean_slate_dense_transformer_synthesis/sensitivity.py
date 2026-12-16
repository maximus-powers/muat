"""Tied readout sensitivity analysis using frozen 135M generators."""

import json
import math
from typing import Any

import torch
from safetensors.torch import load_file
from torch import Tensor

from benchmark import tasks, tokens
from generator import compile_model, create, nll, polish
from observations import answers
from teachers import STATE, make, observe, restore
from validation import hits, losses, targets


def sensitivity(
    tk: Any, cfg: Any, we: Tensor, penalty: float, confirmed: bool = False
) -> dict[str, Any]:
    split = "heldout" if confirmed else "validation"
    m = make(cfg, we, 555)
    rows = tasks(split, confirmed)
    x = tokens(tk, [q.prompt for q in rows])
    truth = answers(rows)
    data = load_file(str(STATE / "cache_135.safetensors"))
    ids = data["active"]
    panel, q, y = targets(m, 135, tk, x, "D" if confirmed else "C")
    g = create(m, 2, False)
    g.load_state_dict(load_file(str(STATE / "graph_135_2_48_active.safetensors")))
    z = []
    ratios = []
    for d in range(5):
        compile_model(m, g, panel[d, ids])
        ref = nll(m, tk, split)
        polish(m, tk, q[d], penalty=penalty)
        ratios.append(math.exp(nll(m, tk, split) - ref))
        z.append(observe(m, x))
    stack = torch.stack(z)
    compile_model(m, g, panel.mean(0)[ids])
    polish(m, tk, q.mean(0), penalty=penalty)
    mean = observe(m, x)
    compile_model(m, g, data["probe_star"][ids])
    ref = nll(m, tk, split)
    polish(m, tk, data["polish_fit_star"], penalty=penalty)
    row: dict[str, Any] = {
        "penalty": penalty,
        "ratios": ratios,
        "super_ratio": math.exp(nll(m, tk, split) - ref),
        "paired": losses(y, stack).mean(0).tolist(),
        "cost": losses(y[:, None], stack[None]).mean(-1).tolist(),
        "mean": losses(y, mean).mean(0).tolist(),
        "shuffle": losses(y, stack.roll(1, 0)).mean(0).tolist(),
        "super": hits(observe(m, x), truth),
    }
    best = int(data["best"])
    restore(m, 135, "AB"[best % 2], best // 2)
    editor = create(m, 2, True)
    editor.load_state_dict(load_file(str(STATE / "editor.safetensors")))
    compile_model(m, editor, data["probe_star"][ids], True)
    polish(m, tk, data["polish_fit_star"], penalty=penalty)
    row["editor"] = hits(observe(m, x), truth)
    if confirmed:
        return row
    print(penalty, ratios, row["super_ratio"])
    (STATE / f"penalty_{int(penalty)}.json").write_text(
        json.dumps(row, sort_keys=True, allow_nan=False)
    )
    return row
