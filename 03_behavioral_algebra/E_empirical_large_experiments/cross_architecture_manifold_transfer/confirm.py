"""Access reserved data only from the committed scoring invocation."""

from typing import Any

import torch
from behavioral_algebra.fusion import TrajectoryDenoiser
from safetensors.torch import load_file

from capture import adapt, late_open
from gate import require_claim
from panel import audit, development, generate
from sources import STATE
from study import FINAL, bank, outcomes, paired, route


def evaluate(dev: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    require_claim()
    parts = development()
    items = generate(range(8, 16), 12)
    parts["heldout"] = items
    audit(parts)
    del parts["validation"]
    folder = STATE / "foreign"
    records = [
        adapt(m, d, parts, folder / f"{m}-{d}") for m in (3, 4) for d in range(6)
    ]
    foreign = bank([3, 4], "heldout", folder)
    order = dev["panel"]
    model = TrajectoryDenoiser(len(order) * 4 + 1, 4).double()
    model.load_state_dict(load_file(str(FINAL)))
    metrics = outcomes(model.eval(), order, foreign, parts["probe"], "heldout")
    open_scores = [late_open(m, items) for m in range(3)]
    raw = torch.cat([x[0] for x in open_scores] + [foreign["heldout"][:, :, 2]], 1)
    orbit = torch.cat([x[1] for x in open_scores] + [foreign["orbit"]], 1)
    calibration = torch.cat(
        (bank([0, 1, 2], "validation")["fit"][:, :, 2], foreign["fit"][:, :, 2]), 1
    )
    choices = route(calibration, parts["fit"], items, raw, orbit)
    return paired(items, metrics, choices, raw), {
        "foreign": records,
        "open_weights": dev["weights"],
        "length_only": 0.25,
    }
