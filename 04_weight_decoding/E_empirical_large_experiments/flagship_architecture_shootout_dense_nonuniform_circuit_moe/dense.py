"""Closed-form final MLP updates for the same-shape and growth controls."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from typing import Any

import torch
from torch import Tensor
from weight_decoding.adaptive_sweep_controller import (
    AdaptiveSweepController,
    Guard,
    Panel,
)
from weight_decoding.superposition_custom_blueprint_compiler import (
    blueprint,
    widen,
)
from weight_decoding.superposition_custom_blueprint_compiler import (
    load as superposition,
)

from banks import read
from capture import SPECIALISTS, evidence
from config_check import finish
from donors import admitted, load, prompt_ids
from headroom import guard, padded, panel, predict, projected
from weights import ROOT


def contrast(size: str, name: str) -> Tensor:
    if any(not admitted(evidence(k)) for k in SPECIALISTS):
        raise ValueError("Ineligible donor")
    baseline = torch.tensor(read(f"capture-{size}.json")[name])
    scores = torch.stack(
        [torch.tensor(read(f"capture-{k}.json")[name]) for k in SPECIALISTS]
    )
    return (scores - baseline).clamp(-1, 1).cuda()


def directions(model: Any, h: Tensor, labels: Tensor) -> Tensor:
    norm = model.model.norm
    g = model.lm_head.weight[labels].float() * norm.weight.float()
    rms = (h.square().mean(1, keepdim=True) + norm.variance_epsilon).sqrt()
    gradient = (g - h * (g * h).mean(1, keepdim=True) / rms.square()) / rms
    axis = model.lm_head.weight[model.config.eos_token_id].float()
    axis = axis / axis.norm()
    gradient = gradient - (32 / 33) * torch.outer(gradient @ axis, axis)
    value: Tensor = gradient / gradient.square().sum(1, keepdim=True).clamp_min(1e-12)
    return value


def loads(model: Any, tok: Any) -> list[float]:
    ids, mask = padded(
        [prompt_ids(tok, p) for _, _, p, _ in panel("X_fit")[::8]], tok.eos_token_id
    )
    result = model.model(
        ids,
        attention_mask=mask,
        position_ids=(mask.cumsum(1) - 1).clamp_min(0),
        output_hidden_states=True,
        use_cache=False,
    )
    return [superposition(t[:, -1]) for t in result.hidden_states[1:]]


def expand(model: Any, values: list[float], track: str) -> Any:
    if track == "A":
        return model
    if track == "B1":
        hot = sorted(range(len(values)), key=values.__getitem__)[-2:]
        for i, layer in enumerate(model.model.layers):
            widen(layer.mlp, 512, False, i in hot)
        model.config.intermediate_size += 512
        return model
    if track not in ("B2", "B3"):
        raise ValueError("Unknown architecture")
    return blueprint(
        model,
        values,
        256,
        2 if track == "B2" else 1,
        "depth" if track == "B2" else "joint",
    )


def identifiers(name: str) -> Panel:
    return tuple(p for _, _, p, _ in panel(name))


@torch.inference_mode()
def run(size: str, track: str) -> None:
    torch.manual_seed(45)
    model, tok = load(size)
    values = loads(model, tok)
    model = expand(model, values, track)
    fit, h, labels = predict(model, tok, panel("X_fit"))
    protected, _, _ = predict(model, tok, panel("P_guard"))
    select, original, y = predict(model, tok, panel("P_select"))
    objective = (0.5 + contrast(size, "X_fit").amax(0).clamp(0, 0.5))[
        :, None
    ] * directions(model, h, labels)
    target = 0.5 + contrast(size, "P_select").amax(0).clamp(0, 0.5)
    weight = model.model.layers[-1].mlp.down_proj.weight
    base = weight.clone()

    def step(state: Tensor, rows: Panel, eta: float) -> Tensor:
        if rows != identifiers("X_fit"):
            raise ValueError("Unexpected fit panel")
        remaining = objective - fit @ (state.float() - base.float()).T
        return (state.float() + eta * projected(fit, protected, remaining)).to(base)

    def logits(state: Tensor) -> Tensor:
        value: Tensor = (
            model.model.norm(state.bfloat16()).float() * model.lm_head.weight[y].float()
        ).sum(-1)
        return value

    start = logits(original)

    def residual(state: Tensor, rows: Panel) -> float:
        if rows != identifiers("P_select"):
            raise ValueError("Unexpected selection panel")
        prediction = original + select @ (state.float() - base.float()).T
        return float((target - (logits(prediction) - start)).abs().mean())

    history = []

    def measure(state: Tensor, rows: Panel) -> Guard:
        if rows != identifiers("G_cal"):
            raise ValueError("Unexpected retention panel")
        weight.copy_(state)
        result = guard(model, tok)
        history.append(asdict(result))
        return result

    best = AdaptiveSweepController().run(
        base,
        fit=identifiers("X_fit"),
        p_select=identifiers("P_select"),
        g_cal=identifiers("G_cal"),
        step=step,
        residual=residual,
        guard=measure,
    )
    weight.copy_(best.state)
    arm = size + "-" + track
    dest = ROOT / "compiled" / arm
    dest.mkdir(exist_ok=False, parents=True)
    model.save_pretrained(dest, safe_serialization=True)
    finish(size, arm, dest)
    result = {
        "arm": arm,
        "sweeps": best.k,
        "schedule": best.schedule,
        "residual": best.residual,
        "initial": residual(base, identifiers("P_select")),
        "guards": history,
        "loads": values,
    }
    (ROOT / f"sweeps-{arm}.json").write_text(json.dumps(result, allow_nan=False))
    print(arm, best.k, best.schedule, best.residual)


if __name__ == "__main__":
    run(*sys.argv[1:])
