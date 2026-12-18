"""Real-weight protected final-layer edits on a common panel of trajectories."""

from __future__ import annotations

import json
import math
import sys
from dataclasses import asdict
from typing import Any

import torch
from behavioral_algebra.base_family_headroom import BaseFamilySuperpositionHeadroom
from behavioral_algebra.pareto import evaluate_natural_stop_rollouts
from torch import Tensor
from weight_decoding.adaptive_sweep_controller import Guard

from banks import read, sha
from donors import load, prompt_ids
from weights import ROOT

Rows = list[tuple[str, int, str, str]]


def panel(key: str) -> Rows:
    if key not in ("X_fit", "P_select", "P_cal", "P_guard", "G_cal"):
        raise ValueError("Unknown development bank")
    rows: Rows = read(key + ".json")
    if sha(json.dumps(rows)) != read("screen.json")["bank_sha256"][key]:
        raise ValueError("Changed trajectories")
    return rows


def padded(rows: list[list[int]], pad: int) -> tuple[Tensor, Tensor]:
    length = max(map(len, rows))
    ids = torch.tensor(
        [[pad] * (length - len(row)) + row for row in rows], device="cuda"
    )
    mask = (
        torch.arange(length, device="cuda")[None, :]
        >= length - torch.tensor(list(map(len, rows)), device="cuda")[:, None]
    )
    return ids, mask.long()


def predict(model: Any, tok: Any, rows: Rows) -> tuple[Tensor, Tensor, Tensor]:
    keys = []
    states = []

    def capture(module: Any, args: tuple[Tensor, ...]) -> None:
        keys.append(args[0][:, -1].float().clone())

    def stream(module: Any, args: tuple[Tensor, ...]) -> None:
        states.append(args[0][:, -1].float().clone())

    hook = model.model.layers[-1].mlp.down_proj.register_forward_pre_hook(capture)
    pre = model.model.norm.register_forward_pre_hook(stream)
    answers: list[int] = []
    try:
        for i in range(0, len(rows), 16):
            part = rows[i : i + 16]
            ids, mask = padded(
                [prompt_ids(tok, p) for _, _, p, _ in part], tok.eos_token_id
            )
            model.model(
                ids,
                attention_mask=mask,
                position_ids=(mask.cumsum(1) - 1).clamp_min(0),
                use_cache=False,
            )
            answers.extend(
                tok.encode(a, add_special_tokens=False)[0] for _, _, _, a in part
            )
    finally:
        hook.remove()
        pre.remove()
    return torch.cat(keys), torch.cat(states), torch.tensor(answers, device="cuda")


def guard(model: Any, tok: Any, cap: int = 512) -> Guard:
    rows = panel("G_cal")
    ends = model.generation_config.eos_token_id
    stops = {ends} if isinstance(ends, int) else set(ends or [tok.eos_token_id])
    eos = tok.eos_token_id
    rollouts = []
    nll = []
    for start in range(0, len(rows), 32):
        part = rows[start : start + 32]
        ids, mask = padded([prompt_ids(tok, p) for _, _, p, _ in part], eos)
        generated = model.generate(
            ids,
            attention_mask=mask,
            do_sample=False,
            pad_token_id=eos,
            max_new_tokens=cap,
            use_cache=True,
        )
        for sequence in generated[:, ids.size(1) :].tolist():
            end = next((i for i, t in enumerate(sequence) if t in stops), None)
            rollouts.append(sequence if end is None else sequence[:end] + [eos])
        ids, mask = padded(
            [tok.encode(a, add_special_tokens=False) for _, _, _, a in part], eos
        )
        output = model.model(
            ids,
            attention_mask=mask,
            position_ids=(mask.cumsum(1) - 1).clamp_min(0),
            use_cache=False,
        )
        valid = mask[:, :-1].bool()
        hidden = output.last_hidden_state[:, :-1][valid]
        labels = ids[:, 1:][valid]
        for h, y in zip(hidden.split(128), labels.split(128), strict=True):  # type: ignore[no-untyped-call]
            nll.append(
                torch.nn.functional.cross_entropy(
                    model.lm_head(h).float(), y, reduction="none"
                )
            )
    return Guard(
        math.exp(float(torch.cat(nll).mean())),
        evaluate_natural_stop_rollouts(rollouts, eos_token_id=eos),
    )


def projected(fit: Tensor, protect: Tensor, response: Tensor) -> Tensor:
    q = torch.linalg.qr(protect.double().T, mode="reduced").Q
    x = fit.double()
    x = x - (x @ q) @ q.T
    gram = x @ x.T
    gram.diagonal().add_(0.01 * gram.diagonal().mean())
    value: Tensor = (torch.linalg.solve(gram, response.double()).T @ x).float()
    return value


def retention(base: Guard, trial: Guard) -> bool:
    return (
        base.valid(128)
        and trial.valid(128)
        and trial.perplexity <= 1.005 * base.perplexity
        and trial.natural.eos_rate >= max(0.5, base.natural.eos_rate - 0.01)
        and trial.natural.repetition_rate <= base.natural.repetition_rate
    )


@torch.inference_mode()
def run(name: str, cap: int = 512) -> None:
    model, tok = load(name)
    params = sum(p.numel() for p in model.parameters())
    x, h, labels = predict(model, tok, panel("X_fit"))
    protected, _, _ = predict(model, tok, panel("P_guard"))
    _, before, probe = predict(model, tok, panel("P_cal"))
    norm = model.model.norm

    def score(state: Tensor) -> Tensor:
        value: Tensor = (
            norm(state.bfloat16()).float() * model.lm_head.weight[probe].float()
        ).sum(-1)
        return value

    gradient = model.lm_head.weight[labels].float() * norm.weight.float()
    rms = (h.square().mean(1, keepdim=True) + norm.variance_epsilon).sqrt()
    direction = (
        gradient - h * (gradient * h).mean(1, keepdim=True) / rms.square()
    ) / rms
    response = direction / direction.square().sum(1, keepdim=True).clamp_min(1e-12)
    edit = projected(x, protected, response)
    base = guard(model, tok, cap)
    weight = model.model.layers[-1].mlp.down_proj.weight
    weight.copy_((weight.float() + edit).to(weight))
    _, after, _ = predict(model, tok, panel("P_cal"))
    trial = guard(model, tok, cap)
    gain = score(after) - score(before)
    error = float((1 - gain).abs().mean())
    clean = retention(base, trial)
    measurement = BaseFamilySuperpositionHeadroom.measure(
        model.config.model_type,
        parameters=params,
        features=len(x),
        protected_keys=protected,
        activations=x,
        residual_before=1.0,
        residual_after=error,
        veto_clean=clean,
    )
    result = {
        "model": name,
        "revision": read("models.json")[name]["revision"],
        "parameters": params,
        "base": asdict(base),
        "trial": asdict(trial),
        "clean": clean,
        "residual": error,
        "delta_z": gain.tolist(),
        "measurement": asdict(measurement),
    }
    torch.save(weight.cpu(), ROOT / f"edited-{cap}-{name}.pt")
    (ROOT / f"headroom-{cap}-{name}.json").write_text(
        json.dumps(result, allow_nan=False)
    )
    print(name, measurement, base, trial, error)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
