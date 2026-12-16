"""Apply the fixed development protocol or the same scoring equations after release."""

from __future__ import annotations

import json
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor

from methods import clr, folded_scores, pool, statistics, transport
from problems import DOMAINS, Item, development
from references import references
from resources import CLAIM, HERE, PINS, STATE, write

MEMBERS = ("coder", "math", "instruct", "tiny")
DONORS = ("coder", "math")
RECEIVERS = ("small", "tiny")


def install(net: Any, name: str) -> None:
    """Install final rows once. The input embedding remains unchanged."""
    patch = load_file(STATE / f"{name}.safetensors")
    head = net.lm_head
    net.config.tie_word_embeddings = False
    head.weight = torch.nn.Parameter(head.weight.detach().clone(), requires_grad=False)
    head.weight.index_copy_(
        0, patch["ids"].to(head.weight.device), patch["rows"].to(head.weight)
    )


def shuffled(sizes: list[int]) -> Tensor:
    rng = torch.Generator().manual_seed(7583)
    order: list[Tensor] = []
    for size in sizes:
        order.append(
            torch.randperm(size, generator=rng) + sum(len(entry) for entry in order)
        )
    return torch.cat(order)


def coordinates(s: dict[str, Tensor]) -> Tensor:
    return torch.cat([clr(s["scores"]), clr(s["logits"])], 1)


def targets(raw: dict[str, Tensor], perm: Tensor) -> dict[str, Tensor]:
    out = {}
    for receiver in RECEIVERS:
        for donor in DONORS:
            changes = transport(
                raw[receiver], raw[donor], raw["compact"], raw["base"], perm
            )
            for key, z in changes.items():
                out[f"target_{receiver}_{donor}_{key}"] = z
    return out


def predictions(z: Tensor) -> dict[str, Any]:
    pred = z[:, :4].argmax(1)
    counts = pred.bincount(minlength=4)
    p = counts.double() / len(pred)
    return {
        "counts": counts.tolist(),
        "entropy_bits": float(
            -torch.special.xlogy(p, p).sum()
            / torch.log(torch.tensor(2.0, dtype=torch.double))
        ),
        "by_domain": {
            key: v.bincount(minlength=4).tolist()
            for key, v in zip(DOMAINS, pred.chunk(4), strict=True)
        },
    }


def scores(
    items: list[Item], *, final: bool = False
) -> tuple[dict[str, Tensor], dict[str, dict[str, float]]]:
    if final != CLAIM.is_file():
        raise PermissionError("Invalid stage")
    dev = development()
    if not final and items != dev[448:]:
        raise ValueError("Expected validation only")
    calibration = references(dev[:192])
    root = STATE / "final" if final else STATE
    small = load_file(root / "small.safetensors")
    subset = slice(None) if final else slice(448, None)
    raw = {k: coordinates(load_file(root / f"{k}.safetensors"))[subset] for k in PINS}
    out = targets(raw, shuffled([len(items)]))
    for k in PINS:
        out[k] = load_file(root / f"{k}.safetensors")["scores"][subset]
    stack = torch.stack(
        [
            torch.cat(
                [coordinates(load_file(STATE / f"{k}.safetensors"))[:192], raw[k]]
            )
            for k in MEMBERS
        ]
    )
    prompts = [p.prompt for p in dev[:192] + items]
    for key, z in pool(stack, calibration, prompts).items():
        out[key] = z[192:]
    details = json.loads((STATE / "native.json").read_text())
    for name in details:
        if name == "small":
            continue
        patch = load_file(STATE / f"{name}.safetensors")
        if not torch.equal(patch["ids"], small["ids"]):
            raise ValueError("Native vocabulary changed")
        values = folded_scores(small, patch["rows"])[subset]
        dense = (
            small["hidden"][small["starts"][subset]].float()
            @ patch["rows"][:4096].float().T
        )
        out[name] = torch.cat([values, clr(dense)], 1)
    return out, details


def table(out: dict[str, Tensor], y: Tensor) -> dict[str, dict[str, float]]:
    metrics = {name: statistics(z, y) for name, z in out.items()}
    metrics["best_single_model"] = {
        k: (min if k == "nll" else max)(metrics[m][k] for m in MEMBERS)
        for k in metrics["small"]
    }
    for k in set(PINS) | set(json.loads((STATE / "native.json").read_text())):
        metrics[k]["byte_nll"] = float(-out[k][torch.arange(len(y)), y].mean())
    for key, z in out.items():
        if key.startswith("merged_"):
            ref = out["target_" + key.removeprefix("merged_")]
            metrics[key]["clr_rmse"] = float(
                (z[:, 4:] - ref[:, 4:]).square().mean().sqrt()
            )
    return metrics


def validation() -> None:
    torch.set_num_threads(4)
    val = development()[448:]
    out, details = scores(val)
    y = references(val)
    metrics = table(out, y)
    save_file(
        {k: v[:, :4].contiguous().clone() for k, v in out.items()},
        STATE / "validation.safetensors",
    )
    write(
        HERE / "results/validation.json",
        {
            "predictions": {k: predictions(z) for k, z in out.items()},
            "budget": json.loads((STATE / "budget.json").read_text()),
            "metrics": metrics,
            "native": details,
            "items": len(y),
            "orbits": len(y) // 4,
        },
    )


if __name__ == "__main__":
    validation()
