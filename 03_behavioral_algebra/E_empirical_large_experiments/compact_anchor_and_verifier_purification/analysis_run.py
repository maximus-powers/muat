"""Apply the fixed development protocol or the same scoring equations after release."""

from __future__ import annotations

import json
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor

from methods import clamp, clr, guarded, perplexity, pool, purify, statistics, transport
from problems import Item, development, verify
from resources import CLAIM, HERE, PINS, STATE, write

MEMBERS = ("coder", "math", "instruct", "tiny")
DONORS = ("coder", "math")
RECEIVERS = ("small", "tiny")
FIT = slice(192, 448)


def fit_native(
    small: dict[str, Tensor], ids: Tensor, targets: dict[str, Tensor]
) -> dict[str, dict[str, float]]:
    base = perplexity(small, ids, torch.zeros_like(small["head"]))
    details = {"small": {"ppl": base, "ppl_ratio": 1.0}}
    for name, target in targets.items():
        delta, ppl, scale = guarded(small, ids, target, base)
        if not scale:
            raise ValueError("No nonzero feasible merge")
        rows = (small["head"].float() + delta).to(small["head"].dtype)
        save_file({"rows": rows, "ids": ids}, STATE / f"{name}.safetensors")
        details[name] = {"ppl": ppl, "ppl_ratio": ppl / base, "scale": scale}
    return details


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


def scores(
    items: list[Item], *, final: bool = False
) -> tuple[dict[str, Tensor], dict[str, dict[str, float]]]:
    if final != CLAIM.is_file():
        raise PermissionError("Invalid stage")
    dev = development()
    calibration = torch.tensor([verify(p) for p in dev[:192]])
    root = STATE / "final" if final else STATE
    small = load_file(root / "small.safetensors")
    raw = {k: clr(load_file(root / f"{k}.safetensors")["logits"]) for k in PINS}
    raw["small"] = clr(small["hidden"].float() @ small["head"].float().T)
    subset = slice(0, None) if final else slice(448, None)
    perm = shuffled([len(items)] if final else [64, 128, 256, 192])
    out = {k: v[subset] for k, v in raw.items()}
    train = {}
    for receiver in RECEIVERS:
        for donor in DONORS:
            targets = transport(
                raw[receiver], raw[donor], raw["compact"], raw["base"], perm
            )
            for key, z in targets.items():
                label = f"{receiver}_{donor}_{key}"
                out["target_" + label] = z[subset]
                if not final and receiver == "small":
                    train["merged_" + label] = z[FIT]
            if not final and receiver == "small":
                train[f"purified_{donor}"] = purify(
                    targets["compact_anchor_transport"][FIT]
                )
    stack = torch.stack([raw[k] for k in MEMBERS])
    if final:
        ref = torch.stack(
            [
                clr(load_file(STATE / f"{k}.safetensors")["logits"][:192])
                for k in MEMBERS
            ]
        )
        stack = torch.cat((ref, stack), 1)
    prompts = [p.prompt for p in ((dev[:192] + items) if final else items)]
    for key, z in pool(stack, calibration, prompts).items():
        out[key] = z[192:] if final else z[subset]
    if not final:
        own = raw["small"][FIT]
        mask = load_file(STATE / "branches.safetensors")["accepted"]
        train.update(
            self_orbit=purify(own),
            self_verifier=clamp(own, mask),
            self_orbit_verifier=purify(clamp(own, mask)),
        )
        ids = torch.tensor(
            json.loads((STATE / "lexicon.json").read_text())["ids"]["small"]
        )
        details = fit_native(small, ids, train)
    else:
        details = json.loads((HERE / "results/validation.json").read_text())["native"]
    for name in details:
        if name == "small":
            continue
        patch = load_file(STATE / f"{name}.safetensors")
        out[name] = clr(small["hidden"][subset].float() @ patch["rows"].float().T)
    return out, details


def table(out: dict[str, Tensor], y: Tensor) -> dict[str, dict[str, float]]:
    metrics = {name: statistics(z, y) for name, z in out.items()}
    metrics["best_single_model"] = {
        k: (min if k == "nll" else max)(metrics[m][k] for m in MEMBERS)
        for k in metrics["small"]
    }
    return metrics


def validation() -> None:
    torch.set_num_threads(4)
    items = development()
    out, details = scores(items)
    val = items[448:]
    y = torch.tensor([verify(p) for p in val])
    metrics = table(out, y)
    for key, z in out.items():
        if key.startswith("merged_"):
            ref = out["target_" + key.removeprefix("merged_")]
            metrics[key]["clr_rmse"] = float((z - ref).square().mean().sqrt())
    save_file(
        {k: v[:, :4].contiguous().clone() for k, v in out.items()},
        STATE / "validation.safetensors",
    )
    write(
        HERE / "results/validation.json",
        {"metrics": metrics, "native": details, "items": len(y), "orbits": len(y) // 4},
    )


if __name__ == "__main__":
    validation()
