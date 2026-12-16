"""Unchanged upstream cyclic routine on the new partitions and mixed anchors."""

from typing import Any

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor

from protocol import (
    CLAIM,
    DONORS,
    RECEIVERS,
    ROOT,
    STATE,
    development,
    goal,
    metrics,
    models,
    prior,
    queries,
    score,
    sensitivity,
)


def targets() -> dict[str, Tensor]:
    splits = ("screen", "probe", "fit", "val")
    scores: dict[str, dict[str, Tensor]] = {s: {} for s in splits}
    for name in dict.fromkeys(DONORS):
        tok, net = models.load(name)
        for s in splits:
            scores[s][name] = score(net, tok, queries(s))
        print(name, flush=True)
        del net
    data = {s: goal(scores[s], queries(s)) for s in splits}
    for s in ("screen", "probe", "val"):
        print("teacher", s, metrics(data[s], data[s], development(s)), flush=True)
    save_file(data, STATE / "targets.safetensors")
    return data


def fit(name: str, t: dict[str, Tensor]) -> None:
    tok, net = models.load(name)
    base = [layer.weight.detach().clone() for layer in models.blocks(net)]
    anchors = models.batches(tok, None)
    original = models.anchor_nll(net, anchors)
    anchor = sensitivity.cache(net, anchors)
    fit_panel = sensitivity.cache(net, models.batches(tok, queries("fit"), 64))
    probe = sensitivity.cache(net, models.batches(tok, queries("probe"), 64))
    basis = sensitivity.spaces(net, fit_panel, anchor)
    values = {
        f"{kind}{j}": getattr(b, kind).contiguous().cpu()
        for j, b in enumerate(basis)
        for kind in ("source", "dest")
    }

    def save(k: int, cores: Tensor) -> None:
        if k == 8:
            values["cores"] = cores.cpu()
        print(name, k, flush=True)

    steps = prior.decode(
        net,
        base,
        basis,
        fit_panel,
        probe,
        anchor,
        original,
        t["fit"],
        t["probe"],
        prior.CYCLIC,
        save,
    )
    values["steps"] = torch.tensor(steps)
    values["validation"] = score(net, tok, queries("val"))
    values["nll"] = torch.tensor(
        [original, models.anchor_nll(net, anchors)], dtype=torch.double
    )
    print(
        name,
        metrics(values["validation"], t["val"], development("val")),
        values["nll"],
        flush=True,
    )
    save_file(values, STATE / f"{name}_prior.safetensors")


def install_prior(net: Any, values: dict[str, Tensor]) -> None:
    for j, layer in enumerate(models.blocks(net)):
        delta = (values[f"dest{j}"].cuda() @ values["cores"][j].cuda()) @ values[
            f"source{j}"
        ].cuda().T
        layer.weight.copy_(layer.weight.float() + delta)


if __name__ == "__main__":
    if CLAIM.exists() or (ROOT / "results/manifest.json").exists():
        raise PermissionError
    path = STATE / "targets.safetensors"
    data = load_file(path) if path.exists() else targets()
    for name in RECEIVERS:
        if not (STATE / f"{name}_prior.safetensors").exists():
            fit(name, data)
