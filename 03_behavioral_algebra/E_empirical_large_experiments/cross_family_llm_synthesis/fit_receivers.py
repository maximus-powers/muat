"""Development selection and native receiver fitting."""

from __future__ import annotations

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor

from algebra import Scores, Settings, compile_targets, distribution, screen, tune
from benchmark import Item, development, strip
from models import OPEN, STATE, anchor_nll, batches, blocks, emit, load
from sensitivity import cache, spaces
from subspace_decoder import PARALLEL, SCHEDULES, decode

RUNS = {
    "small": ["super", "combined", "code", "math_only"],
    "compact": ["super"],
    "high": ["large"],
}
MODELS = (*OPEN, "linear", "ties")


def prepare(
    dev: dict[str, list[Item]],
) -> tuple[Settings, dict[str, Scores], dict[str, Scores]]:
    data = {k: load_file(str(STATE / f"{k}.safetensors")) for k in MODELS}
    q = {s: {k: distribution(v[s], 1) for k, v in data.items()} for s in dev}
    gates = screen({k: v["screen"] for k, v in data.items()}, dev["screen"], 1)
    params = {k: int(v["params"]) for k, v in data.items()}
    cfg = tune(q["probe"], q["val"], dev["probe"], dev["val"], params, gates)
    cfg.update(gates=gates, params=params, observable="byte")
    return cfg, data, {s: compile_targets(q[s], cfg) for s in ("fit", "probe", "val")}


def methods(task: str) -> tuple[str, ...]:
    return (PARALLEL,) if task in ("code", "math_only") else SCHEDULES


def run(receiver: str, dev: dict[str, list[Item]], targets: dict[str, Scores]) -> None:
    if (STATE / f"{receiver}_basis.safetensors").exists():
        raise FileExistsError("Refusing to overwrite a fitted basis")
    tok, net = load(receiver)
    base = [layer.weight.detach().clone() for layer in blocks(net)]
    panels = {
        s: batches(tok, strip(dev[s]), 64 if s != "val" else 32)
        for s in ("fit", "probe", "val")
    }
    anchors = batches(tok, None)
    fit = cache(net, panels["fit"])
    probe = cache(net, panels["probe"])
    anchor = cache(net, anchors)
    base_anchor_nll = float(load_file(str(STATE / f"{receiver}.safetensors"))["anchor"])
    basis = spaces(net, fit, anchor)
    save_file(
        {
            f"{kind}{j}": getattr(b, kind).contiguous()
            for j, b in enumerate(basis)
            for kind in ("source", "dest", "penalty")
        },
        str(STATE / f"{receiver}_basis.safetensors"),
    )
    for task in RUNS[receiver]:
        for method in methods(task):
            key = f"{receiver}_{task}_{method}"
            path = STATE / f"{key}.safetensors"
            if path.exists():
                raise FileExistsError(path)
            records: dict[str, Tensor] = {}

            def save(
                k: int,
                cores: Tensor,
                records: dict[str, Tensor] = records,
                key: str = key,
            ) -> None:
                records[f"core{k}"] = cores.cpu()
                records[f"val{k}"] = emit(net, panels["val"])
                records[f"anchor{k}"] = torch.tensor(
                    anchor_nll(net, anchors), dtype=torch.double
                )
                print(key, k, flush=True)

            trace = decode(
                net,
                base,
                basis,
                fit,
                probe,
                anchor,
                base_anchor_nll,
                targets["fit"][task],
                targets["probe"][task],
                method,
                save,
            )
            records["steps"] = torch.tensor(trace)
            save_file(records, str(path))


def fit_all() -> None:
    torch.manual_seed(571)
    torch.set_num_threads(4)
    dev = development()
    cfg, _, targets = prepare(dev)
    print(cfg["steps"], flush=True)
    for receiver in RUNS:
        run(receiver, dev, targets)


if __name__ == "__main__":
    fit_all()
