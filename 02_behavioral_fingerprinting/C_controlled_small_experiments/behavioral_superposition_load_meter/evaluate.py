"""Cohort measurement with disjoint development splits."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from weight_decoding.generation import GraphTokenHypernet  # type: ignore[import-untyped]

from behavior import black, new_net, train_prior
from meters import D, queries, white
from planted import Teacher, capacity, cohort, scale_error, support

STATE = Path("/vol/refinement_state/behavioral_superposition_load_meter")
RESULTS = Path(__file__).resolve().parent / "results"
Rows = list[dict[str, Any]]
Cohort = list[tuple[int, float, bool, Teacher]]


def measure(models: Cohort, panel: list[int], net: GraphTokenHypernet) -> Rows:
    x = queries()[:1024]
    flips = x[:128, None, :] * (1 - 2 * torch.eye(D))
    rows = []
    for pair, load, scar, model in models:
        twin = model.twin()
        row: dict[str, Any] = {
            "pair": pair,
            "load": load,
            "scar": scar,
            "slack": capacity(model),
            "active": support(model, x),
            "stale_norm": float(model.stale.norm()),
            "profile_error": scale_error(twin),
        }
        if row["active"] != D * load:
            raise ValueError("inactive planted feature")
        outputs = []
        for name, m in (("original", model), ("twin", twin)):
            y, h = m.forward(x)
            f = m.forward(flips.flatten(0, 1))[0].reshape(128, D, -1)
            outputs.append(torch.cat((y, f.flatten(0, 1))))
            row[name] = {
                "black": black(y, f, panel, net),
                "white": white(h),
                "variance": float(h.var(0).sum()),
            }
        row["gauge_error"] = float((outputs[0] - outputs[1]).abs().max())
        if row["gauge_error"] > 1e-9 or row["profile_error"] > 1e-6:
            raise ValueError("invalid gauge")
        if scar:
            clean = replace(model, stale=torch.zeros_like(model.stale))
            y, h = clean.forward(x)
            f = clean.forward(flips.flatten(0, 1))[0].reshape(128, D, -1)
            row["ablated"] = {
                "black": black(y, f, panel, net),
                "white": white(h),
                "variance": float(h.var(0).sum()),
                "output_error": float(
                    (outputs[0] - torch.cat((y, f.flatten(0, 1)))).abs().max()
                ),
            }
        rows.append(row)
    return rows


def restore(meta: dict[str, Any]) -> GraphTokenHypernet:
    path = STATE / (meta["prior"] + ".safetensors")
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["prior"]:
        raise ValueError("prior drift")
    net = new_net()
    net.load_state_dict(load_file(str(path)))
    return net.eval()


def development() -> None:
    from open_profiles import profile

    torch.set_num_threads(1)
    fit = cohort(3100, 8)
    panel, net = train_prior(
        torch.stack([m.forward(queries()[:576])[0] for *_, m in fit])
    )
    STATE.mkdir(exist_ok=True, parents=True)
    tmp = STATE / "prior.tmp"
    save_file(net.state_dict(), str(tmp))
    digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
    tmp.replace(STATE / (digest + ".safetensors"))
    data: dict[str, Any] = {"prior": digest, "panel": panel}
    for key, models in (("fit", fit), ("validation", cohort(4200, 4))):
        data[key] = measure(models, panel, net)
        print(key, len(data[key]), flush=True)
    data["open"] = []
    for spec in json.loads(Path("checkpoints.json").read_text()):
        row = profile(*spec)
        if [row[k] for k in ("repo", "step", "revision")] != spec:
            raise ValueError("checkpoint drift")
        y, flips = [torch.tensor(row.pop(k), dtype=torch.double) for k in ("y", "pert")]
        row["black"] = black(y, flips, panel, net)
        data["open"].append(row)
    (RESULTS / "measurements.json").write_text(
        json.dumps(data, sort_keys=True, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    development()
