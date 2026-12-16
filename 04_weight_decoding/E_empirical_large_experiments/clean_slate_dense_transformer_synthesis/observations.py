"""Cache functional observations and fit calibration-only fusion weights."""

import json
from typing import Any

import torch
from behavioral_algebra.fusion import (
    TrajectoryDenoiser,
    cluster_lcb,
    orbit_consensus,
    two_hop_handoff,
)
from behavioral_fingerprinting.active import logdet_panel
from safetensors.torch import save_file
from torch import Tensor

from benchmark import Query, tasks, tokens
from teachers import STATE, forward, make, observe, restore, sha


def answers(rows: list[Query]) -> Tensor:
    return torch.tensor([q.answer for q in rows])


def fusion(
    raw: Tensor,
    orbit: Tensor,
    first: Tensor,
    second: Tensor,
    route: Tensor,
    rows: list[Query],
) -> tuple[Tensor, dict[str, float]]:
    cluster = torch.tensor(
        [min(q.family // 8, 4) if q.left < 0 else min(q.left, 4) for q in rows]
    )
    z, _ = orbit_consensus(route[cluster], raw, orbit, seeds=2)
    idx = [i for i, q in enumerate(rows) if q.first]
    post = route[[min(rows[i].right, 4) for i in idx]][:, None, :].expand(-1, 2, -1)
    branch, answer, who = two_hop_handoff(first, second, route[cluster[idx]], post)
    z[idx] = second[torch.arange(len(idx)), branch, who[:, 1]]
    assert torch.equal(z[idx].argmax(1), answer)
    truth = torch.tensor([rows[i].branch for i in idx])
    return z, {
        "branch_accuracy": float((truth == branch).float().mean()),
        "final_accuracy": float((answers(rows)[idx] == answer).float().mean()),
    }


def trajectory(trace: Tensor) -> dict[str, float]:
    panel = trace[:, :, 0].flatten(2)
    local = trace[:, :, 1].permute(2, 0, 1, 3)
    net = TrajectoryDenoiser(panel.size(-1), 2)
    opt = torch.optim.Adam(net.parameters(), lr=0.005)
    for _ in range(80):
        loss = net.loss(panel, local[:40], seeds=2)
        opt.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]
        opt.step()
    pred = net.forecast(panel[:, :2], local[40:, :, :2]).detach()
    return {
        "forecast_mse": float((pred - local[40:, :, 2]).square().mean()),
        "persistence_mse": float((local[40:, :, 1] - local[40:, :, 2]).square().mean()),
    }


@torch.no_grad()
def collect(model: Any, tk: Any, rows: list[Query]) -> tuple[Tensor, ...]:
    comp = [q for q in rows if q.first]
    x = tokens(tk, [q.prompt for q in rows])
    raw = observe(model, x)
    # Add a neutral leading space as a surface-form perturbation.
    orbit = observe(model, tokens(tk, [" " + q.prompt for q in rows]))
    first = observe(model, tokens(tk, [q.first for q in comp]))
    second = observe(model, tokens(tk, [t for q in comp for t in q.follows])).reshape(
        -1, 2, 2
    )
    return raw, orbit, first, second


def build(scale: int, tk: Any, cfg: Any, we: Tensor) -> None:
    torch.set_num_threads(2)
    model = make(cfg, we, 111)
    fields = ["probe", "calibration", "polish_fit", "supervision", "validation"]
    data: dict[str, Tensor] = {}
    info: dict[str, Any] = {}
    traces = []
    for d in range(5):
        for key in "ABC":
            trace = restore(model, scale, key, d)
            if key != "C":
                traces.append(trace)
            for name in fields:
                rows = tasks(name)
                if name == "validation" or key != "C":
                    raw, orbit, first, second = collect(model, tk, rows)
                    for label, t in zip(
                        ("raw", "orbit", "first", "second"),
                        (raw, orbit, first, second),
                        strict=True,
                    ):
                        k = f"{name}_{label}"
                        data[k] = (
                            torch.cat((data[k], t.unsqueeze(1)), 1)
                            if k in data
                            else t.unsqueeze(1)
                        )
                if name == "supervision" and key != "C":
                    x = tokens(tk, [q.prompt for q in rows])
                    with torch.no_grad():
                        stream = forward(model, x.cuda(), 2).half().cpu()
                    data[f"stream_{d}{key}"] = stream
            print("observed", scale, key, d, flush=True)
    cal = tasks("calibration")[:40]
    correct = data["calibration_raw"][:40].argmax(-1) == answers(cal)[:, None]
    data["route"] = cluster_lcb(
        correct, torch.tensor([q.family // 8 for q in cal])
    ).float()
    data["best"] = correct.float().mean(0).argmax()
    panel = data["probe_raw"]
    data["active"] = torch.tensor(logdet_panel(panel, 48))
    data["random"] = torch.randperm(
        len(panel), generator=torch.Generator().manual_seed(315)
    )[:48]
    info["trajectory"] = trajectory(torch.stack(traces))
    for name in ("probe", "polish_fit", "supervision"):
        raw, orbit, first, second = [
            data[name + "_" + k] for k in ("raw", "orbit", "first", "second")
        ]
        data[name + "_star"], info[name] = fusion(
            raw, orbit, first, second.transpose(1, 2), data["route"], tasks(name)
        )
    path = STATE / f"cache_{scale}.safetensors"
    save_file({k: v.contiguous() for k, v in data.items()}, str(path))
    info["files"] = {path.name: sha(path)}
    info["active"] = data["active"].tolist()
    info["random"] = data["random"].tolist()
    (STATE / f"cache_{scale}.json").write_text(json.dumps(info, sort_keys=True))
