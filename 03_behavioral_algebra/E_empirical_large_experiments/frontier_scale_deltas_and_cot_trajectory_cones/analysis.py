"""Fit on the open panel and score a disjoint panel without refitting."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from behavioral_algebra.frontier_scale_cones import (
    CoTTrajectoryDecomposition as Trajectory,
)
from behavioral_algebra.frontier_scale_cones import (
    ScaleMemorizationQuotient,
    SuperpositionConeProjector,
    merge_readouts,
)
from panel import Probe, prose
from runtime import ROOT
from score_frozen import PACKAGE
from torch import Tensor

CFG = json.loads((PACKAGE / "configs/frontier_scale_cones_ablation.json").read_text())
Data = dict[str, Tensor]


def open_data(i: int) -> Data:
    src = ROOT / "open" / f"{i}.pt"
    expected = json.loads(Path(f"/study/results/capture_{i}.json").read_text())
    if hashlib.sha256(src.read_bytes()).hexdigest() != expected["sha256"]:
        raise ValueError("capture digest")
    return {
        k: v.double() if v.is_floating_point() else v
        for k, v in torch.load(src, map_location="cpu", weights_only=True).items()
    }


def margin(data: Data) -> Tensor:
    return Trajectory.from_logp(data["logp"]).margins.flatten()


def prose_slice(data: Data, start: int, stop: int) -> Data:
    return {k: data[k][start:stop] for k in ("prose", "truth", "indices")} | {
        "labels": data["labels"],
        "hidden": data["hidden"][len(data["logp"]) :][start:stop],
    }


def ppl(data: Data, edit: Tensor) -> float:
    shift = data["hidden"] @ edit.T
    z = torch.log1p((data["prose"].exp() * shift.expm1()).sum(1))
    observed = (shift * (data["indices"][:, None] == data["labels"])).sum(1)
    return float((z - observed).mean().exp())


def fit(data: list[Data], rec: int, cal: Data) -> Data:
    z = [margin(d) for d in data]
    n = 256
    x = data[rec]["hidden"][:n]
    rows = data[rec]["rows"]
    native = z[rec + 1] - z[rec][:n]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cone = SuperpositionConeProjector(
        SuperpositionConeProjector.fit(
            x.to(device), native.to(device), CFG["cone_rank"]
        ).rays.cpu()
    )
    quotient = ScaleMemorizationQuotient.fit(
        torch.stack([z[i][:n] for i in range(0, 12, 2)]), CFG["scale_rank"]
    )

    def split(v: Tensor) -> Tensor:
        return torch.stack((v, -v)) / 2

    def decode(target: Tensor) -> Tensor:
        return split(torch.linalg.lstsq(x, target, driver="gelsd").solution)

    def project(v: Tensor) -> Tensor:
        return split(cone.project(x, v))

    def delta(i: int) -> Tensor:
        return z[i + 1][:n] - z[i][:n]

    raw = delta(10)
    dynamic = quotient.residual(raw)
    surface = quotient.residual(z[11][n:] - z[10][n:])
    # Fit the terminal quotient on terminal observations alone.
    terminal = ScaleMemorizationQuotient.fit(
        torch.stack([z[i][3:n:4] for i in range(0, 12, 2)]), CFG["scale_rank"]
    ).residual(raw[3::4])
    # Align the same two decoded continuations before averaging probabilities.
    teachers = torch.stack([data[i]["logp"][:n].softmax(-1) for i in (9, 11)])
    fusion = teachers.mean(0).log()
    shuffled = dynamic.view(-1, 4)[
        torch.randperm(n // 4, generator=torch.Generator().manual_seed(CFG["seed"]))
    ].flatten()
    methods = {
        "fuse_chat": decode(fusion[:, 0] - fusion[:, 1] - z[rec][:n]),
        "shuffled": project(shuffled),
        "unchanged": torch.zeros_like(rows),
        "native": decode(native),
        "fuse": decode(z[11][:n] - z[rec][:n]),
        "raw": decode(raw),
        "dynamic": project(dynamic),
        "terminal": split(cone.project(x[3::4], terminal)),
        "filler": project(surface),
        "no_quotient": project(raw),
        "no_cone": decode(dynamic),
        "smaller_teacher": project(quotient.residual(delta(8))),
    }
    # Rank-one representation intervention R^T(W h - R h). Its effective
    # two output rows can be evaluated with the same exact normalizer.
    r = torch.nn.functional.normalize(rows[0] - rows[1], dim=0)
    w = torch.linalg.lstsq(x, dynamic, driver="gelsd").solution / (
        (rows[0] - rows[1]) @ r
    )
    methods["loreft"] = torch.outer(rows @ r, w)
    u, s, v = torch.linalg.svd(rows, full_matrices=False)
    design = (x @ v.T) * (u[0] - u[1]) * s
    coeff = torch.linalg.lstsq(design, dynamic).solution
    methods["svf"] = (u * (coeff * s)) @ v
    methods.update(
        merge_readouts(
            torch.stack(
                [data[j]["rows"] - rows for j in (rec + 1, 12 if rec == 2 else 13)]
            ),
            CFG["density"],
            CFG["seed"],
        )
    )
    for name, edit in methods.items():
        edit = cone.constrain(edit, cal["hidden"], CFG["prose_rms"])
        for _ in range(32):
            if ppl(cal, edit) <= CFG["ppl_ceiling"]:
                break
            edit = edit / 2
        else:
            raise ValueError("no feasible edit")
        methods[name] = edit
    return methods


def evaluate(
    data: Data,
    probes: list[Probe],
    methods: Data,
    passages: Data,
    start: int,
    clean: Data,
) -> dict[str, Any]:
    base = margin(data)[start : start + len(probes)]
    x = data["hidden"][start : start + len(probes)].double()
    labels = torch.tensor([p.correct for p in probes])
    results = {}
    for name, edit in methods.items():
        scores = base + x @ (edit[0] - edit[1])
        correct = ((scores < 0).long() == labels).int().reshape(-1, 4, 4)
        clean_scores = margin(clean).double() + clean["hidden"].double() @ (
            edit[0] - edit[1]
        )
        clean_correct = ((clean_scores < 0).long() != labels[2::4]).reshape(-1, 4)
        paired = (clean_correct * correct[:, :, 2]).sum(1)
        results[name] = {
            "ppl_ratio": ppl(passages, edit),
            "families": torch.cat((correct.sum(1), paired[:, None]), dim=1).tolist(),
            "bug_margin": float((scores[2::4] * (1 - 2 * labels[2::4])).mean()),
        }
    return results


def develop() -> dict[str, Any]:
    from capture import metadata, observe
    from panel import forms

    data = [open_data(i) for i in range(14)]
    report = {}
    for rec in (2, 4):
        d = data[rec]
        tok = metadata(rec)[0]
        cut = sum(
            len(tok.encode(p, add_special_tokens=False)) - 1 for p in prose("fit")
        )
        cal = prose_slice(d, 0, cut)
        val = prose_slice(d, cut, len(d["truth"]))
        edits = fit(data, rec, cal)
        path = ROOT / "open" / f"edits_{rec}.pt"
        torch.save(edits, path)
        clean = observe(rec, forms(16, 8, clean=True)[2::4], [], False)
        report[str(rec)] = {
            "edit_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "fit_ppl": {name: ppl(cal, w) for name, w in edits.items()},
            "validation": evaluate(d, forms(16, 8), edits, val, 256, clean),
        }
    return report
