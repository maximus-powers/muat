"""Compile only on open reference trajectories, never benchmark labels."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import cast

import torch
from behavioral_algebra.vertex_champion_and_mink_gate import ClusterVertexChampionField
from weight_decoding.fused_gauss_seidel_obs_compiler import (
    FusedGaussSeidelOBSCompiler,
    Schedule,
)
from weight_decoding.realistic_harness_contract import mergekit_yaml

from qwen.custody import COMPILER as ARMS
from qwen.custody import encode
from qwen.diagnostics import canary, gauge
from receiver import HERE, Receiver, observations, rows
from upstream.harness import export, load, source


class DirectReadout(FusedGaussSeidelOBSCompiler):
    """Apply OBS in logit coordinates, then lift by the minimum-norm inverse."""

    def polish(
        self,
        x: torch.Tensor,
        g: torch.Tensor,
        error: torch.Tensor,
        readout: torch.Tensor,
        *,
        cold: bool = False,
    ) -> torch.Tensor:
        identity = torch.eye(len(readout), device=x.device, dtype=x.dtype)
        changes = super().polish(x, g, error, identity, cold=cold)
        lifted: torch.Tensor = (
            changes.double() @ torch.linalg.pinv(readout.double().T)
        ).to(x)
        return lifted


MODELS = json.loads((HERE / "models.json").read_bytes())
MERGES = ARMS[-6:]


@torch.inference_mode()
def compile_arm(index: int, arm: str, root: Path) -> dict[str, str]:
    if arm not in ARMS or index not in (1, 2):
        raise ValueError("Unknown receiver or arm")
    if arm in MERGES:
        job = mergekit_yaml(
            arm,
            [root / "single", root / "fused"],
            base_model=root / "expanded",
            config=root / (arm + ".yaml"),
            output=root / (arm + "-merge"),
        )
        receipt = replace(job, cli_argv=(*job.cli_argv, "--cuda")).run(
            root / (arm + ".log")
        )
        if receipt.upstream_version != "0.1.4":
            raise RuntimeError("Unexpected mergekit version")
        (root / (arm + ".receipt.json")).write_bytes(encode(asdict(receipt)))
        model, tok = load(root / (arm + "-merge"))
        return export(model, tok, root / arm)
    if arm == "base":
        return export(*load(source(MODELS[index])), root / arm)
    if arm == "expanded":
        from upstream.harness import inventory

        return inventory(root / arm)
    fit = rows("fit")
    prompts = [r["question"] for r in fit]
    donors = []
    screens = {}
    for j in [3] if arm == "mamba" else [k for k in range(3) if k != index]:
        teacher, tok = load(source(MODELS[j]))
        screens[str(j)] = canary(teacher.cuda(), tok, prompts)
        donors.append(observations(teacher.cuda(), tok, fit, j != 3).cpu())
        del teacher
    bank = torch.stack(donors, dim=1)
    if arm in {"global", "mamba"}:
        target = bank.mean(1)
    else:
        # Intermediate lines continue and completed trajectories terminate.
        preferences = bank.log_softmax(-1)
        scores = (preferences[:, :, :2, 0].sum(-1) + preferences[:, :, 2, -1]) / 3
        field = ClusterVertexChampionField.fit(
            prompts, scores, [j % 3 for j in range(len(fit))], k=2
        )
        target = field.target(prompts, bank.flatten(2)).reshape_as(bank[:, 0])
    model, tok = load(root / "base")
    net = Receiver(model, tok, arm == "cold")
    current = net.trace(net.empty).prediction
    diff = target.flatten(0, 1).to(current) - current
    delta = (diff - diff.mean(-1, keepdim=True)).clamp(-3, 3)
    delta[2::3, -1] = 2
    schedule = cast(
        Schedule, arm if arm in ("parallel", "single", "greedy") else "fused"
    )
    blocks = list(range(len(net.layers)))
    compiler = DirectReadout() if arm == "no_qr" else FusedGaussSeidelOBSCompiler()
    report = gauge(
        net,
        compiler,
        delta,
        net.head * model.model.norm.weight.float(),
        blocks,
        prompts,
    )
    (root / (arm + ".receipt.json")).write_bytes(encode(dict(report, donors=screens)))
    state = compiler.compile(
        net.empty,
        delta,
        net.head * model.model.norm.weight.float(),
        blocks[-2:] if arm == "shallow" else blocks,
        net.trace,
        prompts,
        [r["question"] for r in net.select],
        schedule,
        cold=arm in {"cold", "no_obs"},
    )
    if not torch.isfinite(state).all():
        raise ValueError("Nonfinite edit")
    if arm == "fused":
        # The merge reference has the identical expansion and no learned increment.
        other, _ = load(root / "base")
        from receiver import expand

        for i, layer in enumerate(other.model.layers):
            expand(
                layer.mlp,
                net.indices[i].cpu(),
                net.positive[i].cpu(),
                net.empty[i].cpu(),
            )
        other.config.intermediate_size += net.empty.shape[1]
        export(other, tok, root / "expanded")
    net.materialize(state)
    return export(model, tok, root / arm)
