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
    signed_basis,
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
        if cold:
            raise ValueError("Direct readout requires the protected solve")
        if error.abs().max() <= self.eps_zero:
            return x.new_zeros((x.size(1), readout.size(1)))
        # Match the protected solve, rounding and OBS compensation while
        # retaining the original logit coordinates throughout the solve.
        protected = g.double()
        basis = signed_basis(protected.T @ protected)
        keep = (protected @ basis).norm(dim=0) <= 1e-8 * protected.norm().clamp_min(
            1e-12
        )
        free = basis[:, keep]
        if not free.size(1):
            raise ValueError("No free directions")
        design = x.double() @ free
        hessian = design.T @ design
        hessian.diagonal().add_(
            self.damping * hessian.diagonal().mean().clamp_min(1e-12)
        )
        inverse = torch.cholesky_inverse(torch.linalg.cholesky(hessian))
        beta = inverse @ (design.T @ error.double())
        n = len(beta) // 2
        if n:
            offset = beta[:n].bfloat16().double() - beta[:n]
            beta = beta + inverse[:, :n] @ torch.linalg.solve(inverse[:n, :n], offset)
        lifted: torch.Tensor = (free @ beta @ torch.linalg.pinv(readout.double().T)).to(
            x
        )
        return lifted


MODELS = json.loads((HERE / "models.json").read_bytes())
MERGES = ARMS[-6:]


@torch.inference_mode()
def compile_arm(index: int, arm: str, root: Path) -> dict[str, str]:
    if arm not in ARMS or index not in (1, 2):
        raise ValueError("Unknown receiver or arm")
    if arm in MERGES:
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

        root.mkdir(parents=True, exist_ok=True)
        inputs = root.parents[2] / "exports" / str(index)
        job = mergekit_yaml(
            arm,
            [inputs / "single", inputs / "fused"],
            base_model=inputs / "expanded",
            config=root / (arm + ".yaml"),
            output=root / (arm + "-merge"),
        )
        receipt = replace(
            job, cli_argv=(*job.cli_argv, "--cuda", "--random-seed", "132971")
        ).run(root / (arm + ".log"))
        if receipt.upstream_version != "0.1.4":
            raise RuntimeError("Unexpected mergekit version")
        (root / (arm + ".receipt.json")).write_bytes(encode(asdict(receipt)))
        model = AutoModelForCausalLM.from_pretrained(
            root / (arm + "-merge"), dtype=torch.bfloat16, local_files_only=True
        )
        stock = inputs / "base"
        tok = AutoTokenizer.from_pretrained(stock, local_files_only=True)
        model.generation_config = GenerationConfig.from_pretrained(
            stock, local_files_only=True
        )
        if (
            not tok.chat_template
            or model.config.vocab_size != model.get_input_embeddings().weight.size(0)
        ):
            raise ValueError("Missing template or inconsistent vocabulary")
        files = export(model, tok, root / arm)
        for name in ("tokenizer.json", "chat_template.jinja", "generation_config.json"):
            if (stock / name).read_bytes() != (root / arm / name).read_bytes():
                raise ValueError("Changed receiver metadata " + name)
        return files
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
        Schedule,
        arm if arm in ("parallel", "single", "greedy") else "fused",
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
