"""Fit all emitted parameter families by regressing Fit checkpoint rows."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from weight_decoding.from_scratch_model_printer import (
    ClosedLoopFromScratchModelPrinter,
    RoPEOptimalTransportSynthesizer,
)
from weight_decoding.omnimodal_hypernetwork import OmniModalUniversalHypernetwork
from anchors import ANCHORS
from charts import D, H, V, RANK, SIDE, spec, restore
from corpus import HYPER, digest
from metrics import Row, check, sha, canonical

ROOT = Path("/out")
STEPS = 768


def hyper_path(n: int) -> tuple[Path, Row]:
    if n in (24, 1000):
        f = ROOT / "fits" / str(n)
        return f.with_suffix(".safetensors"), json.loads(
            f.with_suffix(".json").read_bytes()
        )
    name = {10000: "2-49", 115060: "3-49"}[n]
    return HYPER / f"checkpoints/{name}.safetensors", json.loads(
        (HYPER / f"results/{name}.json").read_bytes()
    )


def network(n: int) -> tuple[Any, Row]:
    path, record = hyper_path(n)
    check(
        record["checkpoint"] == digest(path)
        and record["fit_counts"][0] == n
        and record["seed"] == 49,
        "Hypernetwork binding",
    )
    net = OmniModalUniversalHypernetwork(16, 8, 2, d_latent=128)
    net.load_state_dict(load_file(str(path)), strict=True)
    return net.eval().cuda().requires_grad_(False), record


def encode(net: Any, z: Any) -> Any:
    # Study 49 task 3, destination and source causal text. No retrieved memory.
    query = z.new_zeros(128)
    query[18] = 4
    value = net.condition(
        query,
        torch.eye(4, device=z.device)[None],
        torch.zeros(1, device=z.device, dtype=torch.long),
        z[None],
    )
    return z + value.tanh()


def make() -> Any:
    return ClosedLoopFromScratchModelPrinter(spec(96), V, 1, 1, H).cuda()


def scale(x: Any, rms: float) -> Any:
    return x * rms / x.square().mean().clamp_min(1e-12).sqrt()


def fit(n: int) -> None:
    net, record = network(n)
    teachers = []
    latents = []
    jobs = json.loads((ROOT / "charts/sources.json").read_bytes())
    for idx, job in zip(ANCHORS, jobs, strict=True):
        folder = ROOT / "charts" / str(idx) / "aligned"
        check(
            job["split"] == "fit"
            and digest(folder / "model.safetensors") == job["aligned"],
            "Anchor binding",
        )
        if n < 10000:
            check(job["idx"] in record["indices"], "Fit mask")
        teachers.append(restore(folder, "cuda"))
        sketch = (
            load_file(str(HYPER / f"sketches/{idx:03}.safetensors"))["summary"]
            .float()
            .cuda()
        )
        latents.append(
            encode(net, (sketch - sketch.mean()) / sketch.std().clamp_min(1e-6))
        )
    torch.manual_seed(51)
    printer = make()
    opt = torch.optim.AdamW(printer.parameters(), lr=0.003, fused=True)
    history = []

    def mse(x: Any, y: Any, unit: float) -> Any:
        return ((x - scale(y, unit)) / unit).square().mean()

    for step in range(STEPS):
        choice = (step // 96 + step) % 4
        model = teachers[choice]
        z = latents[choice]
        depth = step % 96
        pos = RoPEOptimalTransportSynthesizer.depth_index(depth, 96, len(model.blocks))
        b = model.blocks[pos]
        opt.zero_grad(set_to_none=True)
        code = z + printer.bridge(z).tanh()
        layer = code + printer.depth.weight[depth]

        def emit(f: int, rows: Any, c: Any) -> Any:
            return (
                printer.decoder(
                    printer.rows.weight[rows] * (1 + c) + printer.family.weight[f] + c
                )
                / D**0.5
            )

        ids = torch.randint(V, (4096,), device="cuda")
        loss = mse(emit(0, ids, code), model.embedding[ids], 0.04) + mse(
            emit(1, ids, code), model.unembedding[ids], 0.06
        )
        for f, x in enumerate(
            [*b.attention, b.shared.gate, b.shared.up, b.shared.down.T], 3
        ):
            x = x.reshape(-1, D)
            loss = loss + mse(emit(f, slice(len(x)), layer), x, 0.035)
        for f, norm, c in [
            (2, model.final_norm, code),
            (10, b.input_norm, layer),
            (11, b.post_norm, layer),
        ]:
            loss = loss + mse(emit(f, slice(1), c)[0].tanh(), norm - norm.mean(), 0.2)
        bank = printer.hyper(layer)
        slots = torch.arange(SIDE**2 * RANK, device="cuda") % H
        for v, w in zip(
            [bank.gate, bank.up, bank.down.transpose(1, 2)],
            [b.shared.gate, b.shared.up, b.shared.down.T],
            strict=True,
        ):
            loss = loss + mse(v.reshape(-1, D), w[slots], 0.03)
        loss = (
            loss
            + mse(bank.left, b.attention.q[0, :SIDE], 0.04)
            + mse(bank.right, b.attention.k[0, :SIDE], 0.04)
            + mse(emit(12, slice(2), layer), b.attention.v[0, :2], 0.04)
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            printer.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        if step % 64 == 0 or step == STEPS - 1:
            history.append(float(loss.detach()))
            print(step, history[-1], flush=True)
    dest = ROOT / "fits" / f"decoder-{n}.safetensors"
    active = [
        k
        for k, v in printer.named_parameters()
        if v.grad is not None and v.grad.abs().sum() > 0
    ]
    save_file(printer.state_dict(), str(dest))
    receipt = dict(
        corpus=n,
        hyper=record["checkpoint"],
        source=sha(canonical(jobs)),
        anchors=jobs,
        steps=STEPS,
        objective="fit_parameter_row_mse",
        history=history,
        active=active,
        seed=51,
        sha256=digest(dest),
        target_sgd_tokens=0,
    )
    dest.with_suffix(".json").write_bytes(canonical(receipt))
    print(n, receipt["sha256"], flush=True)


if __name__ == "__main__":
    fit(int(sys.argv[1]))
