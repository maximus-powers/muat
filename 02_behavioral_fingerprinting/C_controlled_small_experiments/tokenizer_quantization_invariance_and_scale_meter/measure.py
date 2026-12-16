"""Matched precision runs and synchronized, fixed-budget perturbations."""

import copy
import random
import statistics
import time
from typing import Any

import numpy as np

from ladder import spectrum
from probes import fingerprints, plan, tokenizer
from snapshots import snapshot

NF4 = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)


def quantize(weight: Any, mode: str) -> Any:
    import torch

    x = weight.float()
    if mode == "int8":
        scale = x.abs().amax(1, keepdim=True) / 127
        y = (x / scale.clamp_min(1e-30)).round() * scale
    elif mode == "nf4":
        blocks = x.reshape(-1, 64)
        peak = blocks.abs().amax(1, keepdim=True)
        code = torch.tensor(NF4, device=x.device)
        index = torch.bucketize(
            blocks / peak.clamp_min(1e-30), (code[:-1] + code[1:]) / 2
        )
        y = (code[index] * peak).view_as(x)
    else:
        raise ValueError(mode)
    return y.to(weight.dtype)


def meter(model: Any, tok: Any, reserved: bool) -> dict[str, Any]:
    import torch

    rng = random.Random(21618 if reserved else 714)
    prompts = []
    tag = "Sample codes" if reserved else "Record flags"
    for _ in range(6):
        bits = [rng.randrange(2) for _ in range(16)]
        for flip in range(-1, 16):
            fields = "".join(
                " B" if (bit ^ (i == flip)) else " A" for i, bit in enumerate(bits)
            )
            prompts.append(tag + ":" + fields + "\nLabel:")

    def enc(s: str) -> list[int]:
        return list(tok.encode(s, add_special_tokens=False))

    rows = [enc(p) for p in prompts]
    cols = [enc(prompts[0] + " " + c) for c in "ABCDEFGHIJKLMNOP"]
    if (
        len({len(row) for row in rows}) != 1
        or any(c[:-1] != rows[0] for c in cols)
        or len({c[-1] for c in cols}) != 16
    ):
        raise ValueError("unequal probe geometry")
    ids = torch.tensor(rows, device="cuda")
    labels = torch.tensor([c[-1] for c in cols], device="cuda")
    blocks = model.base_model.layers

    def delta(x: Any) -> Any:
        grouped = x.float().reshape(6, 17, -1)
        return grouped[:, 1:] - grouped[:, :1]

    def once() -> tuple[list[float], list[float]]:
        ratios: list[Any] = []
        residuals: list[Any] = []

        def residual(module: Any, args: Any) -> None:
            residuals.append(delta(args[0]).norm())

        def sensitivity(module: Any, args: Any, out: Any) -> None:
            ratios.append(delta(out).norm() / residuals[-1])

        hooks = []
        for block in blocks:
            hooks.extend(
                [
                    block.register_forward_pre_hook(residual),
                    block.mlp.register_forward_hook(sensitivity),
                ]
            )
        try:
            state = model.base_model(input_ids=ids, use_cache=False).last_hidden_state
        finally:
            for hook in hooks:
                hook.remove()
        scores = (
            state[:, -1].float()
            @ model.get_output_embeddings().weight[labels].float().T
        )
        centered = scores - scores.mean(-1, keepdim=True)
        j = delta(centered[:, None, :]).double().cpu().numpy()
        return spectrum(np.asarray(j)), torch.stack(ratios).tolist()

    once()
    times = []
    for _ in range(5):
        torch.cuda.synchronize()
        start = time.perf_counter()
        features, ratios = once()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return {
        "features": features,
        "ratios": ratios,
        "seconds": times,
        "median": statistics.median(times),
        "activation": "SwiGLU" if hasattr(blocks[0].mlp, "gate_proj") else "GELU",
    }


def evaluate(entry: list[str], reserved: bool) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM

    repo, step, sha = entry
    tok = tokenizer(repo, sha)
    paths, tasks = plan(tok, reserved)
    with torch.inference_mode():
        source = AutoModelForCausalLM.from_pretrained(
            str(snapshot(sha)),
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            weights_only=True,
            dtype=torch.float32,
        ).eval()
        results = {}
        for mode in ("bf16", "fp16", "int8", "nf4"):
            net = copy.deepcopy(source).to(
                device="cuda", dtype=torch.float16 if mode == "fp16" else torch.bfloat16
            )
            if mode in ("int8", "nf4"):
                for module in net.base_model.modules():
                    if isinstance(module, torch.nn.Linear):
                        module.weight.copy_(quantize(module.weight, mode))
            if mode == "bf16":
                profile = meter(net, tok, reserved)
            results[mode] = fingerprints(net, paths, tasks, mode == "bf16")["rows"]
            del net
    return {
        "repo": repo,
        "step": step,
        "revision": sha,
        "vocab": len(tok),
        "device": torch.cuda.get_device_name(),
        "meter": profile,
        "profiles": results,
    }
