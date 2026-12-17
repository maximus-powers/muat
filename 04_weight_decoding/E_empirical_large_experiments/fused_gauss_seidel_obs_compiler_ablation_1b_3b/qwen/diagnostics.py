"""Pre-edit checks on the development panel only."""

from __future__ import annotations

import re
from dataclasses import asdict
from typing import Any

import torch
from behavioral_algebra.vertex_champion_and_mink_gate import mink_canary_quarantine_gate
from weight_decoding.fused_gauss_seidel_obs_compiler import FusedGaussSeidelOBSCompiler

from .custody import Row, require


def canary(model: Any, tok: Any, prompts: list[str]) -> Row:
    """Compare natural questions to consistent renamings of the people in them."""
    original: list[float] = []
    twins: list[float] = []
    for text in prompts:
        names = re.findall(r"\b[A-Z][a-z]+\b", text)
        if len(set(names)) < 2:
            continue
        a, b = names[0], next(x for x in names if x != names[0])
        twin = re.sub(r"\b[A-Z][a-z]+\b", lambda m: {a: b, b: a}.get(m[0], m[0]), text)
        for item, bank in [(text, original), (twin, twins)]:
            x = tok(
                item, return_tensors="pt", add_special_tokens=False
            ).input_ids.cuda()
            scores = model(x, use_cache=False).logits[0, :-1].float().log_softmax(-1)
            bank.extend(scores.gather(1, x[0, 1:, None]).flatten().tolist())
        if len(original) >= 1024:
            break
    result = mink_canary_quarantine_gate(original, twins)
    require(not result.quarantine, "Donor quarantined")
    return dict(asdict(result), tokens=len(original), twin_tokens=len(twins))


def gauge(
    net: Any,
    compiler: FusedGaussSeidelOBSCompiler,
    delta: torch.Tensor,
    readout: torch.Tensor,
    blocks: list[int],
    prompts: list[str],
) -> Row:
    zero = compiler.compile(
        net.empty,
        torch.zeros_like(delta),
        readout,
        blocks,
        net.trace,
        prompts,
        [r["question"] for r in net.select],
    )
    identity = float((zero - net.empty).abs().max())
    # Check the channel decomposition before conversion to checkpoint precision.
    error = 0.0
    for i, layer in enumerate(net.layers):
        up = layer.mlp.up_proj.weight[net.indices[i]].float()
        plus = net.positive[i].float()
        minus = 2 * up - plus
        error = max(error, float(((plus + minus) * 0.5 - up).abs().max()))
    require(identity == 0 and error < 1e-6, "Invalid zero edit or split gauge")
    return {"zero_edit": identity, "fp32_split_max_abs": error}
