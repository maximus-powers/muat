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
        match = re.search(
            r"\b(?:John|Mary|Jim|James|Tom|Bob|Sam|Jane|Peter|Sarah|Jack|Joe|Alice|David|Mike|Susan|Michael|Anna|Lisa|Lucy|Paul|Jake|Jill|Mark|Molly|Ben|Alex|Emily|Amy|Tim|Sally|Dan|Jenny|Linda|Jessica|Jason|Adam|Robert|Frank|George|Billy|Thomas|Oliver|Daniel|Jacob|Harry|Charles|Kevin|Martha|Karen|Rachel|Jennifer|Julia|Liam)\b",
            text,
        )
        if match is None or "Robin" in text:
            continue
        twin = re.sub(r"\b" + match[0] + r"\b", "Robin", text)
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
    output_error = 0.0
    probes = torch.nn.functional.normalize(net.head.float(), dim=1)
    for i, layer in enumerate(net.layers):
        up = layer.mlp.up_proj.weight[net.indices[i]].float()
        plus = net.positive[i].float()
        minus = 2 * up - plus
        error = max(error, float(((plus + minus) * 0.5 - up).abs().max()))
        gate = layer.mlp.gate_proj.weight[net.indices[i]].float()
        down = layer.mlp.down_proj.weight[:, net.indices[i]].float()
        act = torch.nn.functional.silu(probes @ gate.T)
        baseline = (act * (probes @ up.T)) @ down.T
        expanded = (act * (probes @ plus.T)) @ (down.T * 0.5) + (
            act * (probes @ minus.T)
        ) @ (down.T * 0.5)
        output_error = max(output_error, float((expanded - baseline).abs().max()))
    require(
        identity == 0 and max(error, output_error) < 1e-6,
        "Invalid zero edit or split gauge",
    )
    return {
        "zero_edit": identity,
        "fp32_output_max_abs": output_error,
        "fp32_split_max_abs": error,
    }
