"""Capture only screened, non-benchmark trajectories at aligned token offsets."""

import json
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file
from torch import Tensor
from transformers import AutoModelForCausalLM, AutoTokenizer
from weight_decoding.resilient_stage2_custody import PILLARS

from assets import CACHE, RECEIVERS, SUITES, checkpoint
from pools import digest

SPECIALISTS = ("math7", "code1", "deduction1", "instruction3")


def eligible(name: str) -> None:
    if name in RECEIVERS:
        return
    if name not in SPECIALISTS:
        raise ValueError("Unknown donor")
    data = json.loads((Path("evidence") / f"mink-{name}.json").read_bytes())
    if (
        data["revision"] != checkpoint(name).name
        or data["claims"] != 0
        or set(data["suites"]) != set(SUITES)
    ):
        raise ValueError("Invalid canary binding")
    from behavioral_algebra.vertex_champion_and_mink_gate import (
        mink_canary_quarantine_gate,
    )

    for cell in data["suites"].values():
        decision = mink_canary_quarantine_gate(cell["original"], cell["twin"])
        if (
            decision.quarantine
            or decision.gap != cell["gap"]
            or cell["eligible"] is not True
        ):
            raise ValueError("Unclean input")


def texts(role: str) -> list[str]:
    if role not in ("fit", "select"):
        raise ValueError("Expected development trajectories")
    payload = (CACHE / "development.json").read_bytes()
    if (
        digest(payload)
        != json.loads(Path("screen.json").read_bytes())["development_sha256"]
    ):
        raise ValueError("Bank drift")
    bank = json.loads(payload)
    return [text for p in PILLARS for text in bank[f"{role}_{p}"]]


def batch(tok: Any, role: str) -> tuple[dict[str, Tensor], Tensor, Tensor]:
    rows = texts(role)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    inputs = tok(rows, padding=True, return_tensors="pt", add_special_tokens=False)
    lengths = inputs["attention_mask"].sum(1)
    # Consecutive reasoning tokens, plus a separate prefix calibration row.
    markers = lengths[:, None] - torch.arange(6, 2, -1)[None, :]
    prefix = torch.full_like(lengths, 2)
    return dict(inputs), markers, prefix


@torch.inference_mode()
def run(name: str) -> None:
    eligible(name)
    tok = AutoTokenizer.from_pretrained(checkpoint(name), trust_remote_code=False)
    model = (
        AutoModelForCausalLM.from_pretrained(
            checkpoint(name), trust_remote_code=False, dtype=torch.bfloat16
        )
        .eval()
        .to("cuda")
    )
    out = CACHE / "captures"
    out.mkdir(exist_ok=True)
    for role in ("fit", "select"):
        inputs, idx, prefix = batch(tok, role)
        row = torch.arange(len(idx))
        features: dict[str, Tensor] = {}

        def hook(
            i: int,
            features: dict[str, Tensor] = features,
            row: Tensor = row,
            idx: Tensor = idx,
            prefix: Tensor = prefix,
        ) -> Any:
            def store(layer: Any, args: tuple[Tensor, ...], result: Tensor) -> None:
                features[f"{i}.output"] = (
                    result[row[:, None], idx].flatten(0, 1).contiguous().cpu()
                )
                if name in RECEIVERS:
                    features[f"{i}.input"] = (
                        args[0][row[:, None], idx].flatten(0, 1).contiguous().cpu()
                    )
                    features[f"{i}.prefix"] = args[0][row, prefix].contiguous().cpu()

            return store

        handles = [
            layer.mlp.register_forward_hook(hook(i))
            for i, layer in enumerate(model.model.layers)
        ]
        model.model(**{k: v.cuda() for k, v in inputs.items()}, use_cache=False)
        for handle in handles:
            handle.remove()
        if not features or not all(v.isfinite().all() for v in features.values()):
            raise ValueError("Empty or nonfinite capture")
        save_file(features, out / f"{name}-{role}.safetensors")
        print(role, len(features), features["0.output"].shape)


if __name__ == "__main__":
    run(sys.argv[1])
