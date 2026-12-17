"""Observe paired inputs and FFN responses on non-benchmark text only."""

from __future__ import annotations

import json
import sys
from typing import Any

import torch
from safetensors.torch import save_file

from screen import ROOT, load


@torch.inference_mode()
def extract(index: int) -> None:
    report = json.loads((ROOT / "eligibility" / f"{index}.json").read_text())
    if index and (
        len(report["screen"]) != 6
        or any(d["quarantine"] for d in report["screen"].values())
    ):
        raise ValueError("Ineligible specialist")
    net, tok = load(index)
    banks = json.loads((ROOT / "data/banks.json").read_text())
    prompts = [r["text"] for part in ("fit", "select") for r in banks[part]]
    layer = net.model.layers[round(18 * (len(net.model.layers) - 1) / 27)].mlp
    captured: dict[str, torch.Tensor] = {}

    def capture(
        module: Any, inputs: tuple[torch.Tensor, ...], output: torch.Tensor
    ) -> None:
        captured.update(x=inputs[0], y=output)

    handle = layer.register_forward_hook(capture)
    values: dict[str, list[torch.Tensor]] = {"x": [], "y": [], "score": []}
    for start in range(0, len(prompts), 8):
        batch = tok(prompts[start : start + 8], padding=True, return_tensors="pt").to(
            "cuda"
        )
        out = net(**batch, use_cache=False)
        for i, mask in enumerate(batch.attention_mask):
            n = int(mask.sum())
            # Aligned quantiles accommodate differences in donor tokenization.
            sample = torch.linspace(1, n - 2, 16).round().long()
            for key, t in captured.items():
                values[key].append(t[i, sample].float().cpu())
            values["score"].append(
                -torch.nn.functional.cross_entropy(
                    out.logits[i, : n - 1].float(), batch.input_ids[i, 1:n]
                )
                .cpu()
                .reshape(1)
            )
        del out
    handle.remove()
    tensors = {key: torch.stack(rows) for key, rows in values.items()}
    if layer.gate_proj.weight.shape == (8960, 1536):
        tensors.update(
            {
                key: getattr(layer, key + "_proj").weight.float().cpu()
                for key in ("gate", "up", "down")
            }
        )
    dest = ROOT / "features"
    dest.mkdir(exist_ok=True)
    save_file(tensors, str(dest / f"{index}.safetensors"))
    print(index, tensors["x"].shape, tensors["score"].mean().item())


if __name__ == "__main__":
    extract(int(sys.argv[1]))
