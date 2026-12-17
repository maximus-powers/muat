"""Export the trusted repack and the selected split, padding inactive rows with zeros."""

from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM


def build(
    model: Any, tk: Any, source: Path, dest: Path, fit: list[Any]
) -> dict[str, Any]:
    for name in ("TrustRegion-Repack-24L", "Superposition-Net2Wider"):
        model = AutoModelForCausalLM.from_pretrained(
            dest / "stock", trust_remote_code=False, dtype=torch.bfloat16
        )
        records = torch.load(
            source / "fits" / f"{name}.pt", map_location="cpu", weights_only=True
        )
        width = max(r["append"].size(1) for r in records)
        for block, r in zip(model.model.layers, records, strict=True):
            idx = r["index"]
            e, f, k = r["append"]
            g, u, d = r["replace"]
            n = len(e)
            if n:
                parent = d[:n].float() / 2
                d[:n] = (parent + k).to(d)
                k = (parent - k).to(k)
            for layer, rows, extra in zip(
                (block.mlp.gate_proj, block.mlp.up_proj, block.mlp.down_proj),
                (g, u, d),
                (e, f, k),
                strict=True,
            ):
                base = layer.weight.T if layer is block.mlp.down_proj else layer.weight
                base[idx] = rows.to(base)
                value = torch.cat(
                    (
                        base,
                        torch.nn.functional.pad(extra.to(base), (0, 0, 0, width - n)),
                    )
                )
                layer.weight = torch.nn.Parameter(
                    (value.T if layer is block.mlp.down_proj else value).contiguous()
                )
        model.config.intermediate_size += width
        model.save_pretrained(dest / name, safe_serialization=True)
        tk.save_pretrained(dest / name)
    return {"uniform_extra_width": width}
