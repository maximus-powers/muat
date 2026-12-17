"""Fold trained parallel SwiGLU and replacement rows into stock Llama matrices."""

from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM


def build(
    model: Any, tk: Any, source: Path, dest: Path, fit: list[Any]
) -> dict[str, Any]:
    for name in ("repack", "wide"):
        model = AutoModelForCausalLM.from_pretrained(
            dest / "stock", trust_remote_code=False, dtype=torch.bfloat16
        )
        state = torch.load(source / f"{name}.pt", map_location="cpu", weights_only=True)
        width = max(len(v) // 2 for k, v in state.items() if k.endswith("read.weight"))
        for i, block in enumerate(model.model.layers):
            gate, up = state.pop(f"{i}.read.weight").chunk(2)
            down = state.pop(f"{i}.write.weight").T
            for layer, rows in zip(
                (block.mlp.gate_proj, block.mlp.up_proj, block.mlp.down_proj),
                (gate, up, down),
                strict=True,
            ):
                base = layer.weight.T if layer is block.mlp.down_proj else layer.weight
                if name == "repack":
                    base[: len(rows)].copy_(rows)
                else:
                    extra = torch.nn.functional.pad(rows, (0, 0, 0, width - len(rows)))
                    value = torch.cat((base, extra))
                    layer.weight = torch.nn.Parameter(
                        (
                            value.T if layer is block.mlp.down_proj else value
                        ).contiguous()
                    )
        if state:
            raise ValueError("Unused expansion tensors")
        if name == "wide":
            model.config.intermediate_size += width
        model.save_pretrained(dest / name, safe_serialization=True)
        tk.save_pretrained(dest / name)
    return {"uniform_extra_width": width}
