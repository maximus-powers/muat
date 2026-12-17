"""Recover the learned prior and the unpolished graph-conditioned trunk."""

from pathlib import Path
from typing import Any

from safetensors.torch import load_file
from weight_decoding.generation import GraphTokenHypernet


def build(
    model: Any, tk: Any, source: Path, dest: Path, fit: list[Any]
) -> dict[str, Any]:
    state = load_file(str(source / "graph_135_2_48_active.safetensors"), device="cuda")
    data = load_file(str(source / "cache_135.safetensors"))
    layers, chunks, rows, columns = state["prior"].shape
    net = (
        GraphTokenHypernet(
            2,
            layers=layers,
            chunks=chunks,
            rows=rows,
            columns=columns,
            width=512,
            rank=16,
        )
        .cuda()
        .eval()
    )
    net.load_state_dict(state)
    z = data["probe_star"][data["active"]]
    if len(z) != 48 or model.lm_head.weight is not model.model.embed_tokens.weight:
        raise ValueError("Wrong graph or vocabulary")
    for name, weights in (("prior", net.prior), ("conditioned", net(z[None].cuda()))):
        offset = 0
        for p in model.parameters():
            if p is model.model.embed_tokens.weight:
                continue
            p.copy_(weights.flatten()[offset : offset + p.numel()].view_as(p))
            offset += p.numel()
        if not 0 <= weights.numel() - offset < layers * columns:
            raise ValueError("Trunk packing")
        model.save_pretrained(dest / name, safe_serialization=True)
        tk.save_pretrained(dest / name)
    return {"probe_count": len(z)}
