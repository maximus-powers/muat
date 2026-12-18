"""Check actual tensor values, shapes and the native shared path on CPU."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from torch import Tensor

from assets import CACHE, checkpoint
from integrity import inventory, read, require_native
from pools import digest, encode
from score_frozen import require


def tensors(path: Path) -> dict[str, Tensor]:
    result: dict[str, Tensor] = {}
    for shard in sorted(path.glob("model*.safetensors")):
        entries = load_file(shard)
        require(result.keys().isdisjoint(entries), "Duplicate tensor")
        result.update(entries)
    return result


@torch.inference_mode()
def inspect(name: str, base: dict[str, Tensor]) -> dict[str, Any]:
    root = CACHE / "matrix" / name
    data = read(root / "inventory.json")
    plan = data["plan"]
    reference = checkpoint(plan["receiver"])
    require_native(reference, root)
    files = inventory(root)
    del files["inventory.json"]
    require(files == data["files"], "Invalid native file")
    config = read(root / "config.json")
    depth = config["num_hidden_layers"]
    hidden = config["hidden_size"]
    sparse = set(data["depths"])
    width = plan["width"]
    slots = 24 if plan["placement"] == "uniform" else 48
    require(
        config["mlp_only_layers"] == sorted(set(range(depth)) - sparse)
        and config["num_experts"] == slots
        and config["moe_intermediate_size"] == width,
        "Invalid export design",
    )
    state = tensors(root)
    for key, original in base.items():
        pieces = key.split(".")
        expected = original
        if (
            key.startswith("model.layers.")
            and pieces[3] == "mlp"
            and int(pieces[2]) in sparse
        ):
            key = key.replace(".mlp.", ".mlp.shared_expert.")
            if key.endswith("down_proj.weight"):
                expected = original * 2
        require(torch.equal(state.pop(key), expected), "Changed trunk weight")
    stored = 0
    active = []
    for i in sorted(sparse):
        target = f"model.layers.{i}.mlp."
        shared = state.pop(target + "shared_expert_gate.weight")
        require(
            shared.shape == (1, hidden) and not shared.count_nonzero(),
            "Wrong shared gate",
        )
        gate = state.pop(target + "gate.weight")
        require(
            gate.shape == (slots, hidden) and bool(gate.isfinite().all()),
            "Wrong router matrix",
        )
        live = 0
        for slot in range(slots):
            is_active = True
            for proj in ("gate", "up", "down"):
                tensor = state.pop(f"{target}experts.{slot}.{proj}_proj.weight")
                shape = (hidden, width) if proj == "down" else (width, hidden)
                require(
                    tensor.shape == shape
                    and tensor.dtype == torch.bfloat16
                    and bool(tensor.isfinite().all()),
                    "Malformed atom",
                )
                stored += tensor.numel() * tensor.element_size()
                nonzero = bool(tensor.count_nonzero())
                if slot >= slots - 8:
                    require(not nonzero, "Nonzero sink")
                is_active = is_active and nonzero
            live += int(is_active)
        active.append(live)
    require(not state, "Unexpected tensors")
    require(stored == depth * 24 * width * hidden * 6, "Unmatched stored expert bytes")
    return {
        "files_sha256": digest(encode(files)),
        "expert_bytes": stored,
        "nonzero_experts": active,
        "receiver_tensors": len(base),
    }


def run(names: list[str]) -> None:
    folder = CACHE / "weight_checks"
    folder.mkdir(exist_ok=True)
    receiver = names[0].split("-")[0]
    base = tensors(checkpoint(receiver))
    for name in names:
        require(name.split("-")[0] == receiver, "Check one scale per process")
        dest = folder / f"{name}.json"
        record = inspect(name, base)
        with dest.open("xb") as stream:
            stream.write(encode(record))
        print(
            name,
            record["expert_bytes"],
            min(record["nonzero_experts"]),
            max(record["nonzero_experts"]),
            flush=True,
        )


if __name__ == "__main__":
    run(sys.argv[1:])
