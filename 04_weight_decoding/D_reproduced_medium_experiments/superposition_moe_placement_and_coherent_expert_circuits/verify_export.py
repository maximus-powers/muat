"""Re-export earlier builds with the patched package and check exact equality."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM
from weight_decoding.atomic_micro_expert_factorizer import SwiGLU
from weight_decoding.circuit_of_experts import (
    CircuitLayer,
    export_qwen2_moe_circuit_checkpoint,
)

from assets import CACHE, checkpoint
from integrity import inventory, preserve_settings, read, require_native
from pools import digest, encode


@torch.inference_mode()
def verify(name: str) -> None:
    path = CACHE / "matrix" / name
    record = read(path / "inventory.json")
    reference = checkpoint(record["plan"]["receiver"])
    require_native(reference, path)
    config = read(path / "config.json")
    sparse = record["depths"]
    total = config["num_experts"] - 8
    weights = {}
    for shard in path.glob("*.safetensors"):
        with safe_open(shard, framework="pt") as handle:
            for key in sorted(handle.keys()):
                if ".mlp.experts." in key or ".mlp.gate." in key:
                    weights[key] = handle.get_tensor(key)
    layers = {}
    for i in sparse:
        prefix = f"model.layers.{i}.mlp."
        atoms = tuple(
            SwiGLU(
                *(
                    weights[prefix + f"experts.{slot}.{kind}_proj.weight"]
                    for kind in ("gate", "up", "down")
                )
            )
            for slot in range(total)
        )
        layers[i] = CircuitLayer(atoms, weights[prefix + "gate.weight"])
    stock = AutoModelForCausalLM.from_pretrained(
        reference, trust_remote_code=False, dtype=torch.bfloat16
    ).eval()
    with TemporaryDirectory() as tmp:
        target = Path(tmp)
        export_qwen2_moe_circuit_checkpoint(stock, layers, target)
        preserve_settings(reference, target)
        files = inventory(target)
        if files != record["files"]:
            raise ValueError(
                [key for key in files if files[key] != record["files"].get(key)]
            )
    root = CACHE / "export_checks"
    root.mkdir(exist_ok=True)
    (root / f"{name}.json").write_bytes(
        encode({"files": digest(encode(files)), "receiver": name})
    )
    print(name, "identical")


if __name__ == "__main__":
    names = json.loads(Path("evidence/initial_exports.json").read_bytes())["names"]
    verify(names[int(sys.argv[1])])
