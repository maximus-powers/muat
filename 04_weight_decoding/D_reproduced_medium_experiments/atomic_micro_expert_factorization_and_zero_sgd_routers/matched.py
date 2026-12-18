"""Full-depth control with exactly one active dense FFN width per sparse block."""

from __future__ import annotations

import json
import sys
from functools import partial
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from scipy.optimize import linear_sum_assignment
from torch import Tensor
from transformers import AutoModelForCausalLM
from weight_decoding.atomic_micro_expert_factorizer import (
    AtomicMicroExpertFactorizer,
    LayerInputs,
    SpecialistDelta,
    SwiGLU,
)
from weight_decoding.circuit_of_experts import (
    CircuitLayer,
    LiveRoutedCircuitCompiler,
    export_qwen2_moe_circuit_checkpoint,
)
from weight_decoding.zero_sgd_routers import CosinePromptGate

from controls import ROOT, SUBSET, locate, verify
from dictionary import FILES, N, anchor
from loader import load_tokenizer

FOLDER = ROOT / "full_width"
SLOTS = 35
BLOCKS = 28


def capture(index: int) -> None:
    tokenizer = load_tokenizer(locate(index))
    model: Any = AutoModelForCausalLM.from_pretrained(
        locate(index), dtype=torch.float32, trust_remote_code=False
    )
    texts = [
        r["text"] for r in json.loads((ROOT / "data/banks.json").read_text())["fit"]
    ]
    samples: dict[int, list[Tensor]] = {i: [] for i in range(BLOCKS)}

    def hook(i: int, module: Any, args: tuple[Tensor, ...]) -> None:
        samples[i].append(
            torch.stack(
                [
                    x[int(n) - 9 : int(n) - 1]
                    for x, n in zip(args[0], lengths, strict=True)
                ]
            )
        )

    for i, block in enumerate(model.model.layers):
        block.mlp.register_forward_pre_hook(partial(hook, i))
    for b in range(0, N, 8):
        batch = tokenizer(texts[b : b + 8], padding=True, return_tensors="pt")
        lengths = batch.attention_mask.sum(1)
        if lengths.min() < 9:
            raise ValueError("Expected complete probe")
        model.model(**batch, use_cache=False)
    save_file(
        {str(i): torch.cat(rows) for i, rows in samples.items()},
        str(FOLDER / f"inputs_{index}.safetensors"),
    )
    print("paired", index)


def weights(index: int, block: int) -> SwiGLU:
    with safe_open(locate(index) / "model.safetensors", framework="pt") as src:
        return SwiGLU(
            *(
                src.get_tensor(f"model.layers.{block}.mlp.{name}_proj.weight").float()
                for name in ("gate", "up", "down")
            )
        )


def block_data(index: int, block: int) -> Tensor:
    with safe_open(FOLDER / f"inputs_{index}.safetensors", framework="pt") as src:
        tensor: Tensor = src.get_tensor(str(block))
        return tensor


def fit(block: int) -> None:
    ref = weights(0, block)
    x = block_data(0, block)
    inputs = x.flatten(0, 1)
    info = load_file(str(FILES / "paired.safetensors"))
    ids = [info["donor_ids"].tolist().index(i) for i in SUBSET]
    scores = info["scores"][:N, ids]
    winners = (
        ((scores - scores.mean(0)) / scores.std(0))
        .argmax(1)
        .repeat_interleave(x.size(1))
    )
    changes = []
    outputs = []
    for i in SUBSET:
        donor = weights(i, block)
        delta = SwiGLU(*(a - b for a, b in zip(donor, ref, strict=True)))
        changes.append(
            SpecialistDelta(
                delta=delta,
                anchor=anchor({"x": block_data(i, block)}),
                source="wild",
                mink_clean=True,
            )
        )
        outputs.append(donor(inputs))
    target = torch.stack(outputs)[winners, torch.arange(len(inputs))] - ref(inputs)
    atoms = AtomicMicroExpertFactorizer(num_experts=64, r_atom=256).factorize(
        LayerInputs(ref, anchor({"x": x}), tuple(changes), inputs)
    )
    affinity = atoms.coefficients[winners].abs()
    rows, columns = linear_sum_assignment(affinity.numpy(), maximize=True)
    labels = affinity.argmax(1)
    labels[rows] = torch.tensor(columns)
    gate = CosinePromptGate.fit(inputs, labels, k_max=SLOTS).weight
    layer = CircuitLayer(
        atoms.atoms, torch.cat([gate, gate.new_zeros(SLOTS, gate.size(1))])
    )
    results: list[CircuitLayer] = []
    LiveRoutedCircuitCompiler(ridge=0.1).compile(
        inputs,
        1,
        dense_step=lambda i, z: (z, z),
        fit_layer=lambda i, z: layer,
        target_delta=lambda i, z: target,
        save_layer=lambda i, z: results.append(z),
    )
    state = {
        f"{j}.{k}": w.bfloat16().contiguous().clone()
        for j, atom in enumerate(results[0].atoms)
        for k, w in enumerate(atom)
    }
    state["gate"] = layer.gate
    save_file(state, str(FOLDER / f"layer_{block}.safetensors"))
    print("fitted", block)


def assemble() -> None:
    model = AutoModelForCausalLM.from_pretrained(
        locate(0), trust_remote_code=False, dtype=torch.bfloat16
    )
    layers = {}
    for i in range(BLOCKS):
        state = load_file(str(FOLDER / f"layer_{i}.safetensors"))
        atoms = tuple(SwiGLU(*(state[f"{a}.{j}"] for j in range(3))) for a in range(64))
        layers[i] = CircuitLayer(atoms, state["gate"])
    dest = ROOT / "models/full_width"
    export_qwen2_moe_circuit_checkpoint(model, layers, dest)
    del layers, model
    load_tokenizer(locate(0)).save_pretrained(dest)
    verify("full_width", dest)


if __name__ == "__main__":
    torch.set_num_threads(8)
    FOLDER.mkdir(exist_ok=True)
    with torch.inference_mode():
        if sys.argv[1] == "capture":
            capture(int(sys.argv[2]))
        elif sys.argv[1] == "fit":
            fit(int(sys.argv[2]))
        else:
            assemble()
