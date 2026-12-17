"""Construct native, one-layer sparse FFN corrections from fit observations."""

from __future__ import annotations

import json
import math
import sys
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from scipy.optimize import linear_sum_assignment
from torch import Tensor
from transformers import AutoModelForCausalLM
from weight_decoding.atomic_micro_expert_factorizer import SwiGLU
from weight_decoding.circuit_of_experts import (
    CircuitLayer,
    LiveRoutedCircuitCompiler,
    export_qwen2_moe_circuit_checkpoint,
)
from weight_decoding.zero_sgd_routers import (
    CosinePromptGate,
    PEERProductKeyRouter,
    RidgeMixtureTargetRouter,
    ShrinkageMahalanobisLDARouter,
    ShuffledCentroidRouter,
    ridge_readout,
)

from controls import ROOT, SUBSET, locate, verify
from dictionary import FILES, N
from loader import load_tokenizer

K = 8
FIT = N * 10


def gate(kind: str, x: Tensor, affinity: Tensor) -> Tensor:
    # Each expert gets a distinct best available representative, then free assignment.
    n, e = affinity.shape
    rows, cols = linear_sum_assignment(affinity.numpy(), maximize=True)
    labels = affinity.argmax(1)
    labels[rows] = torch.as_tensor(cols)
    if kind == "ridge":
        vertices = torch.nn.functional.one_hot(affinity.argmax(1), e).float()
        weight = RidgeMixtureTargetRouter.fit(x, vertices, k_max=K).weight
    elif kind == "lda":
        lda = ShrinkageMahalanobisLDARouter.fit(x, labels)
        if lda.bias is None:
            raise ValueError("Missing intercept")
        constant = ridge_readout(x, x.new_ones(n, 1), 1e-3).float()
        weight = lda.weight + lda.bias[:, None] * constant
        # Use one common scale so the bias approximation preserves rank.
        scale = (x @ weight.T).std(dim=1).mean()
        weight = weight * ((math.log(e + K) + 2) / scale)
    elif kind == "peer":
        peer = PEERProductKeyRouter.fit(x, labels)
        m = len(peer.left)
        weight = torch.cat(
            (peer.left.repeat_interleave(m, 0), peer.right.repeat(m, 1)), 1
        )
        pred = peer.route(x, K)
        observed = (x @ weight.T).softmax(-1).gather(1, pred.indices)
        torch.testing.assert_close(observed, pred.probabilities, rtol=1e-4, atol=1e-6)
    elif kind == "shuffled":
        weight = ShuffledCentroidRouter.fit(x, labels, seed=43, k_max=K).weight
    elif kind == "cosine":
        weight = CosinePromptGate.fit(x, labels, k_max=K).weight
    else:
        raise ValueError(kind)
    # Native sink rows, serialized after the real dictionary.
    return torch.cat((weight, weight.new_zeros(K, x.size(1)))).bfloat16().float()


def initial(
    mode: str, r: int, e: int, kind: str, pairs: dict[str, Tensor]
) -> CircuitLayer:
    path = FILES / f"{mode}_{r}.safetensors"
    with safe_open(path, framework="pt", device="cpu") as bank:
        atoms = tuple(
            SwiGLU(*(bank.get_tensor(f"{i}.{j}") for j in range(3))) for i in range(e)
        )
        coef = bank.get_tensor("coefficients")[:, :e]
    y = pairs["winner"][:FIT] * 4 + pairs["pillar"] + len(SUBSET)
    x = pairs["x"][:FIT]
    # Project the winning donor/pillar vertex into the dictionary. Resolve
    # coefficient ties using response energy on the corresponding input block.
    affinity = coef[y].abs().float()
    groups: dict[float, Tensor] = {}
    weights = []
    for atom in atoms:
        key = float(atom.gate[0, 0])
        if key not in groups:
            groups[key] = atom.features(x).norm(dim=1)
        weights.append(groups[key])
    affinity *= torch.stack(weights, 1)
    return CircuitLayer(atoms, gate(kind, x, affinity))


def update(layer: CircuitLayer, pairs: dict[str, Tensor], eta: float) -> CircuitLayer:
    x = pairs["x"][:FIT]
    output: list[CircuitLayer] = []
    LiveRoutedCircuitCompiler(ridge=0.1).compile(
        x,
        1,
        dense_step=lambda i, z: (z, z),
        fit_layer=lambda i, z: layer,
        target_delta=lambda i, z: pairs["target"][:FIT],
        save_layer=lambda i, z: output.append(z),
    )
    changed = tuple(
        a._replace(down=a.down.lerp(b.down, eta))
        for a, b in zip(layer.atoms, output[0].atoms, strict=True)
    )
    return CircuitLayer(changed, layer.gate)


def residual(layer: CircuitLayer | None, pairs: dict[str, Tensor]) -> float:
    x = pairs["x"][FIT:]
    target = pairs["target"][FIT:]
    out = LiveRoutedCircuitCompiler().compile(
        x,
        1,
        dense_step=lambda i, z: (torch.zeros_like(z), z),
        fit_layer=lambda i, z: layer,
    )
    return float((out.hidden - target).norm() / target.norm())


def export(name: str, layer: CircuitLayer, measurements: dict[str, Any]) -> None:
    dest = ROOT / "models" / name
    source = AutoModelForCausalLM.from_pretrained(
        locate(0), trust_remote_code=False, dtype=torch.bfloat16
    )
    export_qwen2_moe_circuit_checkpoint(source, {18: layer}, dest)
    del source
    load_tokenizer(locate(0), trust_remote_code=False).save_pretrained(dest)
    verify(name, dest)
    (ROOT / "inventory" / (name + ".fit.json")).write_text(json.dumps(measurements))
    print(name, measurements, flush=True)


@torch.inference_mode()
def run(
    mode: str, r: int, e: int, kind: str, steps: tuple[float, ...], points: set[int]
) -> None:
    torch.set_num_threads(8)
    pairs = load_file(str(FILES / "paired.safetensors"))
    layer = initial(mode, r, e, kind, pairs)
    track = []
    for k, eta in enumerate(steps, 1):
        layer = update(layer, pairs, eta)
        if k in points:
            prefix = f"{mode}_{r}_{e}_{kind}"
            residual_score = residual(layer, pairs)
            track.append(residual_score)
            name = (
                prefix + "_" + str(k)
                if all(v == 1 for v in steps[:k])
                else prefix + "_" + "_".join(str(v) for v in steps[:k])
            )
            if not (ROOT / "inventory" / (name + ".fit.json")).exists():
                export(
                    name,
                    layer,
                    dict(
                        mode=mode,
                        width=r,
                        experts=e,
                        kind=kind,
                        schedule=steps[:k],
                        residual=residual_score,
                    ),
                )


if __name__ == "__main__":
    mode, width, count, kind = sys.argv[1:5]
    schedule = tuple(map(float, sys.argv[5:])) or (1.0,) * 8
    run(
        mode,
        int(width),
        int(count),
        kind,
        schedule,
        {len(schedule)} if sys.argv[5:] else {1, 4, 8},
    )
