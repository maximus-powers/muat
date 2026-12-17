"""Real-weight, causal circuit construction from non-benchmark response kernels."""

from __future__ import annotations

import itertools
import sys
import time
from dataclasses import asdict, dataclass
from typing import Any

import torch
from safetensors.torch import load_file
from scipy.optimize import linear_sum_assignment
from torch import Tensor
from torch.nn.functional import normalize
from transformers import AutoModelForCausalLM, AutoTokenizer
from weight_decoding.atomic_micro_expert_factorizer import (
    AtomicMicroExpertFactorizer,
    LayerInputs,
    SpecialistDelta,
    SwiGLU,
)
from weight_decoding.circuit_of_experts import (
    CircuitLayer,
    LiveRoutedCircuitCompiler,
    NullSinkDynamicKCalibrator,
    PersistentCircuitMomentumBus,
    SuperpositionMoEDepthAllocator,
    export_qwen2_moe_circuit_checkpoint,
    mutual_information,
    switch_churn,
)
from weight_decoding.superposition_custom_blueprint_compiler import load
from weight_decoding.zero_sgd_routers import ridge_readout

from assets import CACHE, RECEIVERS, checkpoint
from capture import SPECIALISTS, batch, eligible
from integrity import inventory, preserve_settings
from pools import encode

PLACEMENTS = ("high", "low", "uniform", "4401", "4402", "4403")
POLICIES = ("independent", "live", "momentum")
COMPUTE = ("sink", "fixed", "random")


@dataclass(frozen=True)
class Design:
    receiver: str
    width: int
    placement: str
    policy: str

    @property
    def name(self) -> str:
        return f"{self.receiver}-{self.width}-{self.placement}-{self.policy}"

    @property
    def count(self) -> int:
        return 16 if self.placement == "uniform" else 40

    @property
    def gamma(self) -> float:
        return 0.5 if self.policy == "momentum" else 0.0

    def depths(self, loads: Tensor) -> tuple[int, ...]:
        if len(loads) % 2:
            raise ValueError("Require even depth for exact storage matching")
        allocator = SuperpositionMoEDepthAllocator(
            len(loads) if self.placement == "uniform" else len(loads) // 2
        )
        mode: Any = {
            "high": "highest_load",
            "low": "inverse_lowest_load",
            "uniform": "uniform",
        }.get(self.placement, "random_mask")
        return allocator.select(
            loads,
            torch.ones_like(loads),
            mode=mode,
            seed=int(self.placement) if self.placement.isdigit() else 0,
        ).sparse_layers


def matrix() -> list[Design]:
    return [
        Design(*args)
        for args in itertools.product(RECEIVERS, (256, 512), PLACEMENTS, POLICIES)
    ]


def residuals(
    donors: list[dict[str, Tensor]], layer: int, depth: int, base: Tensor
) -> list[Tensor]:
    # Leave an entire trajectory out of its own kernel prediction.
    group = torch.arange(len(base)) // 4
    mask = group[:, None] == group[None, :]
    predictions = []
    for donor in donors:
        level = round(layer * (len(donor) - 1) / (depth - 1))
        y = donor[f"{level}.output"].float()
        z = normalize(y - y.mean(0))
        kernel = ((z @ z.T) * 8).masked_fill(mask, -torch.inf).softmax(1)
        # Use donor affinities to interpolate in receiver output coordinates.
        estimate = kernel @ base
        predictions.append(estimate - base)
    return predictions


def dictionary(
    mlp: Any, x: Tensor, changes: list[Tensor], plan: Design
) -> CircuitLayer:
    base = SwiGLU(
        *(getattr(mlp, p + "_proj").weight.float() for p in ("gate", "up", "down"))
    )
    donors = tuple(
        SpecialistDelta(response_delta=y, source="wild", mink_clean=True)
        for y in changes
    )
    layer = LayerInputs(base, torch.eye(x.shape[1]), donors, x)
    result = AtomicMicroExpertFactorizer(num_experts=64, r_atom=plan.width).factorize(
        layer
    )
    # Fix donor slot identity across depths with a balanced assignment.
    strength = result.coefficients.abs().repeat_interleave(plan.count // 4, dim=0)
    _, slots = linear_sum_assignment(-strength.numpy())
    atoms = tuple(result.atoms[int(i)] for i in slots)
    ids = torch.arange(len(x)) // (len(x) // 4)
    labels = (
        ids[:, None] == torch.arange(plan.count)[None, :] // (plan.count // 4)
    ).float()
    # Use each atom's output energy to rank experts within a pillar.
    energy = torch.stack([atom(x).norm(dim=1) for atom in atoms], 1)
    energy = (energy / energy.mean(0).clamp_min(1e-8)).log1p()
    scores = labels * 6 + energy
    weights = ridge_readout(x, scores, 1e-3).float()
    return CircuitLayer(
        atoms, torch.cat([weights, weights.new_zeros(8, weights.size(1))])
    )


def correction(
    layer: CircuitLayer, x: Tensor, bus: PersistentCircuitMomentumBus
) -> tuple[Tensor, Tensor, Tensor]:
    logits = bus.update(x @ layer.gate.T)
    probs, ids = logits.softmax(-1).topk(8)
    result = torch.zeros_like(x)
    for i, atom in enumerate(layer.atoms):
        rows, slots = torch.where(ids == i)
        if len(rows):
            result.index_add_(0, rows, probs[rows, slots, None] * atom(x[rows]))
    return (
        result,
        logits.argmax(1).clamp_max(len(layer.atoms)),
        (ids < len(layer.atoms)).sum(1),
    )


def summarize(
    choices: list[Tensor], active: list[Tensor], width: int, dim: int
) -> dict[str, Any]:
    n = len(choices)
    k = torch.stack(active).float()
    return {
        "mi_nats": sum(mutual_information(a, b) for a, b in itertools.pairwise(choices))
        / (n - 1),
        "churn": switch_churn(torch.stack(choices).reshape(-1, 4)),
        "active_expert_flops": 6 * width * dim * float(k.mean(1).sum()),
        "active_hist": [row.long().bincount(minlength=9).tolist() for row in k],
        "mean_active": k.mean(1).tolist(),
        "skip_rate": (k == 0).float().mean(1).tolist(),
    }


@torch.inference_mode()
def build(plan: Design) -> None:
    started = time.monotonic()
    for name in SPECIALISTS:
        eligible(name)
    dest = CACHE / "matrix" / plan.name
    if dest.exists():
        raise FileExistsError(dest)
    source = checkpoint(plan.receiver)
    model = AutoModelForCausalLM.from_pretrained(
        source, trust_remote_code=False, dtype=torch.bfloat16
    ).eval()
    tok = AutoTokenizer.from_pretrained(source, trust_remote_code=False)
    layers = model.model.layers
    depth = len(layers)
    captured = load_file(CACHE / "captures" / f"{plan.receiver}-fit.safetensors")
    donors = [
        load_file(CACHE / "captures" / f"{name}-fit.safetensors")
        for name in SPECIALISTS
    ]
    loads = torch.tensor(
        [load(captured[f"{i}.input"]) for i in range(depth)], dtype=torch.double
    )
    selected = plan.depths(loads)
    inputs, idx, prefix = batch(tok, "fit")
    hidden = model.model.embed_tokens(inputs["input_ids"]).float()
    rows = torch.arange(len(idx))
    positions = torch.arange(hidden.size(1)).unsqueeze(0)
    rotary = model.model.rotary_emb(hidden, positions)
    bus = PersistentCircuitMomentumBus(plan.gamma)
    saved: dict[int, CircuitLayer] = {}
    choices = []
    active = []
    target = torch.empty(0)
    boiler = torch.empty(0)

    def dense_step(index: int, previous: Tensor) -> tuple[Tensor, Tensor]:
        nonlocal hidden, boiler
        if plan.policy == "independent":
            boiler = captured[f"{index}.prefix"].float()
            return torch.zeros_like(previous), captured[f"{index}.input"].float()
        # Run the full causal attention block. Only right padding follows real tokens.
        block = layers[index].float()
        attention, _ = block.self_attn(
            hidden_states=block.input_layernorm(hidden),
            position_embeddings=rotary,
            attention_mask=None,
            position_ids=positions,
            use_cache=False,
        )
        h = hidden + attention
        all_x = block.post_attention_layernorm(h)
        hidden = h + block.mlp(all_x)
        block.bfloat16()
        boiler = all_x[rows, prefix].float()
        if index in selected:
            stream[index] = all_x
        return hidden[rows[:, None], idx].flatten(0, 1).float(), all_x[
            rows[:, None], idx
        ].flatten(0, 1).float()

    stream: dict[int, Tensor] = {}

    def fit_layer(index: int, x: Tensor) -> CircuitLayer | None:
        nonlocal target
        if index not in selected:
            return None
        block = layers[index]
        base = block.mlp(x.bfloat16()).float()
        changes = residuals(donors, index, depth, base)
        raw = dictionary(block.mlp, x, changes, plan)
        # The final four rows per trajectory are ordered by skill.
        target = torch.cat([y.chunk(4)[k] for k, y in enumerate(changes)]) * 0.10
        gate = NullSinkDynamicKCalibrator(8).fit(raw.gate[:-8], boiler, x)
        return CircuitLayer(raw.atoms, gate.bfloat16().float())

    def save(index: int, layer: CircuitLayer) -> None:
        saved[index] = CircuitLayer(
            tuple(SwiGLU(*(t.bfloat16() for t in a)) for a in layer.atoms),
            layer.gate.bfloat16(),
        )
        if plan.policy != "independent":
            all_x = stream.pop(index)
            dy, top, k = correction(layer, all_x.flatten(0, 1).float(), bus)
            hidden.add_(dy.view_as(hidden).to(hidden))
            choices.append(top.view(hidden.shape[:2])[rows[:, None], idx].flatten())
            active.append(k.view(hidden.shape[:2])[rows[:, None], idx].flatten())
        else:
            x = captured[f"{index}.input"].float()
            _, top, k = correction(layer, x, bus)
            choices.append(top)
            active.append(k)
        print(index, round(time.monotonic() - started, 1), flush=True)

    LiveRoutedCircuitCompiler(gamma=plan.gamma, ridge=0.01).compile(
        torch.zeros(idx.numel(), model.config.hidden_size),
        depth,
        dense_step=dense_step,
        fit_layer=fit_layer,
        target_delta=lambda i, x: target,
        save_layer=save,
    )
    dest.mkdir(parents=True)
    export_qwen2_moe_circuit_checkpoint(model, saved, dest)
    preserve_settings(source, dest)
    info: dict[str, Any] = {
        "plan": asdict(plan),
        "depths": selected,
        "loads": loads.tolist(),
        "fit": summarize(choices, active, plan.width, model.config.hidden_size),
        "files": inventory(dest),
    }
    (dest / "inventory.json").write_bytes(encode(info))
    print(
        plan.name,
        info["fit"]["mi_nats"],
        info["fit"]["churn"],
        time.monotonic() - started,
    )


if __name__ == "__main__":
    build(matrix()[int(sys.argv[1])])
