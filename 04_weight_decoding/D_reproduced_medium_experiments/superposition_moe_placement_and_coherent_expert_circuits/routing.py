"""Runtime-only gate controls. Native memoryless exports use no hook."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor
from weight_decoding.circuit_of_experts import PersistentCircuitMomentumBus


def fixed_budget(hist: list[list[int]]) -> list[int]:
    """Largest remainder assignment, within half an atom per whole forward pass."""
    means = [sum(i * v for i, v in enumerate(row)) / sum(row) for row in hist]
    result = [math.floor(k) for k in means]
    order = sorted(range(len(hist)), key=lambda j: result[j] - means[j])
    for j in order[: round(sum(means)) - sum(result)]:
        result[j] += 1
    return result


def impose(logits: Tensor, k: Tensor) -> Tensor:
    """Reserve exactly 8-k positions for zero experts, break ties deterministically."""
    real = logits[:, :-8]
    slots = torch.arange(8, device=k.device)[None, :]
    high = real.max(1, keepdim=True).values.float() + 0.25
    low = real.min(1, keepdim=True).values.float() - 1.0
    sinks = torch.where(slots < (8 - k[:, None]), high, low).to(real)
    return torch.cat([real, sinks], 1)


class Router:
    def __init__(self, policy: str, compute: str, hist: list[list[int]]) -> None:
        if policy not in ("independent", "live", "momentum") or compute not in (
            "sink",
            "fixed",
            "random",
        ):
            raise ValueError("Unknown control")
        self.bus = PersistentCircuitMomentumBus(0.5 if policy == "momentum" else 0.0)
        self.compute = compute
        self.hist = hist
        self.budget = fixed_budget(hist)
        self.generators: dict[int, torch.Generator] = {}

    def apply(self, i: int, logits: Tensor) -> Tensor:
        if i == 0:
            self.bus.previous = None
        if self.bus.gamma:
            logits = self.bus.update(logits)
        if self.compute == "sink":
            return logits
        if self.compute == "fixed":
            k = torch.full((len(logits),), self.budget[i], device=logits.device)
        else:
            if i not in self.generators:
                self.generators[i] = torch.Generator(device=logits.device).manual_seed(
                    4440 + i
                )
            weights = logits.new_tensor(self.hist[i], dtype=torch.float)
            k = torch.multinomial(
                weights, len(logits), replacement=True, generator=self.generators[i]
            )
        return impose(logits, k)


def attach(model: Any, policy: str, compute: str, hist: list[list[int]]) -> int:
    """Install explicit controls in the model worker, leaving scoring unchanged."""
    router = Router(policy, compute, hist)

    def make_hook(i: int) -> Any:
        def hook(module: Any, inputs: Any, output: Any) -> Any:
            if isinstance(output, tuple):
                return (router.apply(i, output[0]), *output[1:])
            return router.apply(i, output)

        return hook

    sparse = [
        block.mlp for block in model.model.layers if hasattr(block.mlp, "experts")
    ]
    if len(sparse) != len(hist):
        raise RuntimeError("Mismatched number of sparse layers")
    for i, mlp in enumerate(sparse):
        mlp.gate.circuit_hook = mlp.gate.register_forward_hook(make_hook(i))
    return len(sparse)


class CircuitWorker:
    """Pass primitive RPC arguments. No pickled model functions."""

    def control(self, policy: str, compute: str, hist: list[list[int]]) -> int:
        worker: Any = self
        model = worker.model_runner.get_model()
        for block in model.model.layers:
            gate = getattr(block.mlp, "gate", None)
            handle = getattr(gate, "circuit_hook", None)
            if gate is not None and handle is not None:
                handle.remove()
                del gate.circuit_hook
        return attach(model, policy, compute, hist)
