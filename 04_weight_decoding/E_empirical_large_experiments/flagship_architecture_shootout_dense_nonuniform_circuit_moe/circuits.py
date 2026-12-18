"""Compile two live sparse layers with donor responses in receiver coordinates."""

from __future__ import annotations

import gc
import json
import sys
from typing import Any

import torch
from torch import Tensor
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
    SuperpositionMoEDepthAllocator,
    export_qwen2_moe_circuit_checkpoint,
)
from weight_decoding.zero_sgd_routers import (
    CosinePromptGate,
    PEERProductKeyRouter,
    RidgeMixtureTargetRouter,
    ShrinkageMahalanobisLDARouter,
)

from config_check import finish
from dense import contrast, directions, loads
from donors import load, prompt_ids
from headroom import padded, panel, predict
from weights import ROOT


def gates(
    x: Tensor, boiler: Tensor, count: int, features: Tensor
) -> tuple[Tensor, dict[str, Any]]:
    info: dict[str, Any] = {}
    if count == 1024:
        grid = features.reshape(1024, -1)
        ids = torch.arange(1024)
        peer = PEERProductKeyRouter.fit(grid, ids)
        real = torch.cat(
            (peer.left.repeat_interleave(32, 0), peer.right.repeat(32, 1)), dim=1
        )
        routed = peer.route(x, 8)
        exact = (x @ real.T).softmax(-1).topk(8)
        # A native linear gate materializes the pair scores at inference time.
        torch.testing.assert_close(
            exact.values, routed.probabilities, atol=2e-5, rtol=2e-4
        )
        info["lookup"] = {"keys": 64, "pairs": 64, "grid": 32, "native_rows": 1024}
    else:
        labels = torch.arange(len(x)) * count // len(x)
        hot = torch.nn.functional.one_hot(labels, count).float()
        cosine = CosinePromptGate.fit(x, labels)
        lda = ShrinkageMahalanobisLDARouter.fit(x, labels)
        ridge = RidgeMixtureTargetRouter.fit(x, hot)
        info["training_top1"] = {
            k: float((router.logits(x).argmax(1) == labels).float().mean())
            for k, router in (("cosine", cosine), ("lda", lda), ("ridge", ridge))
        }
        real = ridge.weight
    gate = NullSinkDynamicKCalibrator(8).fit(real, boiler, x)
    for key, rows in [("fit", x), ("boilerplate", boiler)]:
        winners = (rows @ gate.T).topk(8).indices
        info[key] = torch.bincount((winners < count).sum(1), minlength=9).tolist()
    return gate, info


def stream(
    model: Any, tok: Any, index: int, previous: int | None, correction: Tensor | None
) -> tuple[Tensor, Tensor]:
    samples = panel("X_fit")
    features = []
    base = []

    def inject(module: Any, args: tuple[Tensor, ...], out: Tensor) -> Tensor:
        if correction is None:
            raise ValueError("Previous correction missing")
        out[:, -1] += correction[offset : offset + len(out)].to(out)
        return out

    def observe(module: Any, args: tuple[Tensor, ...], out: Tensor) -> None:
        features.append(args[0][:, -4:].float().cpu())
        base.append(out[:, -1].float().cpu())

    hooks = [model.model.layers[index].mlp.register_forward_hook(observe)]
    if previous is not None:
        hooks.append(model.model.layers[previous].mlp.register_forward_hook(inject))
    try:
        for offset in range(0, len(samples), 16):
            ids, mask = padded(
                [prompt_ids(tok, p) for _, _, p, _ in samples[offset : offset + 16]],
                tok.eos_token_id,
            )
            model.model(
                ids,
                attention_mask=mask,
                position_ids=(mask.cumsum(1) - 1).clamp_min(0),
                use_cache=False,
            )
    finally:
        for hook in hooks:
            hook.remove()
    return torch.cat(features), torch.cat(base)


def factor(
    mlp: Any, x: Tensor, delta: Tensor, count: int, width: int
) -> tuple[SwiGLU, ...]:
    base = SwiGLU(
        *(
            m.weight.detach().float().cpu()
            for m in (mlp.gate_proj, mlp.up_proj, mlp.down_proj)
        )
    )
    anchor = x.T @ x + torch.eye(x.size(1)) * 0.01
    donors = []
    groups = 4 if count == 1024 else 1
    for signal in delta:
        for group in range(groups):
            mask = torch.arange(len(x)) * groups // len(x) == group
            donors.append(
                SpecialistDelta(
                    response_delta=signal * mask[:, None],
                    source="wild",
                    mink_clean=True,
                )
            )
    result = AtomicMicroExpertFactorizer(num_experts=count, r_atom=width).factorize(
        LayerInputs(base, anchor, tuple(donors), x)
    )
    return result.atoms


@torch.inference_mode()
def run(size: str, count: int, width: int) -> None:
    model, tok = load(size)
    value = torch.tensor(loads(model, tok))
    allocation = SuperpositionMoEDepthAllocator(2).select(
        value, torch.linspace(0.25, 1.0, len(value))
    )
    chosen = allocation.sparse_layers
    strengths = contrast(size, "X_fit")
    _, hidden, labels = predict(model, tok, panel("X_fit"))
    basis = directions(model, hidden, labels).cpu()
    donor_delta = (0.5 + strengths.cpu())[:, :, None] * basis[None] * 0.5
    target = donor_delta.mean(0)
    stored: dict[int, CircuitLayer] = {}
    diagnostics: dict[int, dict[str, Any]] = {}
    cache: dict[str, Tensor] = {}

    def dense_step(i: int, h: Tensor) -> tuple[Tensor, Tensor]:
        previous = chosen[i - 1] if i else None
        features, out = stream(
            model, tok, chosen[i], previous, h - cache["out"] if i else None
        )
        cache.update(features=features, out=out)
        return out, features[:, -1].contiguous()

    def fit_layer(i: int, x: Tensor) -> CircuitLayer:
        features = cache["features"]
        gate, diagnostics[chosen[i]] = gates(
            x, features[:64, 0].contiguous(), count, features
        )
        atoms = factor(model.model.layers[chosen[i]].mlp, x, donor_delta, count, width)
        return CircuitLayer(atoms, gate)

    def keep(i: int, layer: CircuitLayer) -> None:
        stored[chosen[i]] = CircuitLayer(
            tuple(SwiGLU(*(t.bfloat16() for t in a)) for a in layer.atoms),
            layer.gate.bfloat16(),
        )
        gc.collect()

    trace = LiveRoutedCircuitCompiler().compile(
        torch.zeros_like(target),
        len(chosen),
        dense_step=dense_step,
        fit_layer=fit_layer,
        target_delta=lambda i, x: target,
        save_layer=keep,
    )
    if len(trace.routes) != 2:
        raise ValueError("Missing sparse layer")
    arm = f"{size}-C{count}x{width}"
    dest = ROOT / "compiled" / arm
    dest.mkdir(exist_ok=False, parents=True)
    model.cpu()
    export_qwen2_moe_circuit_checkpoint(model, stored, dest)
    finish(size, arm, dest)
    (ROOT / f"circuit-{arm}.json").write_text(
        json.dumps(
            {
                "layers": diagnostics,
                "route_overlap": float(
                    (trace.routes[0] == trace.routes[1]).float().mean()
                ),
            },
            allow_nan=False,
        )
    )
    print(arm, chosen, diagnostics)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
