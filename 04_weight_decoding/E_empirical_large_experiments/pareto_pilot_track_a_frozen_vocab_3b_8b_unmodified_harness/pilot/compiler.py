"""Fit whole-response likelihoods while leaving the receiver vocabulary intact."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from weight_decoding.gauss_seidel_multisweep_contract import run_gauss_seidel_s1_sweeps
from weight_decoding.superposition_custom_blueprint_compiler import correction
from weight_decoding.unmodified_harness_track_a_compiler import obs_step

from .capture import batch, likelihood, trace
from .panel import trajectory


def target(donors: Tensor, small: Tensor, large: Tensor, arm: str) -> Tensor:
    """Pick one champion on selection trajectories, without scoring benchmarks."""
    if (
        donors.ndim != 2
        or donors.size(0) < 2
        or donors.size(1) != 320
        or small.shape != (320,)
        or large.shape != (320,)
        or not all(t.isfinite().all() for t in (donors, small, large))
    ):
        raise ValueError("Incomplete response traces")
    champion = donors[donors[:, 256:].mean(1).argmax(), :256]
    beta_frontier = (large - small)[:256]
    if arm == "champion":
        return champion
    if arm == "global_convex":
        return donors[:, :256].mean(0)
    if arm != "compiled":
        raise ValueError(arm)
    return (champion + beta_frontier).clamp_max(0)


def bank_mean(values: Tensor, mask: Tensor) -> Tensor:
    return torch.stack([v.mean() for v in torch.split(values, mask.sum(1).tolist())])


@torch.inference_mode()
def fit(model: Any, tok: Any, wanted: Tensor, *, blueprint: bool) -> Any:
    model.eval().requires_grad_(False)
    modules = [
        b.mlp.down_proj if blueprint else b.self_attn.o_proj
        for b in model.model.layers[-2:]
    ]
    pairs = [trajectory(i) for i in range(256)] + [
        trajectory(i) for i in range(320, 384)
    ]
    features: list[list[Tensor]] = [[], []]
    gradients: list[Tensor] = []
    mask = torch.empty(0, dtype=torch.bool)

    def hook(index: int) -> Any:
        def collect(module: Any, inputs: tuple[Tensor, ...]) -> None:
            x = inputs[0][:, :-1]
            features[index].append(
                ((x.float() * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)).cpu()
            )

        return collect

    def predict(state: Any) -> Tensor:
        nonlocal mask
        for group in [*features, gradients]:
            group.clear()
        scores = []
        for offset in range(0, len(pairs), 4):
            ids, valid = batch(tok, pairs[offset : offset + 4])
            ids, mask = ids.to(state.device), valid.to(state.device)
            vals, truth = likelihood(state, ids, mask)
            scores.append(bank_mean(vals, mask))
            # Local transfer uses the mean response-token readout as its direction.
            rows = state.lm_head.weight[truth].float()
            means = torch.stack([x.mean(0) for x in rows.split(mask.sum(1).tolist())])
            gradients.append(
                (means / means.square().sum(1, keepdim=True).clamp_min(1e-6)).cpu()
            )
        return torch.cat(scores)[:256]

    def update(state: Any, index: int, residual: Tensor) -> Any:
        x = torch.cat(features[index]).to(state.device)
        cols = x[:256].square().sum(0).topk(min(256, x.size(1))).indices
        x = x[:, cols]
        response = residual[:, None] * torch.cat(gradients)[:256].to(state.device)
        eos = state.lm_head.weight[tok.eos_token_id].float()
        if blueprint:
            step = correction(x[:256], x[256:], response, eos)
        else:
            step = obs_step(
                x[:256], x[256:], response, eos, damping=0.1, protect=4, penalty=32
            )
        w = modules[index].weight
        w[:, cols] = (w[:, cols].float() + 0.03 * step).to(w)
        return state

    if wanted.shape != (256,) or not torch.isfinite(wanted).all():
        raise ValueError("Invalid fit panel")
    hooks = [m.register_forward_pre_hook(hook(i)) for i, m in enumerate(modules)]
    try:
        delta = wanted.to(model.device) - predict(model)
        return run_gauss_seidel_s1_sweeps(
            model,
            delta,
            num_blocks=len(modules),
            predict=predict,
            update_block=update,
            active_block_bytes=lambda state, index: 1_900_000_000,
            num_sweeps=4,
        )
    finally:
        for h in hooks:
            h.remove()


def means(model: Any, tok: Any, pairs: Sequence[tuple[str, str]]) -> Tensor:
    return torch.tensor([sum(row) / len(row) for row in trace(model, tok, pairs)])


def export(model: Any, tok: Any, folder: Path) -> int:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if folder.exists():
        raise FileExistsError(folder)
    model.save_pretrained(folder, safe_serialization=True)
    tok.save_pretrained(folder)
    check = AutoModelForCausalLM.from_pretrained(
        folder, trust_remote_code=False, local_files_only=True, dtype="auto"
    )
    reload_tok = AutoTokenizer.from_pretrained(
        folder, trust_remote_code=False, local_files_only=True
    )
    if (
        tok.get_vocab() != reload_tok.get_vocab()
        or tok.chat_template != reload_tok.chat_template
    ):
        raise ValueError("Vocabulary or template changed")
    return sum(int(p.numel()) for p in check.parameters())
