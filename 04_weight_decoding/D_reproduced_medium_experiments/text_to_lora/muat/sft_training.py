"""Functional supervision through generated q/v adapters."""

from __future__ import annotations

import argparse
import copy
import dataclasses
import math
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import fmean
from typing import Any

from .eval import _adapter_inner_product, compute_cross_cosine_matrix
from .probes import MISTRAL_BACKBONE_REPO, PINNED_TASK_EMB_DIM
from .recon_gate import lora_factors
from .recon_runner import _assert_slot_keys, lora_scale
from .recon_training import generate_lora_from_embedding
from .runtime import set_deterministic
from .sft_steps import StepCheckpoint, family_tasks, sample_batch, save_atomic

MODULES = ("q_proj", "v_proj")


def create_model(
    model: Any, seed: int, *, module_order: Mapping[str, int] | None = None
) -> Any:
    from hyper_llm_modulator.configs import TrainingArguments
    from hyper_llm_modulator.hyper_modulator import create_hypermod

    set_deterministic(seed)
    defaults = {f.name: f.default for f in dataclasses.fields(TrainingArguments)}
    defaults.update(
        training_task="sft",
        exp_setup="hyper_lora",
        model_dir=MISTRAL_BACKBONE_REPO,
        encoder_type="linear",
        target_modules=list(MODULES),
        use_one_hot_task_emb=False,
        mt_lora_path=None,
        seed=seed,
    )

    def construct() -> Any:
        return create_hypermod(
            argparse.Namespace(**defaults),
            "lora",
            model.device,
            model,
            list(range(model.config.num_hidden_layers)),
            PINNED_TASK_EMB_DIM,
        )

    if module_order is None:
        return construct()
    if (
        set(module_order) != set(MODULES)
        or any(type(index) is not int for index in module_order.values())
        or sorted(module_order.values()) != list(range(len(MODULES)))
    ):
        raise ValueError(
            f"Incompatible SFT step checkpoint (module_order={module_order})."
        )
    # Keep the ordered config on this hypernetwork only. Arms share a backbone.
    configs = model.peft_config
    original = configs["default"]
    ordered = copy.copy(original)
    ordered.target_modules = sorted(module_order, key=module_order.__getitem__)
    configs["default"] = ordered
    try:
        return construct()
    finally:
        configs["default"] = original


def batch_rows(rows: Sequence[Mapping], device: Any, pad: int) -> dict[str, Any]:
    import torch
    from torch.nn.utils.rnn import pad_sequence

    def padded(key: str, fill: int) -> Any:
        items = [torch.tensor(r[key], dtype=torch.long) for r in rows]
        return pad_sequence(items, batch_first=True, padding_value=fill).to(device)

    ids = padded("input_ids", pad)
    lengths = torch.tensor([len(r["input_ids"]) for r in rows], device=device)
    mask = torch.arange(ids.size(1), device=device) < lengths[:, None]
    labels = padded("labels", -100)
    if not (labels[:, 1:] != -100).any(dim=1).all():
        raise ValueError("Each example needs an unmasked shifted response.")
    return {"input_ids": ids, "attention_mask": mask.long(), "labels": labels}


def train_medium(
    model: Any,
    train: Sequence[str],
    examples: Mapping,
    embeddings: Mapping,
    *,
    steps: int,
    seed: int,
    path: Path,
    split: Mapping | None = None,
    checkpoint: StepCheckpoint | None = None,
    lr: float = 1e-4,
    warmup_frac: float = 0.1,
) -> tuple[Any, dict[str, Any]]:
    import torch
    from hyper_llm_modulator.sft_trainer import get_loss_batch, trl_activate_neftune
    from transformers import get_scheduler

    if steps < 1:
        raise ValueError("Expected a positive SFT step count.")
    # PEFT can re-enable adapter gradients when leaving disable_adapter().
    model.requires_grad_(False)
    order = checkpoint.peek_module_order() if checkpoint else None
    hypermod = create_model(model, seed, module_order=order).train()
    params = [p for p in hypermod.parameters() if p.requires_grad]
    hierarchical_sampling = split is not None
    if hierarchical_sampling:
        if hypermod.scaling != 2.0 or lora_scale(model) != 2.0:
            raise ValueError("Expected alpha / rank scaling throughout SFT.")
        families = family_tasks(split)
    else:
        lr, warmup_frac = 2.5e-5, 0.2
    optimizer = torch.optim.AdamW(
        params, lr=lr, weight_decay=1e-3 if hierarchical_sampling else 1e-2
    )
    schedule = get_scheduler(
        "linear", optimizer, num_warmup_steps=int(steps * warmup_frac),
        num_training_steps=steps,
    )
    rng = random.Random(seed)
    layers = torch.arange(model.config.num_hidden_layers, device=model.device)
    losses, norms = [], []
    if checkpoint:
        losses, norms = checkpoint.restore(hypermod, optimizer, schedule, rng, steps)
    hook = trl_activate_neftune(model, neftune_noise_alpha=5.0)
    model.train()
    try:
        for _ in range(len(losses), steps):
            if hierarchical_sampling:
                conditions, rows = sample_batch(rng, families, embeddings, examples)
            else:
                tasks = rng.sample(train, min(len(train), 8))
                rows = [rng.choice(examples[t]) for t in tasks]
                conditions = [rng.choice(embeddings[t]) for t in tasks]
            batch = batch_rows(rows, model.device, model.config.pad_token_id)
            batch["task_embs"] = torch.stack(conditions).float().to(model.device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=model.device.type == "cuda"
            ):
                parts = get_loss_batch(
                    batch, model, list(MODULES),
                    model.peft_config["default"].lora_dropout,
                    layers, True, hypermod,
                    equally_weight_sample=hierarchical_sampling,
                    l2_reg_generated_w=1e-3, label_smoothing=0.1,
                )
                loss = parts["sft_loss"] + parts["generated_w_l2_loss"]
            if not torch.isfinite(loss).all():
                raise ValueError("Nonfinite SFT loss.")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                params, 1.0, error_if_nonfinite=True
            )
            norms.append(norm.item())
            losses.append(loss.item())
            optimizer.step()
            schedule.step()
            if checkpoint:
                checkpoint.save(
                    hypermod, optimizer, schedule, rng, losses, norms, steps
                )
    finally:
        hook.remove()
        model.eval()
    hypermod.zero_grad(set_to_none=True)
    save_atomic(hypermod.state_dict(), path)
    return hypermod.eval(), {
        "trainable_params": sum(p.numel() for p in params),
        "mean_loss": fmean(losses),
        "peak_grad_norm": max(norms),
        "checkpoint": str(path),
    }


def answer_nll(model: Any, batch: Mapping) -> float:
    import torch

    logits = model(
        input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
        use_cache=False,
    ).logits
    labels = batch["labels"][:, 1:]
    valid = labels != -100
    if not valid.any(dim=1).all():
        raise ValueError("Missing response labels.")
    return torch.nn.functional.cross_entropy(
        logits[:, :-1][valid].float(), labels[valid]
    ).item()


def dev_scores(
    model: Any,
    dev: Sequence[str],
    examples: Mapping,
    hypermod: Any = None,
    embeddings: Mapping | None = None,
) -> tuple[list[list[float]], dict[str, float]]:
    """Score each fixed adapter against every dev batch, restoring the PEFT slot."""
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    batches = [
        batch_rows(examples[t], model.device, model.config.pad_token_id) for t in dev
    ]
    model.eval()
    with torch.no_grad():
        if hypermod is None:
            with model.disable_adapter():
                return [[answer_nll(model, b)] * len(dev) for b in batches], {}
        original = {k: v.clone() for k, v in get_peft_model_state_dict(model).items()}
        factors, columns = [], []
        depth = model.config.num_hidden_layers
        try:
            for task in dev:
                sd = generate_lora_from_embedding(hypermod, embeddings[task][:1], depth)
                _assert_slot_keys(model, sd, task)
                factors.append(
                    lora_factors(
                        sd, MODULES, depth, scale=lora_scale(model), device=model.device
                    )
                )
                set_peft_model_state_dict(model, sd)
                columns.append([answer_nll(model, b) for b in batches])
        finally:
            set_peft_model_state_dict(model, original)
    cosine = compute_cross_cosine_matrix(factors, factors)
    norms = [math.sqrt(_adapter_inner_product(f, f)) for f in factors]
    return [list(row) for row in zip(*columns, strict=True)], {
        "min_norm": min(norms),
        "mean_cosine": fmean(x for i, row in enumerate(cosine) for x in row[:i]),
    }
