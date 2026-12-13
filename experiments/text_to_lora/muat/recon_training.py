"""Reconstruction-training building blocks shared by the recon runner.

Holds the run configuration, split resolution, the upstream
`TrainingArguments`-derived namespace, per-medium conditioning assembly
(including the frozen train-only projector for backbone media), and one
medium's training call into the vendored `create_hypermod` +
`recon_trainer.train` under identical seeds, steps, and schedules.
"""

from __future__ import annotations

import argparse
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .eval import assert_full_eval_sealed
from .losses import VALID_LOSS_MODES
from .probes import (
    MEDIUM_CONSTANT,
    MEDIUM_GTE,
    MEDIUM_MUAT_PROBES,
    MEDIUM_PASSIVE_BACKBONE,
    MEDIUM_SHUFFLED,
    MISTRAL_BACKBONE_REPO,
    PINNED_TASK_EMB_DIM,
    REGIME_DESCRIPTIONS_ONLY,
    TRAINED_MEDIA,
    build_medium_embeddings,
)
from .runtime import (
    init_disabled_wandb,
    install_optional_import_stubs,
    set_deterministic,
    setup_import_paths,
)

logger = logging.getLogger(__name__)

TARGET_MODULES: tuple[str, ...] = ("q_proj", "k_proj", "v_proj")
# Sakana's published 479/11 split shares families across train and dev
# (mmmlu, mnli, qasc), so it only supports replication. The family-disjoint
# split (402 train / 28 dev / 41 held out over 145 / 18 / 18 families, zero
# train/dev family overlap) is the primary transfer gate for `muat_probes`.
SPLIT_ROLES: dict[str, str] = {
    "published": "replication_only",
    "clean_family_disjoint": "primary_transfer_gate",
}
BACKBONE_MEDIA = (MEDIUM_PASSIVE_BACKBONE, MEDIUM_MUAT_PROBES)
GTE_DERIVED_MEDIA = (MEDIUM_GTE, MEDIUM_SHUFFLED, MEDIUM_CONSTANT)


@dataclass(frozen=True)
class ReconConfig:
    """Hyperparameters shared by every medium in one run."""

    media: tuple[str, ...]
    loss_mode: str
    split_mode: str
    epochs: int
    seed: int
    regime: str = REGIME_DESCRIPTIONS_ONLY
    lr: float = 1e-3
    warmup_frac: float = 0.1
    n_tasks_per_batch: int = 4
    n_embs_per_sampled_task: int = 1
    hypernet_latent_size: int = 128
    head_in_size: int = 512
    target_modules: tuple[str, ...] = TARGET_MODULES
    base_model_dir: str = MISTRAL_BACKBONE_REPO

    def validate(self) -> None:
        unknown = [m for m in self.media if m not in TRAINED_MEDIA]
        if unknown or not self.media:
            raise ValueError(f"Media must be a non-empty subset of {TRAINED_MEDIA}.")
        if self.loss_mode not in VALID_LOSS_MODES:
            raise ValueError(f"Unsupported loss {self.loss_mode!r}.")
        if self.regime != REGIME_DESCRIPTIONS_ONLY:
            raise ValueError(
                f"Regime {self.regime!r} has no training path; the matched roster "
                f"is defined on {REGIME_DESCRIPTIONS_ONLY!r} conditioning."
            )
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1.")


def parse_media(medium: str) -> tuple[str, ...]:
    """`all` expands to the complete matched roster; otherwise one medium."""
    if medium == "all":
        return TRAINED_MEDIA
    if medium not in TRAINED_MEDIA:
        raise ValueError(f"Unsupported medium {medium!r}; use {TRAINED_MEDIA} or all")
    return (medium,)


def resolve_split(split_doc: Mapping[str, Any], split_mode: str) -> dict[str, Any]:
    """Train / dev task ids and per-task source groups for a split mode."""
    if split_mode == "published":
        pub = split_doc["published_split"]
        train_ids, dev_ids = pub["train_task_ids"], pub["unseen_val_task_ids"]
    elif split_mode == "clean_family_disjoint":
        clean = split_doc["family_disjoint_clean_split"]
        train_ids, dev_ids = clean["train_task_ids"], clean["dev_task_ids"]
    else:
        raise ValueError(f"Unsupported split_mode {split_mode!r}")
    adapters = split_doc["adapters"]
    groups = {t: str(adapters[t]["source_group_id"]) for t in [*train_ids, *dev_ids]}
    return {
        "train": list(train_ids),
        "dev": list(dev_ids),
        "groups": groups,
        "role": SPLIT_ROLES[split_mode],
    }


def build_trainer_args(
    cfg: ReconConfig,
    train_ids: Sequence[str],
    *,
    n_descs: int,
    fit_covariances: Mapping[str, Any] | None,
) -> argparse.Namespace:
    """Upstream `TrainingArguments` defaults with the reconstruction overrides."""
    import dataclasses

    from hyper_llm_modulator.configs import TrainingArguments

    base = {f.name: f.default for f in dataclasses.fields(TrainingArguments)}
    base.update(
        training_task="recon",
        exp_setup="hyper_lora",
        model_dir=cfg.base_model_dir,
        train_ds_names=list(train_ids),
        n_train_ds=len(train_ids),
        n_descs_per_ds=int(n_descs),
        target_modules=list(cfg.target_modules),
        lr=cfg.lr,
        epochs=cfg.epochs,
        warmup_frac=cfg.warmup_frac,
        n_tasks_per_batch=cfg.n_tasks_per_batch,
        n_embs_per_sampled_task=cfg.n_embs_per_sampled_task,
        hypernet_latent_size=cfg.hypernet_latent_size,
        head_in_size=cfg.head_in_size,
        pred_z_score=True,
        factorized=True,
        use_per_task_emb=True,
        use_one_hot_task_emb=False,
        encoder_type="linear",
        mt_lora_path=None,
        seed=cfg.seed,
        skip_eval=True,
        full_eval=False,
        seal_full_eval=True,
        logging_freq=max(1, cfg.epochs),
        muat_loss_mode=cfg.loss_mode,
        muat_fit_covariances=fit_covariances,
    )
    assert_full_eval_sealed(base)
    return argparse.Namespace(**base)


def build_conditioning(
    media: Sequence[str],
    *,
    gte: Mapping[str, Any] | None,
    active: Mapping[str, Any] | None,
    passive: Mapping[str, Any] | None,
    train_ids: Sequence[str],
    seed: int,
) -> dict[str, tuple[dict[str, Any], Any]]:
    """Per medium `(task_embs, frozen_projector_or_None)` for the trainer."""
    out: dict[str, tuple[dict[str, Any], Any]] = {}
    for medium in media:
        if medium in GTE_DERIVED_MEDIA:
            if gte is None:
                raise ValueError(f"{medium} needs gte embeddings.")
            embs, proj = build_medium_embeddings(
                medium, gte, train_tasks=train_ids, seed=seed
            )
            if proj is not None:
                raise ValueError("gte embeddings must already be 1024-D.")
            out[medium] = (embs, None)
            continue
        raw = active if medium == MEDIUM_MUAT_PROBES else passive
        if raw is None:
            raise ValueError(f"{medium} needs frozen-backbone features.")
        _, proj = build_medium_embeddings(medium, raw, train_tasks=train_ids, seed=seed)
        out[medium] = (dict(raw), proj)
    return out


def train_one_medium(
    medium: str,
    *,
    args: argparse.Namespace,
    peft_model: Any,
    train_data: Mapping[str, Any],
    embs: Mapping[str, Any],
    projector: Any,
    device: str,
    save_dir: Path,
) -> tuple[Any, int]:
    import torch

    setup_import_paths()
    install_optional_import_stubs()
    from hyper_llm_modulator.hyper_modulator import create_hypermod
    from hyper_llm_modulator.recon_trainer import train
    from transformers import get_scheduler

    set_deterministic(int(args.seed))
    init_disabled_wandb()
    save_dir.mkdir(parents=True, exist_ok=True)
    n_layers = int(peft_model.config.num_hidden_layers)
    layer_indices = list(range(n_layers))
    hypermod = create_hypermod(
        args, "lora", device, peft_model, layer_indices, PINNED_TASK_EMB_DIM
    )
    if projector is not None:
        hypermod.set_task_emb_projector(projector.to(device))
    hypermod.train()
    n_trainable = sum(p.numel() for p in hypermod.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(hypermod.parameters(), lr=args.lr, weight_decay=1e-3)
    n_tasks = len(args.train_ds_names)
    tasks_per_batch = min(int(args.n_tasks_per_batch), n_tasks)
    n_minibatches = math.ceil(n_tasks / tasks_per_batch)
    n_batches = n_minibatches * int(args.epochs)
    scheduler = get_scheduler(
        "linear",
        optimizer,
        num_warmup_steps=int(args.warmup_frac * n_batches),
        num_training_steps=n_batches,
    )
    task_embs = {t: embs[t].to(device) for t in args.train_ds_names}
    logger.info("[%s] training %d steps (%d params)", medium, n_batches, n_trainable)
    train(
        args,
        hypermod,
        dict(train_data),
        task_embs,
        layer_indices,
        n_batches,
        n_minibatches,
        tasks_per_batch,
        args.n_embs_per_sampled_task,
        optimizer,
        scheduler,
        device,
        str(save_dir),
    )
    hypermod.eval()
    return hypermod, n_trainable


def generate_lora_from_embedding(hypermod: Any, emb: Any, n_layers: int) -> Any:
    """Raw-scale LoRA state dict for one conditioning vector `[1, dim]`."""
    import torch

    device = next(hypermod.parameters()).device
    layer_indices = torch.arange(n_layers, dtype=torch.long, device=device)
    with torch.no_grad():
        enc = hypermod.encode_task_embedding(emb.to(device))["encoded_task_emb"]
        return hypermod.gen_lora(layer_indices, enc.detach())


