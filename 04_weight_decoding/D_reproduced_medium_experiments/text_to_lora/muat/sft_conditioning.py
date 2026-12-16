"""Paired probe extraction and train-only maps into the GTE input space."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .probes import (
    DEFAULT_PROBE_SUFFIXES,
    MEDIUM_MUAT_PROBES_CONCAT,
    MEDIUM_PASSIVE_BACKBONE_CONCAT,
    PINNED_TASK_EMB_DIM,
    build_medium_embeddings,
    deterministic_derangement,
    extract_active_probe_contrast_features,
    extract_passive_backbone_features,
    verify_flop_matched_schedule,
)


def probe_features(
    model: Any, tokenizer: Any, texts: Mapping[str, Sequence[str]]
) -> tuple[dict, dict]:
    """One last-layer tap, four independent suffix blocks, one paired schedule."""
    active, passive, pooled = {}, {}, {}
    schedule, control = [], []
    for task, descriptions in texts.items():
        args = (model, tokenizer, descriptions)
        kwargs = dict(tap_layers=(-1,), concatenate=True, device=model.device)
        contrasts, lengths = extract_active_probe_contrast_features(*args, **kwargs)
        baseline, matched = extract_passive_backbone_features(*args, **kwargs)
        schedule.extend(lengths)
        control.extend(matched)
        active[task], passive[task] = contrasts.cpu(), baseline.cpu()
        pooled[task] = active[task].unflatten(
            -1, (len(DEFAULT_PROBE_SUFFIXES), -1)
        ).mean(1)
    audit = verify_flop_matched_schedule(schedule, control)
    audit["sequence_lengths"] = schedule
    return {
        MEDIUM_MUAT_PROBES_CONCAT: active,
        MEDIUM_PASSIVE_BACKBONE_CONCAT: passive,
        "muat_probes": pooled,
    }, audit


def shuffle(embeddings: Mapping, tasks: Sequence[str], seed: int) -> dict:
    ordered = sorted(tasks)
    perm = deterministic_derangement(len(ordered), seed)
    return {task: embeddings[ordered[i]] for task, i in zip(ordered, perm, strict=True)}


def fit_conditioning(
    split: Mapping, gte: Mapping, raw: Mapping, seed: int
) -> tuple[dict, dict]:
    train = split["train"]
    if any(v.ndim != 2 or v.size(1) != PINNED_TASK_EMB_DIM for v in gte.values()):
        raise ValueError("Expected 1024-dimensional GTE rows.")
    constant, _ = build_medium_embeddings("constant", gte, train_tasks=train)
    embeddings = {
        "gte": gte,
        "constant": constant,
        "shuffled": {
            **shuffle(gte, train, seed),
            **shuffle(gte, split["dev"], seed),
        },
    }
    projectors = {}
    for name, features in raw.items():
        embeddings[name], projectors[name] = build_medium_embeddings(
            name, features, train_tasks=train, seed=seed
        )
    return embeddings, projectors
