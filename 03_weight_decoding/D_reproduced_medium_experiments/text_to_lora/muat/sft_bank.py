"""Shared, train-fitted conditioning and tokenized examples for SFT."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from weight_decoding.behavioral_probes import (
    SubspaceConsistentProjector,
    clip_condition,
    conditioning_text,
    extract_behavioral_probe_features,
    extract_matched_passive_features,
)

from .lol_cache import gte_embeddings, load_task_descriptions
from .probes import (
    DEFAULT_PROBE_SUFFIXES,
    GTE_TEXT_ENCODER_REPO,
    GTE_TEXT_ENCODER_REVISION,
    MISTRAL_BACKBONE_REPO,
    SFT_V03_TRAINED_MEDIA,
    verify_flop_matched_schedule,
)
from .runtime import (
    EXPERIMENT_ROOT,
    free_cuda,
    set_deterministic,
    sha256_file,
    write_json_atomic,
)
from .sft_conditioning import fit_conditioning
from .sft_data import encode_response, load_rows, partition
from .sft_steps import save_atomic
from .sft_training import MODULES, dev_scores

PROBES = SFT_V03_TRAINED_MEDIA[1:4]
MANIFEST = "conditioning_manifest.json"
INPUTS = "conditioning_inputs.pt"
ORIGIN = "origin_dev.json"


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def settings(regime: str, **options: Any) -> dict:
    kind = {"descriptions_only": "descriptions", "support_examples": "support"}
    if regime not in kind:
        raise ValueError("Invalid SFT regime.")
    root = EXPERIMENT_ROOT.parents[1] / "weight-decoding" / "configs"
    path = root / f"t2l_sft_v03_{kind[regime]}.json"
    config = json.loads(path.read_text())
    if (
        config["regime"] != regime
        or not config["hierarchical_sampling"]
        or not config["equally_weight_sample"]
        or config["use_rslora"]
        or config["weight_decay"] != 1e-3
        or config["tap_layers"] != [-16, -8, -1]
        or not config["include_predictive_summary"]
        or config["probe_mode"] != "v03_multilayer"
    ):
        raise ValueError("Inconsistent conditioning recipe.")
    return {**config, **options}


def peft_config() -> Any:
    from hyper_llm_modulator.utils.model_loading import get_peft_config

    return get_peft_config(
        MISTRAL_BACKBONE_REPO,
        "lora",
        target_modules=list(MODULES),
        r=8,
        lora_alpha=16,
        use_rslora=False,
    )


def backbone(seed: int, pad: int, revision: str | None = None) -> Any:
    import torch
    from hyper_llm_modulator.utils.model_loading import get_model

    set_deterministic(seed)
    model = get_model(
        MISTRAL_BACKBONE_REPO,
        train=False,
        requires_grad=False,
        peft_config=peft_config(),
        use_flash_attn=False,
        dtype=torch.bfloat16,
        model_kwargs={
            "attn_implementation": "sdpa",
            "use_cache": False,
            "revision": revision,
        },
    )
    model.config.pad_token_id = pad
    return model.requires_grad_(False).eval()


def tokenizers(revision: str | None = None) -> tuple:
    from hyper_llm_modulator.utils.model_loading import get_tokenizer
    from transformers import AutoTokenizer

    return (
        AutoTokenizer.from_pretrained(
            GTE_TEXT_ENCODER_REPO, revision=GTE_TEXT_ENCODER_REVISION
        ),
        get_tokenizer(
            MISTRAL_BACKBONE_REPO, tokenizer_kwargs={"revision": revision}, train=True
        ),
    )


def shared_spans(texts: Mapping, support: Mapping, toks: tuple) -> tuple[dict, dict]:
    spans, full = {}, {}
    for task, rows in texts.items():
        spans[task] = [clip_condition(d, toks, support.get(task)) for d in rows]
        full[task] = [conditioning_text(*pair) for pair in spans[task]]
    return spans, full


def probe_features(
    model: Any,
    tokenizer: Any,
    spans: Mapping,
    config: Mapping,
) -> tuple[dict, dict]:
    """Read both active variants from the same forwards, including support."""
    import torch

    raw = {name: {} for name in PROBES}
    schedule, control = [], []
    width = model.config.hidden_size
    count = len(DEFAULT_PROBE_SUFFIXES)
    with model.disable_adapter():
        for task, rows in spans.items():
            descriptions, demos = zip(*rows, strict=True)
            kwargs = dict(
                support_examples=demos if demos[0] is not None else None,
                probe_suffixes=DEFAULT_PROBE_SUFFIXES,
                batch_pairs=config["batch_pairs"],
                probe_mode=config["probe_mode"],
                tap_layers=tuple(config["tap_layers"]),
                include_predictive_summary=config["include_predictive_summary"],
            )
            args = (model, tokenizer, descriptions)
            active, lengths = extract_behavioral_probe_features(*args, **kwargs)
            passive, matched = extract_matched_passive_features(*args, **kwargs)
            schedule.extend(lengths)
            control.extend(matched)
            active = active.cpu()
            raw["muat_probes"][task] = active
            raw["passive_backbone"][task] = passive.cpu()
            end = count * (3 * width + 64)
            suffixes = active[:, :end].reshape(len(rows), count, -1)
            last = suffixes[:, :, 2 * width : 3 * width].flatten(1)
            raw["muat_probes_lastlayer"][task] = torch.cat(
                [last, active[:, end:]], dim=-1
            )
    audit = verify_flop_matched_schedule(schedule, control)
    audit["sequence_lengths"] = schedule
    return raw, audit


def _pack(rows: list) -> tuple:
    import torch

    data = [r[key] for r in rows for key in ("input_ids", "labels")]
    lengths = [len(r["input_ids"]) for r in rows]
    return torch.tensor([v for seq in data for v in seq], dtype=torch.int32), lengths


def unpack(packed: Mapping) -> dict:
    examples = {}
    for task, (data, lengths) in packed.items():
        examples[task] = []
        start = 0
        for n in lengths:
            ids, labels = data[start : start + 2 * n].view(2, n).tolist()
            examples[task].append({"input_ids": ids, "labels": labels})
            start += 2 * n
    return examples


def build_bank(
    bank: Path,
    cache: Path,
    split: Mapping,
    adapters: Mapping,
    config: Mapping,
    on_commit: Callable,
) -> dict:
    import torch
    from huggingface_hub import HfApi

    seed = config["seed"]
    revision = HfApi().model_info(MISTRAL_BACKBONE_REPO).sha
    toks = tokenizers(revision)
    rows = load_rows(split, adapters, cache / "sft_rows", bank)
    examples, support = partition(
        rows, split, support=config["regime"] == "support_examples"
    )
    del rows
    encoded = {
        task: [encode_response(toks[1], r["prompt"], r["answer"]) for r in items]
        for task, items in examples.items()
    }
    texts = load_task_descriptions(split["train"], n_descs=config["n_descs"])
    texts.update(load_task_descriptions(split["dev"], n_descs=1))
    spans, full = shared_spans(texts, support, toks)
    with torch.no_grad():
        gte = gte_embeddings(full, cache / "task_embeddings", device="cuda")
    inputs, _ = fit_conditioning(split, gte, {}, seed)
    free_cuda()
    pad = toks[1].pad_token_id
    model = backbone(seed, pad, revision)
    raw, audit = probe_features(model, toks[1], spans, config)
    origin, _ = dev_scores(model, split["dev"], encoded)
    del model
    free_cuda()
    write_json_atomic(bank / ORIGIN, {"task_nll": origin})
    ranks = {}
    for name, features in raw.items():
        train = torch.cat([features[t] for t in split["train"]])
        proj = SubspaceConsistentProjector.fit_train_only(
            train, **{k: config[k] for k in ("ridge", "svd_tol", "eps")}
        )
        ranks[name] = int(proj.effective_rank)
        save_atomic(proj.state_dict(), bank / "projectors" / f"{name}.pt")
        tasks = list(features)
        projected = proj(torch.cat(list(features.values())))
        chunks = projected.split([len(features[t]) for t in tasks])
        inputs[name] = dict(zip(tasks, chunks, strict=True))
        del proj, train
    packed = {t: _pack(items) for t, items in encoded.items()}
    save_atomic({"conditioning": inputs, "examples": packed}, bank / INPUTS)
    files = [INPUTS, ORIGIN, "dataset_revisions.json"]
    files.extend(f"projectors/{name}.pt" for name in PROBES)
    manifest = {
        "config": config,
        "config_sha256": digest([config, split]),
        "gte_revision": GTE_TEXT_ENCODER_REVISION,
        "backbone_revision": revision,
        "pad_token_id": pad,
        "audit": audit,
        "effective_rank": ranks,
        "support_tasks": len(support),
        "texts_sha256": digest(full),
        "sha256": {name: sha256_file(bank / name) for name in files},
    }
    write_json_atomic(bank / MANIFEST, manifest)
    on_commit()
    return manifest


def read_manifest(bank: Path, split: Mapping, config: Mapping) -> dict | None:
    path = bank / MANIFEST
    if not path.is_file():
        if (bank.parent / "arms").exists():
            raise ValueError("Existing arms require their original conditioning bank.")
        return None
    manifest = json.loads(path.read_text())
    if manifest["config"] != config or manifest["config_sha256"] != digest(
        [config, split]
    ):
        raise ValueError("Conditioning bank split or configuration mismatch.")
    files = [INPUTS, ORIGIN, "dataset_revisions.json"]
    files.extend(f"projectors/{name}.pt" for name in PROBES)
    if any(not (bank / name).is_file() for name in files):
        if (bank.parent / "arms").exists():
            raise ValueError("Incomplete committed conditioning bank.")
        return None
    return manifest


def load_artifact(bank: Path, manifest: Mapping, name: str) -> Any:
    import torch

    path = bank / name
    if sha256_file(path) != manifest["sha256"][name]:
        raise ValueError(f"Changed bank file {name}.")
    return torch.load(path, map_location="cpu", weights_only=True)
