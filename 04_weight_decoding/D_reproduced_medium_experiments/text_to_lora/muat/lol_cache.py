"""Pinned Lots-of-LoRAs adapter cache, oracle-dir layout, and conditioning caches.

- Downloads `adapter_config.json` + `adapter_model.safetensors` for every task
  at the exact `hf_commit_sha` recorded in `splits/lots_of_loras_490.json`
  (12 parallel workers, idempotent via a per-revision completion marker, and
  checked against the recorded `adapter_config_sha256`).
- Lays the cached adapters out as `train_outputs/sft/oracle_lora/<task>/`, the
  directory structure the vendored `get_target_lora_dirs` scans.
- Builds and caches the per-medium raw conditioning features on identical
  pre-clipped description spans, plus SNI examples used for the fit-only
  covariance and the answer-only dev KL.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .probes import (
    GTE_REMOTE_CODE_REVISION,
    GTE_TEXT_ENCODER_REPO,
    GTE_TEXT_ENCODER_REVISION,
    clip_condition_text_shared_span,
    extract_active_probe_contrast_features,
    extract_passive_backbone_features,
    verify_flop_matched_schedule,
)
from .runtime import (
    EXPERIMENT_ROOT,
    pin_gte_encoder_revision,
    sha256_file,
    stable_digest,
    write_json_atomic,
)

logger = logging.getLogger(__name__)

ADAPTER_FILES: tuple[str, ...] = ("adapter_config.json", "adapter_model.safetensors")
LOL_PROMPT_TEMPLATE = "{task_def}\n\n{problem}"
_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")


def download_lots_of_loras(
    split_doc: Mapping[str, Any],
    cache_root: Path,
    *,
    task_ids: Sequence[str] | None = None,
    max_workers: int = 12,
) -> dict[str, Path]:
    """Fetch pinned adapters into `cache_root/lots_of_loras/<task>/<sha>/`."""
    from huggingface_hub import hf_hub_download

    adapters = split_doc["adapters"]
    targets = sorted(task_ids if task_ids is not None else adapters)

    def _fetch(task: str) -> tuple[str, Path, str]:
        meta = adapters[task]
        sha = str(meta["hf_commit_sha"])
        if not _SHA40_RE.fullmatch(sha):
            raise ValueError(f"{task}: unpinned adapter revision {sha!r}")
        dest = cache_root / "lots_of_loras" / task / sha
        marker = dest / "COMPLETE.json"
        if marker.is_file():
            return task, dest, "cached"
        for fname in ADAPTER_FILES:
            hf_hub_download(
                repo_id=str(meta["repo_id"]),
                filename=fname,
                revision=sha,
                local_dir=str(dest),
            )
        digests = {f: sha256_file(dest / f) for f in ADAPTER_FILES}
        expected = meta.get("adapter_config_sha256")
        if expected and digests["adapter_config.json"] != expected:
            raise ValueError(
                f"{task}: adapter_config.json sha256 {digests['adapter_config.json']}"
                f" != recorded {expected}"
            )
        write_json_atomic(
            marker,
            {"repo_id": meta["repo_id"], "revision": sha, "sha256": digests},
        )
        return task, dest, "downloaded"

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        fetched = list(pool.map(_fetch, targets))
    n_new = sum(1 for _, _, status in fetched if status == "downloaded")
    logger.info("Lots-of-LoRAs cache: %d tasks (%d new)", len(fetched), n_new)
    return {task: path for task, path, _ in fetched}


def materialize_oracle_dirs(
    work_dir: Path,
    adapter_dirs: Mapping[str, Path],
    *,
    base_model_dir: str,
) -> Path:
    """Expose cached adapters as vendored oracle-LoRA run directories."""
    import yaml

    root = work_dir / "train_outputs" / "sft" / "oracle_lora"
    root.mkdir(parents=True, exist_ok=True)
    for task, src in sorted(adapter_dirs.items()):
        dest = root / task
        dest.mkdir(exist_ok=True)
        for fname in ADAPTER_FILES:
            link = dest / fname
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to((src / fname).resolve())
        args = {"model_dir": base_model_dir, "train_ds_names": [task]}
        (dest / "args.yaml").write_text(yaml.safe_dump(args), encoding="utf-8")
    return root


def load_task_descriptions(
    task_ids: Sequence[str],
    *,
    n_descs: int,
    root: Path = EXPERIMENT_ROOT,
) -> dict[str, list[str]]:
    """Read the first `n_descs` vendored descriptions for each task."""
    import yaml

    out: dict[str, list[str]] = {}
    for task in task_ids:
        meta_path = root / "tasks" / task / "metadata.yaml"
        meta = yaml.safe_load(meta_path.read_text(encoding="utf-8"))
        descs = [str(d) for d in meta.get("descriptions") or []][:n_descs]
        if len(descs) < n_descs:
            raise ValueError(f"{task}: only {len(descs)} < {n_descs} descriptions.")
        out[task] = descs
    return out


def clip_descriptions(
    descs_by_task: Mapping[str, Sequence[str]],
    tokenizers: Sequence[Any],
) -> dict[str, list[str]]:
    """Clip every description to one span shared by all conditioning media."""
    return {
        task: [clip_condition_text_shared_span(d, tokenizers) for d in descs]
        for task, descs in descs_by_task.items()
    }


def _cached_tensor_dict(
    path: Path, build: Callable[[], dict[str, Any]]
) -> dict[str, Any]:
    import torch

    if path.is_file():
        return torch.load(path, map_location="cpu", weights_only=True)
    value = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(value, tmp)
    tmp.replace(path)
    return value


def gte_embeddings(
    clipped: Mapping[str, Sequence[str]],
    cache_dir: Path,
    *,
    device: str,
    read_cache: Path | None = None,
) -> dict[str, Any]:
    """Upstream `gte-large-en-v1.5` CLS embeddings via the vendored `embed_texts`."""
    key = stable_digest(
        {
            "repo": GTE_TEXT_ENCODER_REPO,
            "revision": GTE_TEXT_ENCODER_REVISION,
            "code_revision": GTE_REMOTE_CODE_REVISION,
            "texts": clipped,
        }
    )

    def _build() -> dict[str, Any]:
        pin_gte_encoder_revision()
        from hyper_llm_modulator.utils.model_loading import get_emb_model_and_fns
        from hyper_llm_modulator.utils.utils import embed_texts

        model, tok, fmt_fn, pool_fn = get_emb_model_and_fns(
            GTE_TEXT_ENCODER_REPO, device
        )
        out = {
            task: embed_texts(list(d), model, tok, fmt_fn, pool_fn, device).cpu()
            for task, d in clipped.items()
        }
        del model
        return out

    path = cache_dir / f"gte_{key}.pt"
    if read_cache is not None and (read_cache / path.name).is_file():
        import torch

        return torch.load(read_cache / path.name, map_location="cpu", weights_only=True)
    return _cached_tensor_dict(path, _build)


def backbone_features(
    model: Any,
    tokenizer: Any,
    clipped: Mapping[str, Sequence[str]],
    cache_dir: Path,
    *,
    tap_layers: Sequence[int],
    model_id: str,
    device: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Active probe-contrast and FLOP-matched passive features on frozen weights.

    Returns `(active, passive, schedule_audit)`; both feature dicts are cached
    together so the FLOP-parity audit always describes the cached tensors.
    """
    import torch

    key = stable_digest(
        {"model": model_id, "taps": list(tap_layers), "texts": clipped}
    )
    path = cache_dir / f"backbone_{key}.pt"

    def _build() -> dict[str, Any]:
        active: dict[str, Any] = {}
        passive: dict[str, Any] = {}
        act_counts: list[int] = []
        pas_counts: list[int] = []
        for task, descs in clipped.items():
            feats, counts = extract_active_probe_contrast_features(
                model, tokenizer, list(descs), tap_layers=tap_layers, device=device
            )
            active[task] = feats.cpu()
            act_counts.extend(counts)
            feats, counts = extract_passive_backbone_features(
                model, tokenizer, list(descs), tap_layers=tap_layers, device=device
            )
            passive[task] = feats.cpu()
            pas_counts.extend(counts)
        audit = verify_flop_matched_schedule(act_counts, pas_counts)
        return {
            "active": active,
            "passive": passive,
            "audit": torch.tensor([audit["n_passes"], audit["total_tokens"]]),
        }

    bundle = _cached_tensor_dict(path, _build)
    n_passes, total_tokens = (int(x) for x in bundle["audit"].tolist())
    audit = {"n_passes": n_passes, "total_tokens": total_tokens, "matched": True}
    return dict(bundle["active"]), dict(bundle["passive"]), audit


def load_lol_examples(
    dataset_id: str,
    task_id: str,
    *,
    split: str,
    n_examples: int,
    cache_dir: Path,
) -> list[dict[str, str]]:
    """Stream `n_examples` SNI rows and format them with Sakana's LoL template."""
    cache_path = cache_dir / f"{task_id}_{split}_{n_examples}.json"
    if cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))["examples"]
    import datasets
    from hyper_llm_modulator.utils import get_preprocessing_fn

    preprocess = get_preprocessing_fn(task_id)
    rows = datasets.load_dataset(dataset_id, split=split, streaming=True)
    examples: list[dict[str, str]] = []
    for row in rows:
        try:
            item = preprocess(dict(row))
        except (IndexError, KeyError):
            continue
        if not str(item["answer"]).strip():
            continue
        examples.append(
            {
                "prompt": LOL_PROMPT_TEMPLATE.format(**item),
                "answer": str(item["answer"]),
            }
        )
        if len(examples) >= n_examples:
            break
    if not examples:
        raise RuntimeError(f"{task_id}: no usable rows in {dataset_id}:{split}.")
    write_json_atomic(
        cache_path,
        {"dataset_id": dataset_id, "split": split, "examples": examples},
    )
    return examples


def render_user_prompt(tokenizer: Any, text: str) -> str:
    """Chat-format a single user turn and drop a leading BOS string."""
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
    )
    bos = getattr(tokenizer, "bos_token", None) or ""
    if bos and rendered.startswith(bos):
        rendered = rendered[len(bos) :]
    return rendered


def fit_covariances(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    n_layers: int,
    target_modules: Sequence[str],
    device: str,
    max_tokens: int = 512,
) -> dict[str, Any]:
    """Fit-only `Sigma_fit` per layer for modules fed by the attention input.

    `q_proj`, `k_proj`, and `v_proj` read the same normalized hidden state, so
    one accumulator per layer (hooked on `q_proj`) serves all three.
    """
    import torch

    from .losses import ActivationCovarianceAccumulator

    unsupported = set(target_modules) - {"q_proj", "k_proj", "v_proj"}
    if unsupported:
        raise ValueError(f"Shared-input covariance does not cover {unsupported}.")
    paths = [f"model.layers.{layer}.self_attn.q_proj" for layer in range(n_layers)]
    with ActivationCovarianceAccumulator(model, paths) as acc, torch.no_grad():
        for text in texts:
            ids = tokenizer(
                text, return_tensors="pt", truncation=True, max_length=max_tokens
            )["input_ids"].to(device)
            model(input_ids=ids, use_cache=False)
    covs = acc.covariances()
    stacked = torch.stack([covs[p] for p in paths], dim=0).to(device)
    return {module: stacked for module in target_modules}
