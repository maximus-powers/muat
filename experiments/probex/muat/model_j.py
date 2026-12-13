"""Deterministic, bounded Model-J streaming from the official parquet splits."""

import ast
import functools
import hashlib
import http.client
import io
import json
import os
import re
import tempfile
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file

from experiments.probex.layer_names import RESNET, VIT
from experiments.probex.muat.concept_probes import (
    N_CONCEPTS,
    NOISE_KEY,
    PER_CLASS,
    concept_fingerprint,
    load_concept_probe_bank,
    noise_concept_panel,
)
from experiments.probex.utils import CIFAR100_ALL_CLASSES
from experiments.sane.muat.evaluation import check_split, digest, panel

REVISION = "2fcce061f5da34b7edcf2b38770287cde4b23bd3"
HUB = "https://huggingface.co"
LAYERS = {"ResNet": RESNET[59], "DINO": VIT[59]}
COUNTS = {"train": 96, "val": 24, "test": 40}
LIMIT = 512 * 1024**2
PARQUET_LIMIT = 8 * 1024**2
RETRIES = 6


def _hf_headers(url):
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token and str(url).startswith(HUB):
        return {"Authorization": f"Bearer {token.strip()}"}
    return None


def _retry_delay(exc, attempt):
    if isinstance(exc, urllib.error.HTTPError):
        header = exc.headers.get("Retry-After") if exc.headers else None
        if header and header.isdigit():
            return min(float(header), 60.0)
    return min(2.0**attempt, 30.0)


def _retryable(exc):
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in (408, 429, 500, 502, 503, 504)
    return isinstance(
        exc, (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError)
    )


def read_url_bytes(url, timeout=60, max_bytes=PARQUET_LIMIT):
    headers = _hf_headers(url)
    for attempt in range(RETRIES):
        try:
            target = urllib.request.Request(url, headers=headers) if headers else url
            with urllib.request.urlopen(target, timeout=timeout) as response:
                chunks, total = [], 0
                while chunk := response.read(2**18):
                    total += len(chunk)
                    if total > max_bytes:
                        raise ValueError(f"Response exceeds {max_bytes} bytes")
                    chunks.append(chunk)
                return b"".join(chunks)
        except Exception as exc:
            if attempt + 1 >= RETRIES or not _retryable(exc):
                raise
            time.sleep(_retry_delay(exc, attempt))
    raise RuntimeError("Unreachable")


@dataclass
class Fold:
    weights: torch.Tensor
    responses: torch.Tensor
    categories: torch.Tensor
    accuracy: torch.Tensor
    manifest: list[dict]
    concept_responses: torch.Tensor | None = None
    noise_concept_responses: torch.Tensor | None = None
    probe_metadata: dict | None = None


def select(rows, family, split, count):
    """Stratify by tree and official split, ranking solely on repository IDs."""
    check_split(split)
    if family not in LAYERS or not 0 < count <= len(rows):
        raise ValueError("Invalid tree or stratum size")
    seen = set()
    for row in rows:
        repo = row["hf_model_id"]
        if (
            row["split"] != split
            or row["subset"] != family
            or not re.fullmatch(rf"ProbeX/Model-J__{family}__model_idx_\d+", repo)
            or repo in seen
        ):
            raise ValueError("Unexpected Model-J row")
        seen.add(repo)
    return sorted(rows, key=lambda r: digest([REVISION, r["hf_model_id"]]))[:count]


def parquet_rows(family, split):
    import pyarrow.parquet as pq

    check_split(split)
    path = f"{family}/{split}-00000-of-00001.parquet"
    url = f"{HUB}/datasets/ProbeX/Model-J/resolve/{REVISION}/{path}"
    raw = read_url_bytes(url, timeout=60, max_bytes=PARQUET_LIMIT)
    return pq.read_table(io.BytesIO(raw)).to_pylist()


def official_rows(family, split):
    rows = parquet_rows(family, split)
    return select(rows, family, split, COUNTS[split])


def categories(raw):
    chosen = ast.literal_eval(raw)
    if len(chosen) != 50 or len(set(chosen)) != 50:
        raise ValueError("Expected 50 distinct CIFAR-100 classes")
    y = torch.zeros(100)
    for name in chosen:
        y[CIFAR100_ALL_CLASSES.index(name)] = 1
    return y


def download(url, destination, size, expected):
    if not 0 < size <= LIMIT:
        raise ValueError("Model exceeds scratch limit")
    headers = _hf_headers(url)
    for attempt in range(RETRIES):
        try:
            checksum = hashlib.sha256()
            target = urllib.request.Request(url, headers=headers) if headers else url
            with urllib.request.urlopen(target, timeout=180) as response:
                with destination.open("wb") as out:
                    while chunk := response.read(2**20):
                        if out.tell() + len(chunk) > size:
                            raise ValueError("Unexpected model length")
                        checksum.update(chunk)
                        out.write(chunk)
            if destination.stat().st_size != size or checksum.hexdigest() != expected:
                raise ValueError("Model digest mismatch")
            return
        except Exception as exc:
            destination.unlink(missing_ok=True)
            if attempt + 1 >= RETRIES or not _retryable(exc):
                raise
            time.sleep(_retry_delay(exc, attempt))


def matrix(weight, family):
    """Mirror ModelsDatasetDiscriminative's convolution layout exactly."""
    w = weight.squeeze()
    if family == "ResNet" and w.ndim == 4:
        w = w.reshape(-1, w.shape[0]).squeeze()
    if w.ndim != 2:
        raise ValueError("Expected a matrix at layer 59")
    return w.float().cpu().clone()


@torch.no_grad()
def extract(model, state, layer, family, images, device):
    if any("lora" in k.lower() or "adapter" in k.lower() for k in state):
        raise ValueError("Expected a complete discriminative model")
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    response = generic_response(model, images, device)
    return matrix(state[layer], family), response


@torch.no_grad()
def generic_response(model, images, device):
    logits = []
    for x in images.split(16):
        output = model(x.to(device))
        logits.append(getattr(output, "logits", output).float().cpu())
    # Classifier output order varies among independently fine-tuned models.
    response = torch.cat(logits).sort(dim=-1).values
    if not response.isfinite().all():
        raise ValueError("Nonfinite panel responses")
    return response


@torch.no_grad()
def fingerprint(model, images, device, batch=32):
    """Concept fingerprint of one subject on a grouped probe bank."""
    model.to(device).eval()
    logits = []
    for x in images.split(batch):
        output = model(x.to(device))
        logits.append(getattr(output, "logits", output).float().cpu())
    per_class = len(images) // N_CONCEPTS
    if per_class < 1 or per_class * N_CONCEPTS != len(images):
        raise ValueError("Probe bank must hold the same count for every concept")
    return concept_fingerprint(torch.cat(logits), N_CONCEPTS, per_class)


@torch.no_grad()
def extract_all(model, state, layer, family, images, banks, device):
    """Weights, generic panel responses and every bank's fingerprint at once."""
    weight, response = extract(model, state, layer, family, images, device)
    prints = {name: fingerprint(model, x, device) for name, x in banks.items()}
    return weight, response, prints


@functools.lru_cache(maxsize=1)
def probe_banks(per_class=PER_CLASS, size=224):
    """Concept images and the matched noise control, built once per process."""
    concept, metadata = load_concept_probe_bank(per_class, size)
    noise = noise_concept_panel(size, count=len(concept))
    metadata = {
        **metadata,
        "noise_control": {"key": NOISE_KEY, "count": len(noise), "size": size},
    }
    return {"concept": concept, "noise": noise}, metadata


@contextmanager
def verified_subject(row):
    from transformers import (
        ResNetConfig,
        ResNetForImageClassification,
        ViTConfig,
        ViTForImageClassification,
    )

    repo, family = row["hf_model_id"], row["subset"]
    info = json.loads(
        read_url_bytes(f"{HUB}/api/models/{repo}?blobs=true", timeout=60)
    )
    revision = info["sha"]
    files = {f["rfilename"]: f for f in info["siblings"]}
    lfs = files["model.safetensors"]["lfs"]
    prefix = f"{HUB}/{repo}/resolve/{revision}"
    config = json.loads(read_url_bytes(f"{prefix}/config.json", timeout=60))
    cls, cfg = {
        "ResNet": (ResNetForImageClassification, ResNetConfig),
        "DINO": (ViTForImageClassification, ViTConfig),
    }[family]
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        path = Path(tmp) / "model.safetensors"
        download(f"{prefix}/{path.name}", path, lfs["size"], lfs["sha256"])
        record = {"id": repo, "revision": revision, "sha256": lfs["sha256"]}
        yield cls(cfg.from_dict(config)), load_file(path), record


def read_subject(row, images, device, banks=None):
    family = row["subset"]
    with verified_subject(row) as (model, state, record):
        w, response, prints = extract_all(
            model, state, LAYERS[family], family, images, banks or {}, device
        )
    return w, response, prints, record


def load_fold(family, split, device, concepts=True):
    """Download each subject once and read every probe set from that copy."""
    rows = official_rows(family, split)
    images = panel(224)
    banks, metadata = probe_banks() if concepts else ({}, None)
    samples = [read_subject(row, images, device, banks) for row in rows]
    weights, responses, prints, manifest = zip(*samples, strict=True)

    def stacked(name):
        return torch.stack([p[name] for p in prints]) if concepts else None

    return Fold(
        torch.stack(weights),
        torch.stack(responses),
        torch.stack([categories(r["dataset_chosen_targets"]) for r in rows]),
        torch.tensor([r["best_checkpoint_test_accuracy"] for r in rows]),
        list(manifest),
        concept_responses=stacked("concept"),
        noise_concept_responses=stacked("noise"),
        probe_metadata=dict(metadata) if concepts else None,
    )
