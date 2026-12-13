"""Concept-targeted probe images and output-order-invariant concept fingerprints.

Model-J subjects are fine-tuned on 50 of the 100 CIFAR-100 classes, and their
50-way heads list those classes in an arbitrary order. The probe bank shows each
subject a few training images of every candidate class, and the fingerprint
summarises how confidently and consistently the subject answers each class
without ever reading which output column answered.
"""

import hashlib
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.probex.utils import CIFAR100_ALL_CLASSES
from experiments.sane.muat.evaluation import panel

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PER_CLASS = 4
N_CONCEPTS = len(CIFAR100_ALL_CLASSES)
NOISE_KEY = "noise-concept-control"
RANK_PREFIX = "probex-concept-bank"
FEATURE_NAMES = (
    "max_logit",
    "centered_max_logit",
    "top1_top2_margin",
    "max_prob",
    "neg_entropy",
    "centered_energy",
    "mean_prob_peak",
    "neg_bar_entropy",
)
N_RAW = len(FEATURE_NAMES)
SUMMARY_NAMES = ("top_half_mean", "bottom_half_mean", "half_gap", "mean", "std")


def default_cache_root() -> Path:
    """Scratch folder for the CIFAR-100 archive, overridable for shared caches."""
    configured = os.environ.get("PROBEX_CIFAR100_ROOT")
    if configured:
        return Path(configured)
    return Path(tempfile.gettempdir()) / "probex-cifar100"


def open_cifar100_train(root: Path):
    """Open the official CIFAR-100 training split; the test split is never read."""
    from torchvision.datasets import CIFAR100

    return CIFAR100(root=str(root), train=True, download=True)


def rank_key(class_name: str, dataset_idx: int) -> str:
    text = f"{RANK_PREFIX}:{class_name}:{dataset_idx}"
    return hashlib.sha256(text.encode()).hexdigest()


def select_train_indices(targets, classes, per_class: int) -> dict[str, list[int]]:
    """Pick a fixed, hash-ranked set of training images for every concept."""
    if sorted(classes) != list(CIFAR100_ALL_CLASSES):
        raise ValueError("CIFAR-100 class names do not match Model-J categories")
    targets = np.asarray(targets)
    chosen = {}
    for name in CIFAR100_ALL_CLASSES:
        label = list(classes).index(name)
        candidates = [int(i) for i in np.flatnonzero(targets == label)]
        if len(candidates) < per_class:
            raise ValueError(f"Too few training images for {name}")
        ranked = sorted(candidates, key=lambda i, n=name: rank_key(n, i))
        chosen[name] = ranked[:per_class]
    return chosen


def normalize_images(raw: torch.Tensor, size: int = 224) -> torch.Tensor:
    """Resize uint8 HWC images and apply the Model-J ImageNet normalisation."""
    if raw.dtype != torch.uint8 or raw.ndim != 4 or raw.shape[-1] != 3:
        raise ValueError("Expected uint8 images shaped [N, H, W, 3]")
    x = raw.permute(0, 3, 1, 2).float() / 255.0
    x = F.interpolate(
        x, size=(size, size), mode="bicubic", align_corners=False, antialias=True
    ).clamp(0.0, 1.0)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return ((x - mean) / std).contiguous()


def load_concept_probe_bank(
    per_class: int = PER_CLASS, size: int = 224, cache_root: Path | None = None
) -> tuple[torch.Tensor, dict]:
    """Return [100 * per_class, 3, size, size] concept images and provenance.

    Images are ordered concept by concept in CIFAR100_ALL_CLASSES order, which is
    the order used for the 100 category labels of every Model-J subject.
    """
    if per_class < 1:
        raise ValueError("per_class must be positive")
    root = Path(cache_root) if cache_root is not None else default_cache_root()
    root.mkdir(parents=True, exist_ok=True)
    dataset = open_cifar100_train(root)
    if getattr(dataset, "train", True) is not True:
        raise ValueError("Concept probes must come from the training split")
    chosen = select_train_indices(dataset.targets, dataset.classes, per_class)
    order = [i for name in CIFAR100_ALL_CLASSES for i in chosen[name]]
    raw = np.ascontiguousarray(np.asarray(dataset.data)[order])
    if raw.dtype != np.uint8 or raw.shape[1:] != (32, 32, 3):
        raise ValueError("Unexpected CIFAR-100 pixel layout")
    images = normalize_images(torch.from_numpy(raw.copy()), size)
    metadata = {
        "probe_source": "torchvision_cifar100_train_only",
        "cifar100_test_split_accessed": False,
        "archive_md5": getattr(dataset, "tgz_md5", None),
        "per_class": per_class,
        "n_concepts": N_CONCEPTS,
        "n_images": N_CONCEPTS * per_class,
        "image_size": size,
        "resize": "bicubic_antialias",
        "normalization": {"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
        "raw_pixels_sha256": hashlib.sha256(raw.tobytes()).hexdigest(),
        "selected_train_indices": chosen,
    }
    return images, metadata


def noise_concept_panel(size: int = 224, count: int = N_CONCEPTS * PER_CLASS):
    """Blurred noise images grouped like the concept bank, as a control."""
    return panel(size, count=count, key=NOISE_KEY)


def _entropy_gap(p: torch.Tensor, log_k: float) -> torch.Tensor:
    return log_k + (p * p.clamp_min(1e-12).log()).sum(dim=-1)


def raw_concept_features(
    logits: torch.Tensor, n_concepts: int = N_CONCEPTS, per_class: int = PER_CLASS
) -> torch.Tensor:
    """Eight per-concept statistics invariant to any reordering of outputs.

    Statistics are accumulated in float64 so that reordering outputs, which
    only changes summation order, leaves the stored float32 values unchanged.
    """
    if logits.ndim != 2 or logits.size(0) != n_concepts * per_class:
        raise ValueError("Expected logits shaped [n_concepts * per_class, K]")
    if logits.size(1) < 2 or not logits.isfinite().all():
        raise ValueError("Expected finite logits with at least two outputs")
    z = logits.double().reshape(n_concepts, per_class, -1)
    p = torch.softmax(z, dim=-1)
    log_k = math.log(z.size(-1))
    top = z.max(dim=-1).values
    center = z.mean(dim=-1)
    top2 = z.topk(2, dim=-1).values
    p_bar = p.mean(dim=1)
    features = [
        top.mean(dim=-1),
        (top - center).mean(dim=-1),
        (top2[..., 0] - top2[..., 1]).mean(dim=-1),
        p.max(dim=-1).values.mean(dim=-1),
        _entropy_gap(p, log_k).mean(dim=-1),
        (torch.logsumexp(z, dim=-1) - center).mean(dim=-1),
        p_bar.max(dim=-1).values,
        _entropy_gap(p_bar, log_k),
    ]
    return torch.stack(features, dim=-1)


def concept_fingerprint(
    logits: torch.Tensor, n_concepts: int = N_CONCEPTS, per_class: int = PER_CLASS
) -> torch.Tensor:
    """Return [n_concepts, 16]: raw statistics plus a per-checkpoint z-score.

    The z-score uses only this checkpoint's own concept responses, which removes
    temperature differences between architectures without labels or peers.
    """
    raw = raw_concept_features(logits, n_concepts, per_class)
    mean = raw.mean(dim=0, keepdim=True)
    std = raw.std(dim=0, unbiased=False, keepdim=True)
    return torch.cat([raw, (raw - mean) / (std + 1e-6)], dim=-1).float()


def accuracy_summary_features(fingerprints: torch.Tensor) -> torch.Tensor:
    """Summarise [N, C, 16] fingerprints as [N, 40] capability features.

    Every statistic is computed from values sorted across concepts, so the
    result does not depend on which concept index holds which response.
    """
    if fingerprints.ndim != 3 or fingerprints.size(-1) < N_RAW:
        raise ValueError("Expected fingerprints shaped [N, concepts, 16]")
    raw = fingerprints[..., :N_RAW].double()
    ordered = raw.sort(dim=1, descending=True).values
    half = ordered.size(1) // 2
    if half < 1:
        raise ValueError("Need at least two concepts")
    top = ordered[:, :half].mean(dim=1)
    bottom = ordered[:, half:].mean(dim=1)
    mean = ordered.mean(dim=1)
    std = ordered.std(dim=1, unbiased=False)
    stats = torch.stack([top, bottom, top - bottom, mean, std], dim=-1)
    return stats.flatten(1).float()
