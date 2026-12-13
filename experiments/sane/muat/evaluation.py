"""Shared probe panel, split checks and reporting for full-weight experiments."""

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.nn import functional as F

from model_zoo.muat_lib.hyper_tangent_flagship1 import (
    EvalSplitAccessGuard,
    assert_eval_split_access_allowed,
)

COLUMNS = (
    "Paper Published",
    "Upstream Code Repro",
    "Upstream + MUAT Behavioral Probes",
    "Upstream + MUAT Ablations",
)
SPLITS = ("train", "val", "test")
MODES = ("reproduce", "muat", "ablations", "confirmatory")


def seed_all(seed=32):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def panel(size=32, count=96, key="full-weight"):
    """Generate correlated RGB textures without reading any dataset images."""
    rng = torch.Generator().manual_seed(int(digest(key)[:15], 16))
    x = torch.randn(count, 3, 8, 8, generator=rng)
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def check_split(split):
    if split not in SPLITS:
        raise ValueError(split)
    if split == "test":
        assert_eval_split_access_allowed("full-weight test")


def validate_partitions(parts):
    if set(parts) != set(SPLITS) or not all(len(part) for part in parts.values()):
        raise ValueError("Expected three nonempty splits")
    ids = [item for part in parts.values() for item in part]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate subject or split overlap")
    return digest(parts)


def regression(actual, predicted):
    y, p = (np.asarray(x, dtype=float).ravel() for x in (actual, predicted))
    if len(y) < 2 or y.shape != p.shape or not np.isfinite([y, p]).all():
        raise ValueError("Invalid regression inputs")
    ranks = np.ptp(y) > 0 and np.ptp(p) > 0
    return {
        "MAE": float(abs(y - p).mean()),
        "R²": float(1 - ((y - p) ** 2).mean() / y.var()) if np.ptp(y) else None,
        "Kendall τ": float(kendalltau(y, p).statistic) if ranks else None,
        "Spearman ρ": float(spearmanr(y, p).statistic) if ranks else None,
    }


def classification(labels, scores):
    labels, scores = np.asarray(labels), np.asarray(scores)
    if labels.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError("Invalid classification inputs")
    valid = np.ptp(labels, axis=0) > 0
    y, p = labels[:, valid], scores[:, valid]
    return {
        "category accuracy": float(((scores > 0) == labels).mean()),
        "ROC-AUC": float(roc_auc_score(y, p)) if valid.any() else None,
        "mAP": float(average_precision_score(y, p)) if valid.any() else None,
        "eligible classes": int(valid.sum()),
    }


def table(paper, scores, baseline, behavior):
    """Group each metric horizontally and leave unavailable cells explicit."""
    names = sorted(set(paper).union(*(row.keys() for row in scores.values())))
    return {
        metric: dict(
            zip(
                COLUMNS,
                [
                    paper.get(metric),
                    scores.get(baseline, {}).get(metric),
                    scores.get(behavior, {}).get(metric),
                    {
                        arm: values[metric]
                        for arm, values in scores.items()
                        if arm not in (baseline, behavior) and metric in values
                    },
                ],
                strict=True,
            )
        )
        for metric in names
    }


def save_report(folder, name, results):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    data = json.dumps(results, indent=2, allow_nan=False, ensure_ascii=False)
    (folder / f"{name}.json").write_text(data + "\n")
    lines = []
    for section, record in results.items():
        lines.extend(
            [
                f"## {section}",
                "",
                "| Metric | " + " | ".join(COLUMNS) + " |",
                "| --- " * 5 + "|",
            ]
        )
        for metric, row in record["table"].items():
            cells = [
                "—" if value is None else json.dumps(value, ensure_ascii=False)
                for value in row.values()
            ]
            lines.append(f"| {metric} | " + " | ".join(cells) + " |")
        lines.append("")
    (folder / f"{name}.md").write_text("\n".join(lines))


def fit_then_score(fit, score):
    with EvalSplitAccessGuard():
        frozen = fit()
    check_split("test")
    return score(frozen)
