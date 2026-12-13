"""Pooled out-of-family predictions, conditional controls and permutation tests."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

from behavioral_fingerprinting import BANK_VERSION, SEED


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False, sort_keys=True))
    tmp.replace(path)


def rho(a, b):
    import numpy as np
    from scipy.stats import rankdata

    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def regression(y, pred, baseline=None):
    import numpy as np

    y = np.asarray(y)
    metrics = {"n": len(y), "rho": rho(y, pred)}
    if not len(y):
        return metrics
    err = float(np.sum((y - pred) ** 2))
    total = float(np.sum((y - y.mean()) ** 2))
    metrics["r2"] = 1 - err / total if total else None
    if baseline is not None:
        base = float(np.sum((y - baseline) ** 2))
        metrics["partial_r2"] = 1 - err / base if base else None
        ref = rho(y, baseline)
        metrics["size_rho"] = ref
        metrics["delta_rho"] = (
            metrics["rho"] - ref if None not in (metrics["rho"], ref) else None
        )
    return metrics


def classify(labels, scores, classes):
    import numpy as np
    from scipy.stats import rankdata

    auc = {}
    labels = np.asarray(labels)
    for i, name in enumerate(classes):
        positive = labels == name
        if positive.any() and (~positive).any():
            count = int(positive.sum())
            rank_sum = rankdata(scores[:, i])[positive].sum()
            wins = rank_sum - count * (count + 1) / 2
            auc[name] = float(wins / (count * (len(labels) - count)))
    guesses = np.asarray(classes)[scores.argmax(1)]
    return {
        "n": len(labels), "auc": auc,
        "macro_auc": sum(auc.values()) / len(auc) if auc else None,
        "accuracy": float((guesses == labels).mean()) if len(labels) else None,
    }


def aggregate(rows: list[dict]) -> list[dict]:
    import statistics

    groups = {}
    for row in rows:
        key = tuple(row[k] for k in ("strategy", "mode", "k", "tier"))
        groups.setdefault(key, []).append(row)
    result = []
    for group in groups.values():
        summary = dict(group[0])
        summary.pop("seed")
        summary["runs"] = len(group)
        summary.pop("forensics", None)
        summary.pop("panel_coverage_by_fold", None)
        for key in (
            "rho", "r2", "partial_r2", "delta_rho", "effective_rank",
            "max_concept_to_panel_distance", "specialist_auc", "specialist_accuracy",
            "nf4_auc", "nf4_accuracy", "breakage_r2",
        ):
            values = [r[key] for r in group if r.get(key) is not None]
            summary[key] = statistics.mean(values) if values else None
            summary[key + "_sd"] = statistics.stdev(values) if len(values) > 1 else None
        result.append(summary)
    return result


def alignment(records, tensors, permutations=10_000):
    """Average pairwise CKA by modality, permuting both axes of the second Gram."""
    import numpy as np

    rng = np.random.default_rng(SEED)
    means = {}
    for name in ("vision", "text", "audio", "llm"):
        kernels = [
            t["K_128"].numpy() for r, t in zip(records, tensors, strict=True)
            if r["modality"] == name
        ]
        if not kernels:
            raise ValueError("Missing modality")
        means[name] = np.mean(kernels, axis=0)
    result = {}
    for a, b in itertools.combinations(means, 2):
        left, right = means[a], means[b]
        observed = float((left * right).sum())
        exceed = 0
        for start in range(0, permutations, 64):
            count = min(64, permutations - start)
            index = rng.permuted(np.tile(np.arange(len(right)), (count, 1)), axis=1)
            shuffled = right[index[:, :, None], index[:, None, :]]
            exceed += int(((left * shuffled).sum((1, 2)) >= observed).sum())
        result[f"{a}-{b}"] = {
            "cka": observed, "permutations": permutations,
            "p": (1 + exceed) / (1 + permutations),
        }
    return result


def export(root, records, tensors, embedding, metrics, runs):
    from sklearn.decomposition import PCA

    points = PCA(n_components=2, svd_solver="full").fit_transform(embedding)
    models = []
    for row, t, z, xy in zip(records, tensors, embedding, points, strict=True):
        item = {k: v for k, v in row.items() if k != "frames"}
        item.update(x=float(xy[0]), y=float(xy[1]), embedding=z.tolist())
        if "byte_nll" in t:
            item["byte_nll"] = t["byte_nll"][128:].tolist()
        models.append(item)
    write_json(root / "predictions.json", runs)
    summary = {
        "bank": BANK_VERSION, "models": models, "metrics": metrics,
        "curves": aggregate(runs), "sample": False,
    }
    write_json(root / "yoneda_atlas_summary.json", summary)
