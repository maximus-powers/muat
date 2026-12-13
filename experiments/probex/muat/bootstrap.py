"""Paired checkpoint bootstrap for differences between two frozen predictors."""

import numpy as np
from scipy.stats import rankdata


def ratio(num, den):
    return np.divide(num, den, out=np.full(num.shape, np.nan), where=den != 0)


def centered(x):
    return x - x.mean(axis=1, keepdims=True)


def metrics(labels, actual, logits, predicted):
    """One row per resample. Use midranks for tied scores and repeated draws."""
    positive = labels.sum(axis=1)
    pairs = positive * (labels.shape[1] - positive)
    ranks = rankdata(logits, axis=1)
    wins = (ranks * labels).sum(axis=1) - positive * (positive + 1) / 2
    auc = ratio(wins, pairs)
    y = centered(rankdata(actual, axis=1))
    p = centered(rankdata(predicted, axis=1))
    norm = np.sqrt((y**2).sum(1) * (p**2).sum(1))
    residual = ((actual - predicted) ** 2).sum(1)
    return {
        "ROC-AUC": ratio(np.nansum(auc, axis=1), (pairs > 0).sum(1)),
        "category accuracy": ((logits > 0) == labels).mean(axis=(1, 2)),
        "R²": 1 - ratio(residual, (centered(actual) ** 2).sum(1)),
        "Spearman ρ": ratio((y * p).sum(1), norm),
    }


def paired_bootstrap(fold, concept, baseline, n_boot=2000, seed=32):
    """Resample whole checkpoints, keeping all classes and both arms together."""
    labels = np.asarray(fold.categories, dtype=float)
    actual = np.asarray(fold.accuracy, dtype=float)
    outputs = [
        tuple(np.asarray(x, dtype=float) for x in pair) for pair in (concept, baseline)
    ]
    n = len(actual)
    rng = np.random.default_rng(seed)
    draws = np.vstack([np.arange(n), rng.integers(n, size=(n_boot, n))])
    differences = {}
    for start in range(0, len(draws), 64):
        idx = draws[start : start + 64]
        a, b = [
            metrics(labels[idx], actual[idx], logits[idx], pred[idx])
            for logits, pred in outputs
        ]
        for key in a:
            differences.setdefault(key, []).append(a[key] - b[key])
    result = {"seed": seed, "n_boot": n_boot, "metrics": {}}
    for key, chunks in differences.items():
        point, *samples = np.concatenate(chunks)
        valid = np.asarray(samples)[np.isfinite(samples)]
        result["metrics"][key] = {
            "delta": float(point) if np.isfinite(point) else None,
            "ci95": np.quantile(valid, [0.025, 0.975]).tolist() if valid.size else None,
            "valid": int(valid.size),
        }
    return result
