"""Finite-input regression summaries shared by development and reserved fits."""

import numpy as np
from protocol import require


def finite(*values: np.ndarray) -> None:
    require(all(np.isfinite(v).all() for v in values), "Nonfinite scoring input")


def metrics(y: np.ndarray, pred: np.ndarray, mean: np.ndarray) -> dict:
    finite(y, pred, mean)
    require(y.shape == pred.shape, "Prediction shape mismatch")
    if not len(y):
        return {
            "n_rows": 0,
            "r2": None,
            "r2_reason": "empty_slice",
            "mae": None,
            "rmse": None,
            "cosine": None,
            "cosine_reason": "empty_slice",
        }
    base = np.square(y - mean).sum()
    error = y - pred
    sse = np.square(error).sum()
    norms = np.linalg.norm(y, axis=1) * np.linalg.norm(pred, axis=1)
    finite(base, sse, norms)
    result = {
        "n_rows": len(y),
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(sse / error.size)),
    }
    if base > 0:
        result["r2"] = float(1 - sse / base)
        finite(result["r2"])
    else:
        result.update(r2=None, r2_reason="zero_reference_sse")
    if (norms == 0).any():
        result.update(cosine=None, cosine_reason="zero_norm")
    else:
        result["cosine"] = float(((y * pred).sum(1) / norms).mean())
        finite(result["cosine"])
    return result


def family_macro(by_family: dict) -> dict:
    defined = [m["r2"] for m in by_family.values() if m["r2"] is not None]
    complete = bool(defined) and len(defined) == len(by_family)
    average = float(np.mean(defined)) if defined else None
    result = {
        "macro_r2": average if complete else None,
        "macro_r2_available": complete,
        "defined_family_count": len(defined),
        "total_family_count": len(by_family),
        "partial_defined_family_mean_r2": average if not complete else None,
    }
    if not complete:
        result["macro_r2_reason"] = "undefined_family_slice"
    return result


def unavailable(reason: str) -> dict:
    return {"available": False, "winner": None, "reason": reason}
