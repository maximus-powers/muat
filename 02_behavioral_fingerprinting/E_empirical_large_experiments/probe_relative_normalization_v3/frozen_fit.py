"""Store dual ridge coefficients and reconstruct the development-only basis."""

from pathlib import Path

import numpy as np
import relative_models as m
from dev_inputs import prior, require, sha

MANIFEST = "dev_2c_freeze_manifest.json"
START = "unseal_2c_start_receipt.json"


def sources(folder: Path) -> dict:
    return {
        str(p.relative_to(folder)): sha(p.read_bytes()) for p in folder.rglob("*.py")
    }


def select(ladder: dict) -> str:
    def key(arm):
        row = ladder[arm]
        return row["r2"], row["macro_family_r2"], -row["mae"], -row["parameters"]

    return max(m.CANDIDATES, key=key)


def standardize(x: np.ndarray, train: np.ndarray) -> np.ndarray:
    sd = x[train].std(0)
    return (x - x[train].mean(0)) / np.where(sd < 1e-12, 1.0, sd)


def fit_final(p: prior.Panel, penalties: dict, weights: list) -> dict:
    train = np.arange(len(p.indices))
    obs = m.observed(p)
    targets = m.Targets(p.y["open_domain"], train[None], obs.scale)
    fits = {}
    for arm in m.RIDGES:
        x = m.design(p, obs, arm, train)
        z = standardize(x, train)
        y = targets.responses(arm)[0]
        eigen, u = np.linalg.eigh(z @ z.T)
        dual = u @ (
            (u.T @ (y - y.mean(0))) / (np.maximum(eigen, 0) + penalties[arm])[:, None]
        )
        fits[arm] = {
            "penalty": penalties[arm],
            "dual": dual.tolist(),
            "intercept": y.mean(0).tolist(),
            "columns": x.shape[1],
            "design_sha256": sha(x.tobytes()),
        }
    return {
        "models": fits,
        "weights": weights,
        "training_mean": targets.relative[0].mean(0).tolist(),
        "train_indices": p.indices,
        "scale_floor_hits": int(obs.floor.sum()),
    }


def predict(p: prior.Panel, train: np.ndarray, fit: dict) -> dict:
    require([p.indices[i] for i in train] == fit["train_indices"], "Training order")
    test = np.setdiff1d(np.arange(len(p.indices)), train)
    obs = m.observed(p)
    pred = {m.DIRECT: obs.direct[test]}
    for arm, model in fit["models"].items():
        x = m.design(p, obs, arm, train)
        require(sha(x[train].tobytes()) == model["design_sha256"], "Changed design")
        z = standardize(x, train)
        out = (z[test] @ z[train].T) @ np.asarray(model["dual"]) + model["intercept"]
        if arm == m.SCALE:
            out = m.center(out * obs.scale[test, None])
        elif arm == m.CONTROL:
            out = m.center(out)
        pred[arm] = out
    pred[m.STACK] = np.stack([pred[a] for a in m.BASES], axis=-1) @ fit["weights"]
    return pred
