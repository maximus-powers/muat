"""Observation-only feature whitelist and separate held-out targets."""

from dataclasses import dataclass

import numpy as np
from archives import decode
from behavioral_fingerprinting import readout_hillclimb as readout
from protocol import BASE, TARGETS, Study, require

BLOCKS = {
    "open": ("open",),
    "internal": ("internal",),
    "greedy": ("greedy",),
    "replay": ("replay",),
    "fixed": ("fixed",),
    "trajectory": ("greedy", "replay"),
    "control": ("fixed", "replay"),
    "combined": ("open", "internal", "greedy", "replay"),
}
ARMS = [name + "/ridge" for name in BLOCKS]


def features(row: dict) -> dict[str, np.ndarray]:
    internal, drifts, masks = [], [], []
    for pool in ("last", "mean"):
        grams = row[pool + "_gram"].astype(float)
        centered = grams - grams.mean(1, keepdims=True)
        centered -= centered.mean(2, keepdims=True)
        flat = centered.reshape(4, -1)
        flat /= np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-15)
        cka = (flat @ flat.T)[np.triu_indices(4, 1)]
        entropy = np.log(np.maximum(row[pool + "_rank"], 1))
        valid = row[pool + "_drift_valid"]
        drift = np.where(valid[:, None], row[pool + "_drift"], 0)
        internal.extend([grams.ravel(), cka, entropy, valid])
        drifts.append(drift.ravel())
        masks.append(valid)
    return {
        "open": row["observation"].ravel(),
        "internal": np.concatenate(internal),
        "drift": np.concatenate(drifts),
        "valid": np.concatenate(masks),
        **{key: row[key].ravel() for key in ("greedy", "fixed", "replay")},
    }


def responses(target: np.ndarray) -> dict[str, np.ndarray]:
    items = target[:, :, 0].astype(float)
    domain = items.reshape(-1, 8, 4).mean(2)
    return {
        "open_items": items,
        "open_domain": domain,
        "open_relative": domain - domain.mean(1, keepdims=True),
    }


def arms(first: dict, target: str) -> dict[str, str]:
    return {"col0": BASE, "wave2a": first["targets"][TARGETS[target]]["winner"]}


@dataclass
class Panel:
    indices: list[int]
    groups: np.ndarray
    x: dict[str, np.ndarray]
    y: dict[str, np.ndarray]

    def subset(self, indices: list[int]) -> "Panel":
        take = [self.indices.index(i) for i in indices]
        return Panel(
            indices,
            self.groups[take],
            {k: v[take] for k, v in self.x.items()},
            {k: v[take] for k, v in self.y.items()},
        )

    def design(self, arm: str, train: np.ndarray) -> np.ndarray:
        feature = arm.split("/")[0]
        if feature.startswith("separation_"):
            raw = self.x["raw"].reshape(len(self.indices), 512, 3)
            k = int(feature.split("_")[1])
            order = readout.panel_order(raw[train], "separation")
            return raw[:, order[:k]].reshape(len(raw), -1)
        if feature in ("raw", "blind"):
            return self.x[feature]
        blocks = BLOCKS[feature]
        if len(blocks) == 1 and feature != "internal":
            return self.x[feature]
        parts = [self.x[k] for k in blocks]
        if "internal" in blocks:
            valid = np.repeat(self.x["valid"].astype(bool), 64, axis=1)
            values = self.x["drift"]
            count = valid[train].sum(0)
            total = np.where(valid[train], values[train], 0).sum(0)
            mean = total / np.maximum(count, 1)
            parts.append(np.where(valid, values, mean))
        return np.column_stack(parts)


def load_panel(data: Study, proof: dict, ids: list[int]) -> Panel:
    rows = [data.rows[i] for i in ids]
    loss = np.asarray(data.load(rows))
    order = np.array(data.bank["observation_orders"][0])
    require(
        np.array_equal(np.sort(order), np.arange(768).reshape(8, 96)[:, :64].ravel()),
        "Observations must be disjoint from the 256 test items",
    )
    answers = np.array([item["target"] for item in data.bank["items"]])
    y, _ = readout.targets(loss, answers)
    records = [decode(data, proof, i) for i in ids]
    y.update(responses(np.stack([row["target"] for row in records])))
    observations = [features(row) for row in records]
    x = {
        k: np.stack([row[k] for row in observations]).astype(float)
        for k in observations[0]
    }
    x["raw"] = readout.contrasts(loss[:, order]).reshape(len(rows), -1)
    x["blind"] = readout.features(loss[:, np.sort(order)])
    return Panel(ids, np.array([r["model_type"] for r in rows]), x, y)
