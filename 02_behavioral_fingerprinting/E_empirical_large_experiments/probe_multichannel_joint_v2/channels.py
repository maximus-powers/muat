"""Observation-only feature whitelist and separate held-out targets."""

from dataclasses import dataclass, field

import numpy as np
from archives import decode, eligibility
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
CONTROL = "MaskOnly-AvailabilityControl"
ARMS = [name + "/ridge" for name in BLOCKS]
PRIMARY = "verified_primary"
SENSITIVITY = "legacy_inclusive_sensitivity"
OPEN = tuple(k for k in TARGETS if k.startswith("open_"))


def features(row: dict) -> dict[str, np.ndarray]:
    internal = []
    relational = bool(row["relational_valid"])
    availability = [row["observation_valid"], np.array([relational])]
    for pool in ("last", "mean"):
        valid = row[pool + "_drift_valid"] & relational
        availability.append(valid)
        if relational:
            grams = row[pool + "_gram"].astype(float)
            centered = grams - grams.mean(1, keepdims=True)
            centered -= centered.mean(2, keepdims=True)
            flat = centered.reshape(4, -1)
            flat /= np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-15)
            cka = (flat @ flat.T)[np.triu_indices(4, 1)]
            entropy = np.log(np.maximum(row[pool + "_rank"], 1))
            internal.extend([grams.ravel(), cka, entropy])
        else:
            internal.append(np.full(4 * 64 * 64 + 10, np.nan))
        internal.append(np.where(valid[:, None], row[pool + "_drift"], np.nan).ravel())
    result = {
        "internal": np.concatenate(internal),
        "open": np.where(
            row["observation_valid"][:, None], row["observation"], np.nan
        ).ravel(),
    }
    for key in ("greedy", "fixed", "replay"):
        mask = row[key + "_valid"]
        availability.append(mask)
        result[key] = np.where(mask[:, None, None], row[key], np.nan).ravel()
    result["availability"] = np.concatenate(availability)
    return result


def support(rows: dict, meta: dict, ids: list[int], mode: str) -> dict:
    eligible, excluded, unverified = [], {}, []
    for i in ids:
        codes = []
        if mode != "b1":
            record = meta[i]
            if i < 30 and not record["legacy_verified"]:
                unverified.append(i)
                if mode == PRIMARY:
                    codes = ["legacy_unverified"]
            elif not all(record["target_valid"]):
                codes = sorted({c for c in record["reasons"]["target"] if c})
                require(codes, "Missing exclusion reason")
        if codes:
            excluded[str(i)] = codes
        else:
            eligible.append(i)
    parents = {}
    for i in sorted(eligible):
        parents.setdefault(rows[i]["parent_lineage_id"], i)
    reps = list(parents.values())
    sizes = sorted(reps, key=lambda i: rows[i]["parameters"])
    families = sorted({rows[i]["model_type"] for i in eligible})
    strata = [a.tolist() for a in np.array_split(np.asarray(sizes, dtype=int), 3)]
    return {
        "allowed_indices": eligible,
        "representatives": reps,
        "strata": strata,
        "N_eligible": len(eligible),
        "N_cohort": len(ids),
        "N_families_eligible": len(families),
        "families": families,
        "N_parents_eligible": len(reps),
        "excluded": excluded,
        "unverified": unverified,
        "status": "available" if len(families) >= 2 else "unavailable",
        "strata_status": [
            "available"
            if len({rows[i]["model_type"] for i in cell}) >= 2
            else "unavailable"
            for cell in strata
        ],
    }


def supports(rows: dict, meta: dict, ids: list[int]) -> dict:
    result = {PRIMARY: support(rows, meta, ids, PRIMARY)}
    if result[PRIMARY]["unverified"]:
        result[SENSITIVITY] = support(rows, meta, ids, SENSITIVITY)
    return result


def indicators(mask: np.ndarray, train: np.ndarray) -> np.ndarray:
    fit = mask[train]
    variable = np.flatnonzero(fit.any(0) & ~fit.all(0))
    if not len(variable):
        return np.empty((len(mask), 0))
    _, keep = np.unique(
        np.packbits(fit[:, variable], axis=0), axis=1, return_index=True
    )
    return mask[:, variable[np.sort(keep)]].astype(float)


def impute(values: np.ndarray, train: np.ndarray) -> np.ndarray:
    """A NaN denotes an unavailable predictor. All fitted state is fold-local."""
    if not np.isnan(values).any():
        return values
    mask = ~np.isnan(values)
    counts = mask[train].sum(0)
    active = counts > 0
    means = np.nansum(values[train], axis=0)[active] / counts[active]
    filled = np.where(mask[:, active], values[:, active], means)
    return np.column_stack((filled, indicators(mask, train)))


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
    meta: dict = field(default_factory=dict)
    outcomes: dict = field(default_factory=dict)

    def subset(self, indices: list[int], names=None) -> "Panel":
        take = [self.indices.index(i) for i in indices]
        targets = {k: v[take] for k, v in self.y.items() if names is None or k in names}
        if names and set(names).intersection(OPEN) and self.outcomes:
            targets.update(responses(np.stack([self.outcomes[i] for i in indices])))
        return Panel(
            indices,
            self.groups[take],
            {k: v[take] for k, v in self.x.items()},
            targets,
            self.meta,
            self.outcomes,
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
        if arm == CONTROL:
            return indicators(self.x["availability"].astype(bool), train)
        parts = [impute(self.x[k], train) for k in BLOCKS[feature]]
        return parts[0] if len(parts) == 1 else np.column_stack(parts)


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
    meta = {i: eligibility(data, proof, i) for i in ids}
    outcomes = {
        i: r["target"]
        for i, r in zip(ids, records, strict=True)
        if all(meta[i]["target_valid"]) or not meta[i].get("legacy_verified", True)
    }
    observations = [features(row) for row in records]
    x = {
        k: np.stack([row[k] for row in observations]).astype(float)
        for k in observations[0]
    }
    x["raw"] = readout.contrasts(loss[:, order]).reshape(len(rows), -1)
    x["blind"] = readout.features(loss[:, np.sort(order)])
    return Panel(ids, np.array([r["model_type"] for r in rows]), x, y, meta, outcomes)
