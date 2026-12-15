"""Reconstruct 2B open relative predictions before fitting the diagnostic arms."""

from collections import defaultdict

import numpy as np
from dev_inputs import Inputs, panel, prior, require
from relative_models import GRID, operators


def reproduce(p: prior.Panel) -> tuple[np.ndarray, dict]:
    y = p.y["open_relative"]
    pred = np.empty_like(y)
    penalties = {}
    for family in np.unique(p.groups):
        train = np.flatnonzero(p.groups != family)
        test = np.flatnonzero(p.groups == family)
        risk = np.zeros(len(GRID))
        for other in np.unique(p.groups[train]):
            fit = train[p.groups[train] != other]
            valid = train[p.groups[train] == other]
            h = operators(p.design("open/ridge", fit), fit, valid)
            risk += np.square(h @ y[fit] - y[valid]).sum((1, 2))
        best = risk.argmin()
        penalties[str(family)] = float(GRID[best])
        pred[test] = (
            operators(p.design("open/ridge", train), train, test)[best] @ y[train]
        )
    return pred, penalties


def attribute(p: prior.Panel, rows: dict, pred: np.ndarray) -> dict:
    y = p.y["open_relative"]
    errors = np.square(pred - y).sum(1)
    total = float(errors.sum())
    result = {"sse": total, "rows": []}
    groups = {"parents": defaultdict(list), "families": defaultdict(list)}
    for j, i in enumerate(p.indices):
        parent = rows[i]["parent_lineage_id"]
        family = str(p.groups[j])
        groups["parents"][parent].append(j)
        groups["families"][family].append(j)
        obs = p.x["open"][j].reshape(96, 3)[:, 0]
        valid = obs[np.isfinite(obs)]
        result["rows"].append(
            {
                "index": i,
                "family": family,
                "parent": parent,
                "checkpoint_lowercase": rows[i]["repo_id"].lower(),
                "sse": float(errors[j]),
                "fraction": float(errors[j] / total),
                "observation_count": len(valid),
                "observation_sd": float(valid.std()) if len(valid) else 0.0,
                "target_item_sd": float(p.y["open_items"][j].std()),
                "target_domain_sd": float(y[j].std()),
                "prediction": pred[j].tolist(),
                "truth": y[j].tolist(),
            }
        )
    for level, members in groups.items():
        result[level] = []
        for name, positions in members.items():
            sse = float(errors[positions].sum())
            result[level].append(
                {
                    "name": name,
                    "indices": [p.indices[k] for k in positions],
                    "sse": sse,
                    "fraction": sse / total,
                }
            )
    for level in ("rows", "parents", "families"):
        result[level].sort(key=lambda v: -v["sse"])
        np.testing.assert_allclose(
            sum(v["sse"] for v in result[level]), total, rtol=1e-13
        )
    return result


def audit(data: Inputs, records: dict) -> dict:
    report = {
        "scope": "Exploratory post-lockbox diagnostic reuse of 2B development rows only.",
        "dispersion": "Population SD of valid observation items, target items and eight target domain means in byte-NLL.",
        "correction": "Full development uncentered RMSE was 27.0454 for MaskOnly and 7.4121 for open/ridge. The relative MAE lead of 0.4626 was full development only.",
    }
    for key, split in data.splits.items():
        p = panel(records, data.rows, split["dev"])
        pred, penalties = reproduce(p)
        result = attribute(p, data.rows, pred)
        expected = data.freeze["cohorts"][key]["targets"]["open_relative"]["ladder"][
            "open/ridge"
        ]
        np.testing.assert_allclose(
            result["sse"], expected["rmse"] ** 2 * pred.size, rtol=1e-12
        )
        require(result["families"][0]["name"] == "gpt2", "Check error attribution")
        report[key] = result | {"outer_penalties": penalties}
    return report
