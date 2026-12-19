"""Freeze exploratory development fits without reading a reserved archive."""

import json

import nested_lofo as cv
import numpy as np
import relative_models as m
import representative_tests
from dev_forensics import audit
from dev_inputs import (
    HERE,
    PINS,
    Inputs,
    check_closed,
    metadata,
    panel,
    prior,
    require,
    sha,
)
from frozen_fit import MANIFEST, START, fit_final, select, sources
from slice_metrics import family_macro, metrics

PROTOCOL = {
    "scope": "Exploratory post-lockbox diagnostic reuse designed after observing 0858d11e. No independent cohort confirmation.",
    "primary": "OpenEnded-8Domain raw-unit pooled relative byte-NLL R2 against each outer training-fold mean on all eligible rows.",
    "selection": "Per cohort order by higher pooled LOFO R2, higher macro-family R2, lower MAE, fewer scalar slopes and intercepts, then candidate order.",
    "candidates": list(m.CANDIDATES),
    "lead": "Development winner plus normalized ridge and uncentered-selected control versus combined and open relative ridge.",
    "penalty_grid": m.GRID.tolist(),
    "selection_loss": "Summed held-family raw-unit SSE, first minimum. Control selects on uncentered targets. Normalized predictions are rescaled before selection.",
    "predictors": "96 by 3 byte-NLL, entropy, logit gap. NLL-only arms retain column zero. Fit column means, available indicators and column standardization on training rows only.",
    "empty_domain": "Zero relative deviation after equally centering observed domain means. All missing or constant rows give zero direct contrast.",
    "EPS_SCALE": m.EPS_SCALE,
    "scale": "Valid observation byte-NLL mean and population SD. SD zero for count below two. Floor SD before division and rescale test predictions with recipient SD.",
    "log_offset": 1e-4,
    "stack": {
        "bases": list(m.BASES),
        "alpha": m.ALPHA,
        "intercept": False,
        "weights": "Three nonnegative scalar weights shared by domains. Family OOF predictions with penalty tuning inside each subtraining set.",
    },
    "permutations": "Shuffle intact raw vectors within representative parameter-count terciles. Recenter then divide by receiving scale. Repeat all tuning and stacking. One-sided add-one p-values.",
    "secondary": "Remove largest observation SD rows from scoring only. Separately center and standardize each target and prediction row to population SD one, using zero for constant rows and a zero reference.",
}


def standardized(x: np.ndarray) -> np.ndarray:
    sd = x.std(1, keepdims=True)
    return np.divide(m.center(x), sd, out=np.zeros_like(x), where=sd > 0)


def summarize(p: prior.Panel, result: cv.Evaluation, arm: str) -> dict:
    y, pred, ref = result.truth[0], result.pred[arm][0], result.reference[0]
    by_family = {}
    for family in np.unique(p.groups):
        mask = p.groups == family
        by_family[str(family)] = metrics(y[mask], pred[mask], ref[mask])
    order = np.argsort(-m.observed(p).sd, kind="stable")
    secondary = {
        "row_standardized": metrics(
            standardized(y), standardized(pred), np.zeros_like(ref)
        )
    }
    for k in (1, 2):
        keep = order[k:]
        secondary[f"trim_top_{k}"] = metrics(y[keep], pred[keep], ref[keep]) | {
            "excluded_indices": [p.indices[j] for j in order[:k]]
        }
    return metrics(y, pred, ref) | {
        "macro_family_r2": family_macro(by_family)["macro_r2"],
        "by_family": by_family,
        "secondary": secondary,
        "sse": float(np.square(y - pred).sum()),
        "reference_sse": float(np.square(y - ref).sum()),
    }


def cohort(data: Inputs, records: dict, key: str, forensic: dict) -> dict:
    ids = data.splits[key]["dev"]
    p = panel(records, data.rows, ids)
    result = cv.evaluate(p, np.arange(len(ids))[None])
    fit = fit_final(p, result.penalties, result.final_weights)
    ladder = {arm: summarize(p, result, arm) for arm in m.ARMS}
    counts = {arm: 8 * (v["columns"] + 1) for arm, v in fit["models"].items()}
    counts[m.DIRECT] = 0
    counts[m.STACK] = 3 + sum(counts[a] for a in m.BASES)
    for arm in m.ARMS:
        ladder[arm]["parameters"] = counts[arm]
    prior_targets = data.freeze["cohorts"][key]["targets"]
    for arm in (m.OPEN, m.COMBINED, m.MASK, m.CONTROL):
        name = "open_domain" if arm == m.CONTROL else "open_relative"
        expected = prior_targets[name]["ladder"][m.MATCHED[arm]]
        require(expected["penalty"] == result.penalties[arm], "Penalty drift")
        if arm != m.CONTROL:
            for metric in ("r2", "mae", "rmse", "macro_family_r2"):
                np.testing.assert_allclose(
                    ladder[arm][metric], expected[metric], atol=1e-10, rtol=1e-11
                )
    for row in forensic["rows"]:
        np.testing.assert_allclose(
            result.pred[m.OPEN][0, ids.index(row["index"])],
            row["prediction"],
            atol=1e-10,
            rtol=0,
        )
    winner = select(ladder)
    return {
        "winner": winner,
        "lead": {
            "challengers": list(dict.fromkeys([winner, m.SCALE, m.CONTROL])),
            "comparators": [m.COMBINED, m.OPEN],
        },
        "ladder": ladder,
        "outer_folds": result.folds,
        "centering_identity_absolute_error": result.identity_error,
        "final_fit": fit,
        "permutations": representative_tests.run(data, records, key),
    }


def encode(record: dict) -> bytes:
    return (
        json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()


def develop() -> None:
    path = HERE / MANIFEST
    side = path.with_suffix(".sha256")
    for file in (path, side, HERE / START):
        if file.exists():
            raise FileExistsError(file)
    data = metadata()
    records = data.development()
    report = audit(data, records)
    forensic = encode(report)
    (HERE / "dev_forensics.json").write_bytes(forensic)
    freeze = {
        "reserved_families_opened": False,
        "protocol": PROTOCOL,
        "input_sha256": PINS,
        "source_sha256": sources(HERE),
        "panel_sha256": data.freeze["protocol"]["panel_sha256"],
        "dev_forensics_sha256": sha(forensic),
        "splits": data.splits,
        "domains": data.domains,
        "cohorts": {k: cohort(data, records, k, report[k]) for k in data.splits},
    }
    check_closed(freeze)
    require(freeze["source_sha256"] == sources(HERE), "Source changed during analysis")
    raw = encode(freeze)
    with path.open("xb") as handle:
        handle.write(raw)
    with side.open("x") as handle:
        handle.write(f"{sha(raw)}  {MANIFEST}\n")
    print(sha(raw))


if __name__ == "__main__":
    develop()
