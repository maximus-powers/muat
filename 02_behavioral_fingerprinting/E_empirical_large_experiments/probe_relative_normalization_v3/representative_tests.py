"""Representative-only randomization with all supervised choices repeated."""

import nested_lofo as cv
import numpy as np
import relative_models as m
from dev_inputs import Inputs, panel, require
from grouped import permutations, pvalue

DRAWS = 1000


def assignments(ids: list[int], strata: list[list[int]], seed: int) -> np.ndarray:
    return permutations(ids, strata, seed, DRAWS)


def run(data: Inputs, records: dict, cohort: str) -> dict:
    split = data.splits[cohort]
    ids = (
        split["representatives"]
        if len(split["dev"]) != len(split["representatives"])
        else split["dev"]
    )
    part = panel(records, data.rows, ids)
    seed = data.freeze["protocol"]["seed"]
    draws = assignments(ids, split["strata"], seed)
    fit = cv.evaluate(part, draws)
    scores = fit.scores()
    results = {a: pvalue(v) for a, v in scores.items()}
    old = data.freeze["cohorts"][cohort]["targets"]["open_relative"]["permutations"][
        "by_arm"
    ]
    for a in (m.OPEN, m.COMBINED, m.MASK):
        expected = old[m.MATCHED[a]]
        np.testing.assert_allclose(results[a]["r2"], expected["r2"], atol=1e-10, rtol=0)
        require(
            expected["exceed"] == results[a]["exceed"],
            f"Permutation mismatch {a}: {results[a]}",
        )
    return {
        "n": len(ids),
        "seed": seed,
        "draws": DRAWS,
        "indices": ids,
        "by_arm": results,
        "best_of_five": pvalue(np.max([scores[a] for a in m.CANDIDATES], axis=0)),
    }
