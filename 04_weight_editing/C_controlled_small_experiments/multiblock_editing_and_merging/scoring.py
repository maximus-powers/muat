"""Paired item bootstrap, resampling paraphrase pairs together."""

import numpy as np


def summarize(row: dict, origin: dict, draws: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    output = {}
    for key, members in (
        ("flips", ("flips", "causal", "paraphrase", "interference")),
        ("nll", ("anchor_ppl",)),
    ):
        count = len(row[key])
        samples = rng.integers(count, size=(draws, count))

        def statistic(panel: dict, metric: str, ids: np.ndarray) -> np.ndarray:
            if metric == "anchor_ppl":
                loss = np.asarray(panel["nll"])[ids].sum(-1)
                return np.exp(loss / np.asarray(panel["tokens"])[ids].sum(-1))
            return np.asarray(panel[metric])[ids].mean(-1)

        for metric in members:
            values = statistic(row, metric, samples)
            diffs = values - statistic(origin, metric, samples)
            output[metric] = {
                "estimate": float(statistic(row, metric, np.arange(count))),
                "ci": np.quantile(values, [0.025, 0.975]).tolist(),
                "difference_ci": np.quantile(diffs, [0.025, 0.975]).tolist(),
            }
    return output
