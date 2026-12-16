"""Authorized entry point. No tuning, fitting or endpoint access on import."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor

from analysis_rows import (
    GRID,
    Record,
    Scores,
    answers,
    kl,
    prompts,
    scale_rows,
    specialist_rows,
    summarize,
)
from collect import CLAIM, ROOT, SPECIALISTS, STATE, measure
from panel import Item, development, materialize, partition, verify_content


def components(rows: Scores, truth: Tensor) -> Scores:
    observed = rows["observed_7b"]
    forecast = rows["forecast_7b"]
    if observed.data_ptr() == forecast.data_ptr() or not torch.equal(
        forecast, rows["post_emergence_damped_flow_7b"]
    ):
        raise ValueError("Observed and forecast identities must be separate")
    if (
        truth.shape != (250,)
        or truth.dtype != torch.long
        or not ((0 <= truth) & (truth < 4)).all()
    ):
        raise ValueError("Require exactly 250 four-way answers")
    for q in rows.values():
        if (
            q.shape != (250, 4)
            or not (q > 0).all()
            or not torch.allclose(q.sum(1), q.new_ones(250))
        ):
            raise ValueError("Invalid probability panel")
    return {
        "routed_correct": (
            rows["label_free_lcb_super_target"].argmax(1) == truth
        ).double(),
        "default_correct": (rows["best_single_specialist"].argmax(1) == truth).double(),
        "kl_unchanged": kl(observed, rows["unchanged_3b"]),
        "kl_temperature": kl(observed, rows["temperature_scaled_3b"]),
        "kl_forecast": kl(observed, forecast),
    }


def effects(means: Tensor) -> Tensor:
    a, b, c, d, f = means.unbind(-1)
    return torch.stack((a - b, torch.minimum(c, d) - f), -1)


def bootstrap(paired: Scores) -> Record:
    keys = (
        "routed_correct",
        "default_correct",
        "kl_unchanged",
        "kl_temperature",
        "kl_forecast",
    )
    table = torch.stack([paired[k].double() for k in keys], 1)
    if table.shape != (250, 5) or not table.isfinite().all():
        raise ValueError("Expected 250 finite pairs")
    rng = torch.Generator().manual_seed(GRID["seed"])
    draws = []
    for i, block in enumerate(table.reshape(5, 50, 5)):
        units = block.reshape(25, 2, 5).mean(1) if i == 3 else block
        ix = torch.randint(len(units), (GRID["draws"], len(units)), generator=rng)
        draws.append(units[ix].mean(1))
    samples = effects(torch.stack(draws).mean(0))
    points = effects(table.mean(0))
    result: Record = {}
    for j, name in enumerate(("A", "B")):
        ci = samples[:, j].quantile(table.new_tensor([0.025, 0.975, 0.0125, 0.9875]))
        result[name] = {
            "effect": float(points[j]),
            "paired_95": ci[:2].tolist(),
            "adjusted": ci[2:].tolist(),
            "passes": bool(ci[2] > 0),
        }
    return result


def persist(path: Path, rows: Scores, items: list[Item], binding: str) -> Record:
    if len({x.uid for x in items}) != 250 or [x.domain for x in items] != [
        i // 50 for i in range(250)
    ]:
        raise ValueError("Invalid strata or duplicate item")
    paired = components(rows, answers(items))
    report = {
        "contrasts": bootstrap(paired),
        "rows": summarize(rows, items, rows["observed_7b"]),
    }
    data = {
        k: v.contiguous().clone()
        for k, v in (rows | paired | {"truth": answers(items)}).items()
    }
    save_file(
        data,
        str(path),
        metadata={
            "ids": json.dumps([x.uid for x in items]),
            "binding": binding,
            "report": json.dumps(report, allow_nan=False),
        },
    )
    return report


def evaluate(binding: str) -> Record:
    from score_frozen import verify

    verify(expected_binding=binding)
    params = json.loads((ROOT / "results/development.json").read_text())["parameters"]
    frozen = load_file(STATE / "routing.safetensors")
    CLAIM.parent.mkdir(parents=True, exist_ok=True)
    with CLAIM.open("x") as token:
        token.write(binding + "\n")
        token.flush()
        os.fsync(token.fileno())
    items = [materialize(key, labels=True) for key in partition()["heldout"]]
    verify_content(development(), items)
    queries = [x.query for x in items]
    q = {
        name: measure(name, queries)
        for name in (*SPECIALISTS, "small", "middle", "large")
    }
    rows = specialist_rows(q, items, params, frozen) | scale_rows(
        q, prompts(items), params, frozen, forecast=True
    )
    rows["forecast_7b"] = rows["post_emergence_damped_flow_7b"].clone()
    rows["observed_7b"] = measure("observed_7b", queries, authorized=True)
    return persist(STATE / "paired_results.safetensors", rows, items, binding)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binding-sha256", required=True)
    parser.add_argument("--authorize-single-use", action="store_true", required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.binding_sha256), indent=2))


if __name__ == "__main__":
    main()
