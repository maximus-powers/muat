"""Offline checks of published observations. Never invoke a scoring entry point."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

from ._frontier_pins import (
    COSCALING,
    LEXICON,
    PINS,
    SCALING,
)
from .releases import LIBRARIES, frozen_initializer
from .replay import Record, check, digest, entries, read

DRAWS = 10_000
STAGE = Path("stage2_scorer")
BINDING = STAGE / "scorer_binding.json"
MANIFEST = Path("results/dev_freeze_manifest.json")


# Original package metadata named by the immutable development list.
_RELEASE_METADATA = {
    "../../behavioral-fingerprinting/pyproject.toml": "behavioral-fingerprinting-0.5.0/pyproject.toml",
}


def source_digest(path: Path) -> str:
    if (
        path.name == "__init__.py"
        and path.parent.name in LIBRARIES
        and path.parent.name != "weight_editing"
    ):
        return sha256(frozen_initializer(path)).hexdigest()
    return digest(path)


def checksum_list(path: Path, base: Path, pin: tuple[int, str]) -> Record:
    size, expected = pin
    check(digest(path), expected, path.name)
    files = list(entries(path))
    check(len(files), size, path.name)
    for sha, name in files:
        source = base / name
        if base.name == LEXICON.name and name in _RELEASE_METADATA:
            source = (
                base.parents[2]
                / "tooling/prescale_readiness/fixtures"
                / _RELEASE_METADATA[name]
            )
        check(source_digest(source), sha, name)
    return {"entries": size, "sha256": expected}


def verify_study(root: Path, path: Path) -> Record:
    folder = root / path
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing required study: {path.name}")
    dev, scorer, payloads = PINS[path]
    base = folder / STAGE
    integrity = {
        "SHA256SUMS": checksum_list(folder / "SHA256SUMS", folder, dev),
        "SHA256SUMS_STAGE2": checksum_list(
            folder / STAGE / "SHA256SUMS_STAGE2", base, scorer
        ),
        "results": payloads,
    }
    results = folder / "results"
    for name, pin in payloads.items():
        check(digest(results / name), pin, name)
    if path == COSCALING:
        held = results / "heldout"
        integrity["heldout"] = checksum_list(
            held / "SHA256SUMS", held, (7, payloads["heldout/SHA256SUMS"])
        )
    manifest = folder / (MANIFEST.name if path == LEXICON else MANIFEST)
    binding = read(folder / BINDING)
    key = "manifest_sha256" if path == COSCALING else "manifest"
    check(digest(manifest), binding[key], manifest.name)
    if path in (LEXICON, SCALING):
        start = read(results / "unseal_start_receipt.json")
        keys = {
            LEXICON: ("binding_sha256", "manifest_sha256", "scorer_sha256"),
            SCALING: ("binding", "freeze", "scorer"),
        }[path]
        check(
            [start[k] for k in keys],
            [
                digest(folder / BINDING),
                digest(manifest),
                digest(folder / STAGE / "evaluate_heldout.py"),
            ],
            "start receipt",
        )
    return {"integrity": integrity, **REPLAYS[path](folder, read(manifest))}


def frontier_studies(root: Path) -> dict[Path, Record]:
    check(set(REPLAYS), set(PINS), "required frontier studies")
    return {path: verify_study(root, path) for path in REPLAYS}


def coscaling(folder: Path, frozen: Record) -> Record:
    held = folder / "results/heldout"
    check(
        read(held / "unseal_start_receipt.json")["binding"],
        digest(folder / BINDING),
        "start receipt",
    )
    rows = json.loads((held / "paired_components.json").read_bytes())
    check([r["index"] for r in rows], list(range(32)), "teacher order")
    indices = np.random.default_rng(17893).integers(32, size=(DRAWS, 32))
    primary = read(held / "contrasts.json")
    supplemental = read(held / "intervals_95.json")
    results = {}
    for key, values in {
        "A": [r["optimal"] - (r["low_probes"] + r["low_rank"]) / 2 for r in rows],
        "B": [r["behavior"] - r["raw"] for r in rows],
    }.items():
        means = np.asarray(values)[indices].mean(1)
        lo, left, right, hi = np.quantile(
            means, [0.0125, 0.025, 0.975, 0.9875]
        ).tolist()
        point = float(np.mean(values))
        check({"mean": point, "lower": lo, "upper": hi}, primary[key], key)
        check(
            {"mean": point, "lower": left, "upper": right},
            supplemental["contrasts"][key],
            key,
        )
        results[key] = {
            "mean": point,
            "upper": hi,
            "paired_95": [left, right],
            "passes": hi < 0,
        }
    return {"teachers": 32, "seed": 17893, "draws": DRAWS, "contrasts": results}


def lexicon(folder: Path, frozen: Record) -> Record:
    file = folder / "results/heldout_receipt.json"
    raw = read(file)
    held = read(folder / "results/heldout_summary.json")
    check(digest(file), held["receipt_sha256"], "lexicon receipt")
    check(raw["binding"], digest(folder / BINDING), "lexicon binding")
    check(raw["ratios"], held["anchor_ratios"], "anchor ratios")
    check(
        all(0 < ratio <= 1.01 for ratio in raw["ratios"].values()), True, "anchor gate"
    )
    left, right = "shared_utf8_lexicon_clr", "four_choice_byte_nll"
    pairs = raw["components"]
    check(len({r["uid"] for r in pairs[left]}), 256, "unique pairs")
    domains = ("python", "sql", "math", "logic")
    groups: dict[str, list[int]] = {k: [] for k in domains}
    counts: dict[str, Counter[str]] = {k: Counter() for k in domains}
    for a, b in zip(pairs[left], pairs[right], strict=True):
        for field in ("uid", "domain", "answer", "teacher"):
            check(a[field], b[field], field)
        for row in (a, b):
            check(
                int(np.argmax(row["receiver"]) == row["answer"]),
                row["correct"],
                "choice",
            )
        delta = a["correct"] - b["correct"]
        groups[a["domain"]].append(delta)
        counts[a["domain"]].update(
            {
                left: a["correct"],
                right: b["correct"],
                "n": 1,
                "lexicon_only_correct": int(delta == 1),
                "four_choice_only_correct": int(delta == -1),
            }
        )
    check(counts, held["domains"], "domain totals")
    overall = {key: sum(c[key] for c in counts.values()) for key in held["overall"]}
    check(overall, held["overall"], "overall")
    rng = np.random.default_rng(571)
    samples = np.zeros(DRAWS)
    for group in groups.values():
        check(len(group), 64, "domain size")
        samples += rng.choice(group, (DRAWS, 64)).mean(1) / 4
    interval = np.quantile(samples, [0.025, 0.975]).tolist()
    result = {
        "draws": DRAWS,
        "seed": 571,
        "estimate": sum(map(sum, groups.values())) / 256,
        "interval": interval,
        "positive": interval[0] > 0,
    }
    check(result, raw["primary"], "paired receipt")
    check(result, held["primary"], "paired summary")
    return {"primary": result, "overall": overall, "anchor_ratios": raw["ratios"]}


def forecast_quality(rows: list[Record]) -> Record:
    y = np.array([r["observed_kl"] for r in rows])
    errors = np.array([r["observed_minus_prediction"] for r in rows])
    return {
        "r2": float(1 - (errors**2).sum() / ((y - y.mean()) ** 2).sum()),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "mae": float(np.abs(errors).mean()),
        "interval_coverage": sum(r["covered"] for r in rows) / len(rows),
    }


def scaling(folder: Path, frozen: Record) -> Record:
    file = folder / "results/confirmation.json"
    data = read(file)
    held = read(folder / "results/heldout_summary.json")
    check(digest(file), held["confirmation_sha256"], file.name)
    law = frozen["law"]
    k = law["coefficients"]
    scalar, dense, active = (
        "four_choice_scalar",
        "random_natural_dense_top64",
        "active_disagreement_prefix_tree",
    )
    bandwidth = {scalar: 3, dense: 2016, active: 2016 * k["active_multiplier"]}
    cells = {
        (r["mode"], r["probes"], r["rank"]): r
        for r in data["rows"]
        if r["method"] == frozen["primary_method"] and r["scale"] == 72
    }
    grid = set(product(bandwidth, (256, 1024, 4096, 16384, 65536), (16, 64, 256, 512)))
    check(set(cells), grid, "72M grid")
    residuals = []
    for forecast in law["prediction_curve"]:
        mode, p, r = forecast["mode"], forecast["probes"], forecast["rank"]
        grid.remove((mode, p, r))
        point = (
            k["c_0"]
            + k["A"] * 72 ** k["alpha"] / (p * bandwidth[mode]) ** k["beta"]
            + k["B"] * 72 ** k["gamma"] / r ** k["delta"]
        )
        check(point, forecast["point"], "72M prediction")
        observed = cells[mode, p, r]["kl"]
        lo, hi = forecast["interval"]
        residuals.append(
            dict(
                **forecast,
                observed_kl=observed,
                observed_minus_prediction=observed - point,
                covered=lo <= observed <= hi,
            )
        )
    check(len(grid), 0, "missing predictions")
    check(residuals, held["forecast_residuals"], "forecast residuals")
    by_mode = {
        m: forecast_quality([r for r in residuals if r["mode"] == m]) for m in bandwidth
    }
    check(by_mode, held["by_mode"], "within-channel forecasts")
    a, b = cells[active, 65536, 512], cells[scalar, 65536, 512]
    primary = dict(**forecast_quality(residuals), active_minus_scalar=a["kl"] - b["kl"])
    check(primary, data["contrasts"], "confirmation")
    check(primary, held["frozen_contrasts"], "forecast summary")
    check(
        law["primary_active_minus_scalar"],
        held["forecast_active_minus_scalar"],
        "predicted contrast",
    )
    tasks = ("copy", "dyck", "modular", "sql")
    delta = {t: a[t + "_kl"] - b[t + "_kl"] for t in (*tasks, "prose")}
    draws = [
        delta["prose"] / 2 + sum(delta[t] for t in draw) / 8
        for draw in product(tasks, repeat=4)
    ]
    interval = np.quantile(draws, [0.025, 0.975]).tolist()
    boot = held["exploratory_bootstrap"]
    check(delta, boot["paired_task_differences"], "task differences")
    check(interval, boot["percentile_95_linear"], "task resamples")
    return {
        "cells": len(residuals),
        "primary": primary,
        "by_mode": by_mode,
        "ordered_resamples": len(draws),
        "fixed_prose_weight": 0.5,
        "exploratory_95": interval,
    }


REPLAYS: dict[Path, Callable[[Path, Record], Record]] = {
    COSCALING: coscaling,
    LEXICON: lexicon,
    SCALING: scaling,
}
