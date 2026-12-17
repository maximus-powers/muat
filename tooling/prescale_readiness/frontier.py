"""Offline checks of published observations. Never invoke a scoring entry point."""

from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Callable
from hashlib import sha256
from importlib import import_module
from itertools import product
from pathlib import Path

import numpy as np
import torch

from ._frontier_pins import (
    BRIDGE,
    COSCALING,
    GROWTH,
    GSVD,
    LEXICON,
    PINS,
    PURIFICATION,
    RECOVERY,
    RECOVERY_PIN,
    RECURSION,
    ROUTING,
    SCALING,
)
from .paths import study_path
from .releases import LIBRARIES, frozen_initializer
from .replay import Record, bridge_recovery, check, digest, entries, read, study_imports

DRAWS = 10_000
STAGE = Path("stage2_scorer")
BINDING = STAGE / "scorer_binding.json"
MANIFEST = Path("results/dev_freeze_manifest.json")


# Original package metadata named by the two immutable development lists.
_RELEASE_METADATA = {
    "../../behavioral-fingerprinting/pyproject.toml": "behavioral-fingerprinting-0.5.0/pyproject.toml",
    "../../behavioral-algebra/pyproject.toml": "behavioral-algebra-0.3.0/pyproject.toml",
    "../../behavioral-algebra/CHANGELOG.md": "behavioral-algebra-0.3.0/CHANGELOG.md",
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
        if base.name in (LEXICON.name, ROUTING.name) and name in _RELEASE_METADATA:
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
    base = folder if path in (ROUTING, GROWTH, PURIFICATION) else folder / STAGE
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
    if path == BRIDGE:
        runner = root / RECOVERY
        integrity["SHA256SUMS_RECOVERY"] = checksum_list(
            runner / "SHA256SUMS_RECOVERY", runner, RECOVERY_PIN
        )
        integrity["recovery"] = bridge_recovery(folder, runner)
    if path == COSCALING:
        held = results / "heldout"
        integrity["heldout"] = checksum_list(
            held / "SHA256SUMS", held, (7, payloads["heldout/SHA256SUMS"])
        )
    manifest = {GSVD: results / "manifest.json", LEXICON: folder / MANIFEST.name}.get(
        path, folder / MANIFEST
    )
    binding = read(folder / BINDING)
    key = {COSCALING: "manifest_sha256", ROUTING: "development_manifest"}.get(
        path, "manifest"
    )
    check(digest(manifest), binding[key], manifest.name)
    if path in (ROUTING, LEXICON, SCALING):
        start = read(results / "unseal_start_receipt.json")
        keys = {
            ROUTING: (
                "binding_sha256",
                "development_manifest_sha256",
                "evaluator_sha256",
            ),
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


def routing(folder: Path, frozen: Record) -> Record:
    output = folder / "results"
    receipt = read(output / "unseal_start_receipt.json")
    check(
        [
            receipt["items"],
            receipt["retries"],
            receipt["claim_absent_before_start"],
            receipt["endpoint_cache_absent_before_start"],
        ],
        [250, 0, True, True],
        "routing start receipt",
    )
    held = read(output / "heldout_summary.json")
    rows = held["rows"]
    for key, row in rows.items():
        check(sum(row["by_domain"].values()), row["correct"], key)
        check(row["correct"] / 250, row["accuracy"], key)
    router = rows["label_free_lcb_super_target"]
    single = rows["best_single_specialist"]
    check(rows["forecast_7b"], rows["post_emergence_damped_flow_7b"], "forecast")
    effects = {
        "A": router["accuracy"] - single["accuracy"],
        "B": min(rows[k]["kl"] for k in ("unchanged_3b", "temperature_scaled_3b"))
        - rows["forecast_7b"]["kl"],
    }
    for key, effect in effects.items():
        result = held["contrasts"][key]
        check(effect, result["effect"], key)
        check(result["adjusted"][0] > 0, result["passes"], key)
    return {
        "mode": "aggregate and digest",
        "items": 250,
        "correct": [router["correct"], single["correct"]],
        "contrasts": held["contrasts"],
        "external": {
            "volume": "muat-refinement-vol",
            "paired_results.safetensors": "8a6712f634c38b3f255e2405098bff576af93d32e3710ffce1380bc65179043c",
        },
    }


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


def gsvd(folder: Path, frozen: Record) -> Record:
    sources = frozen["sources"]
    check(len(sources), 104, "GSVD sources")
    for name, pin in sources.items():
        check(source_digest(folder.parents[2] / study_path(name, pin)), pin, name)
    results = folder / "results"
    held = read(results / "heldout.json")
    scope = read(results / "panel_reuse_scope.json")
    check(
        digest(results / "panel_reuse_scope.json"), held["scope_sha256"], "reuse scope"
    )
    for row in (scope, held):
        check(row["binding_sha256"], digest(folder / BINDING), "GSVD binding")
    check(held["selected"], frozen["selected"], "selected configuration")
    check(
        [scope["previously_scored_test_items"], scope["prior_validation_items"]],
        [192, 64],
        "panel reuse",
    )
    arms = held["configurations"]
    for name, arm in arms.items():
        check(arm["correct"] / 256, arm["accuracy"], name)

    def diff(a: str, b: str) -> float:
        return float(arms[a]["accuracy"] - arms[b]["accuracy"])

    effects = {
        "A": diff("native", "prior"),
        "B": (diff("small_gate", "small_base") + diff("compact_gate", "compact_base"))
        / 2,
    }
    for key, names, cap in (
        ("A", ("native", "prior"), 1.01),
        ("B", ("small_gate", "compact_gate"), 1.005),
    ):
        contrast = held["contrasts"][key]
        check(effects[key], contrast["difference"], key)
        check(
            all(0 < arms[n]["anchor_ppl_ratio"] <= cap for n in names),
            contrast["anchor_gate_passed"],
            key,
        )
    return {
        "mode": "aggregate and digest",
        "sources": len(sources),
        "prior_test": 192,
        "prior_validation": 64,
        "configurations": arms,
        "contrasts": held["contrasts"],
        "external": {"paired.safetensors": held["paired_safetensors_sha256"]},
    }


def paired(values: torch.Tensor, seed: int) -> Record:
    check(list(values.shape), [256], "paired observations")
    generator = torch.Generator().manual_seed(seed)
    indices = (
        torch.randint(64, (DRAWS, 4, 64), generator=generator)
        + torch.arange(4)[None, :, None] * 64
    )
    draws = values[indices].mean((1, 2))
    lo, left, right = torch.quantile(
        draws, torch.tensor([0.0125, 0.025, 0.975], dtype=torch.float64)
    ).tolist()
    return {
        "estimate": float(values.mean()),
        "lower_98_75": lo,
        "descriptive_95": [left, right],
    }


def vectors(folder: Path, seed: int, binding_key: str) -> Record:
    data = read(folder / "results/heldout_paired_vectors.json")
    check(data["manifest_sha256"], digest(folder / MANIFEST), "vector manifest")
    check(data[binding_key], digest(folder / BINDING), "vector binding")
    check(
        [data["bootstrap"][k] for k in ("seed", "draws")], [seed, DRAWS], "resampling"
    )
    return data


def growth(folder: Path, frozen: Record) -> Record:
    data = vectors(folder, 37829, "binding_sha256")
    check(data["domains"], ["Python", "SQLite", "Math", "Logic"], "domain order")
    contrasts = {}
    controls = {}
    for receiver, storage in (("smol", 132496), ("qwen", 123664)):
        group = data["receivers"][receiver]
        arms = group["arms"]
        check(
            [a["arm"] for a in arms],
            frozen["selected"][receiver],
            "validation selection",
        )
        hits, losses = [], []
        for arm in arms:
            acc = torch.tensor(arm["paired_correct"], dtype=torch.float64)
            kl = torch.tensor(arm["paired_kl"], dtype=torch.float64)
            check([acc.numel(), kl.numel()], [256, 256], "panel length")
            check(bool(((acc == 0) | (acc == 1)).all()), True, "binary observations")
            check(
                acc.view(4, 64).sum(1, dtype=torch.int64).tolist(),
                arm["correct_by_domain"],
                "domain counts",
            )
            check(float(acc.mean()), arm["accuracy"], "accuracy")
            check(float(kl.mean()), arm["kl"], "mean KL")
            hits.append(acc)
            losses.append(kl)
        routed, merged, beam, greedy, _, iso = hits
        check([arms[i]["rank"] for i in (0, 1, 5)], [64, 64, 69], "rank controls")
        check(
            [arms[i]["floats"] for i in (0, 5)], [storage, storage], "matched storage"
        )
        eligible = all(0 < arms[i]["anchor_ratio"] <= 1.005 for i in (0, 5))
        match = paired(routed - iso, 37829)
        contrasts[receiver + "_routed_minus_gsvd_accuracy"] = dict(
            **match,
            both_admissible=eligible,
            survives_matching=eligible and match["lower_98_75"] > 0,
        )
        prose = group["development_prose"]["near_domain_prose"]
        controls[receiver] = {
            "rank": 69,
            "matched_floats": storage,
            "merged_floats": arms[1]["floats"],
            "technical_firing": [prose["firing_passages"], prose["passages"]],
        }
        if receiver == "smol":
            check(merged.tolist(), iso.tolist(), "fixed head correctness")
            a = paired(routed - merged, 37829)
            b = paired(losses[3] - losses[2], 37829)
            contrasts["A_routed_minus_merged_accuracy"] = dict(
                **a,
                passes=a["lower_98_75"] > 0 and 0 < arms[0]["anchor_ratio"] <= 1.005,
            )
            contrasts["B_greedy_minus_beam_kl"] = dict(
                **b,
                passes=b["lower_98_75"] > 0,
                beam_minus_greedy_accuracy=float((beam - greedy).mean()),
            )
    check(contrasts, data["contrasts"], "growth contrasts")
    return {
        "items": 256,
        "seed": 37829,
        "draws": DRAWS,
        "contrasts": contrasts,
        "controls": controls,
    }


def recursion(folder: Path, frozen: Record) -> Record:
    data = vectors(folder, 81731, "scorer_binding_sha256")
    domains = (
        "python_code",
        "sql_query",
        "state_tracking_dyck_automata",
        "symbolic_math_logic",
    )
    check(data["strata"], [d for d in domains for _ in range(64)], "strata")
    check(
        data["generator_keys"],
        [160 * i + j for i in range(4) for j in range(96, 160)],
        "item order",
    )
    check(len(set(data["item_sha256"])), 256, "unique prompts")
    results = {}
    for key in ("A", "B"):
        row = data["contrasts"][key]
        values = torch.tensor(row["paired_differences"], dtype=torch.float64)
        result = paired(values, 81731)
        check(result["estimate"], row["estimate"], key)
        check(result["lower_98_75"], row["lower"], key)
        results[key] = dict(**result, passes=result["lower_98_75"] > 0)
    return {"items": 256, "seed": 81731, "draws": DRAWS, "contrasts": results}


def purification(folder: Path, frozen: Record) -> Record:
    results = folder / "results"
    data = read(results / "heldout_paired_orbits.json")
    report = read(results / "heldout_report.json")
    audit = read(results / "blinded_key_audit.json")
    receipt = read(results / "unseal_receipt.json")
    hashes = audit["sha256"]
    check(
        digest(results / "heldout_report.json"), data["report_sha256"], "orbit report"
    )
    check(
        digest(results / "unseal_receipt.json"),
        hashes["receipt.json"],
        "blinded receipt",
    )
    for record in (data, report, audit, receipt):
        check(record["manifest"], digest(folder / MANIFEST), "orbit manifest")
    for record in (data, report):
        check(
            record["reference_sha256"], hashes["reference_key.json"], "independent key"
        )
    check(
        [data["predictions_sha256"], receipt["predictions"]],
        [hashes["predictions.safetensors"]] * 2,
        "blinded predictions",
    )
    check(
        [
            audit["exact_question_ids"],
            audit["duplicate_keys"],
            audit["integer_answers_0_to_3"],
        ],
        [True, 0, True],
        "key audit",
    )
    rows = data["orbits"]
    check([len(rows), len({r["orbit_id"] for r in rows})], [64, 64], "whole orbits")
    check(
        [data["bootstrap"][k] for k in ("seed", "draws", "alpha")],
        [87109, DRAWS, 0.025 / 3],
        "orbit bootstrap",
    )
    index = torch.randint(
        64, (DRAWS, 64), generator=torch.Generator().manual_seed(87109)
    )
    index = torch.cat([torch.arange(64)[None], index])
    edit = "orbit_and_verifier_clamped_compile"
    ratio = report["native"][edit]["ppl_ratio"]
    check(ratio, data["C_ppl_ratio"], "anchor gate")
    for row in rows:
        acc = row["accuracy"]
        prefixes = [
            f"target_{r}_{d}_" for r, d in product(("small", "tiny"), ("coder", "math"))
        ]
        check(
            sum(
                acc[p + "compact_anchor_transport"]
                - acc[p + "same_scale_base_transport"]
                for p in prefixes
            )
            / 4,
            row["A"],
            "orbit A",
        )
        check(acc[edit] - acc["small"], row["C"], "orbit C")

    def means(field: str, arm: str | None = None) -> torch.Tensor:
        items = [r[field] if arm is None else r[field][arm] for r in rows]
        return torch.tensor(items, dtype=torch.float64)[index].mean(1)

    pool = data["pool"]
    members = data["members"]
    samples = {
        "A": means("A"),
        "B": torch.stack([means("choice_nll", m) for m in members]).amin(0)
        - means("choice_nll", pool),
        "B_accuracy_secondary": means("accuracy", pool)
        - torch.stack([means("accuracy", m) for m in members]).amax(0),
        "C": means("C"),
    }
    contrasts = {}
    for name, draws in samples.items():
        point = float(draws[0])
        lower = float(torch.quantile(draws[1:], 0.025 / 3))
        check({"estimate": point, "lower": lower}, report["contrasts"][name], name)
        contrasts[name] = {"estimate": point, "lower": lower}
        if name != "B_accuracy_secondary":
            contrasts[name]["passes"] = lower > 0 and (name != "C" or 0 < ratio <= 1.01)
    return {
        "orbits": 64,
        "draws": DRAWS,
        "seed": 87109,
        "contrasts": contrasts,
        "C_ppl_ratio": ratio,
        "bindings": hashes,
    }


def bridge_pairs(folder: Path, frozen: Record) -> Record:
    """Use the checksummed pure statistics module, with no scorer or model imports."""
    file = folder / "results/heldout_paired_vectors.json"
    rows = json.loads(file.read_bytes())
    with study_imports(folder):
        paired_module = import_module("paired")
        check(
            [paired_module.SEED, paired_module.DRAWS, paired_module.TAIL],
            [513071, DRAWS, 0.025 / 3],
            "bridge bootstrap",
        )
        result = paired_module.replay(rows, frozen["small"], frozen["order"])
    summary = {
        "binding": digest(folder / BINDING),
        "vectors": digest(file),
        "count": len(rows),
        "results": result,
    }
    check(summary, read(folder / "results/heldout_summary.json"), "bridge summary")
    return summary


def bridge(folder: Path, frozen: Record) -> Record:
    check(frozen["access"], {"heldout": 0, "base_7b": 0}, "development access")
    check(frozen["revisions"], read(folder / "revisions.json"), "bridge revisions")
    order = frozen["order"]
    check([len(order), len({key for key, _ in order})], [375, 375], "bridge order")
    families = Counter(cluster for _, cluster in order)
    domains = {key.split("/")[0] for key in families}
    check(len(domains), 5, "bridge domains")
    for domain in domains:
        check(
            sorted(n for k, n in families.items() if k.startswith(domain + "/")),
            [37, 38],
            domain,
        )
    summary = bridge_pairs(folder, frozen)
    # Ordered draws AA, AB, BA, BB contain 2, 1, 1, 0 copies of family A.
    rng = random.Random(summary["results"]["seed"])
    patterns = {
        tuple((2, 1, 1, 0)[rng.randrange(4)] for _ in domains) for _ in range(DRAWS)
    }
    check(len(patterns), 243, "bridge family multiplicities")
    return {
        **summary,
        "domains": len(domains),
        "families": len(families),
        "families_per_domain": 2,
        "multiplicity_patterns": len(patterns),
    }


REPLAYS: dict[Path, Callable[[Path, Record], Record]] = {
    COSCALING: coscaling,
    ROUTING: routing,
    LEXICON: lexicon,
    SCALING: scaling,
    GSVD: gsvd,
    GROWTH: growth,
    RECURSION: recursion,
    PURIFICATION: purification,
    BRIDGE: bridge,
}
