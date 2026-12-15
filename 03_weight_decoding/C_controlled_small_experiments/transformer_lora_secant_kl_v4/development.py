"""Reproduce training operators, fixed probe grid and validation signatures."""

import hashlib
import json
from statistics import mean

import torch
from bridge import digest, hashes
from observations import MULTI, freeze_grid
from secants import mix
from study import PLAN, experiment
from transformer import operators

from protocol import CAPS, GRID, OUT, PENALTY, V3, read, sha, write
from refinement import EPS, Bank, derivative


def dev_examples(data, subject, role):
    if (subject.group, role) not in {("train", "fit"), ("val", "fit"), ("val", "val")}:
        raise ValueError("Outside the development split")
    return data.examples(subject, role)


def fit(model, data, subjects, prior):
    updates = []
    for i, s in enumerate(subjects):
        rows = dev_examples(data, s, "fit")
        record = prior["development"][s.key]
        assert record["init_seed"] == PLAN["seed"] + i
        assert digest(rows) == record["fit_sha256"]
        updates.append(operators(model.fit(rows, PLAN["seed"] + i)))
        print(prior["panel"], "fit", s.key, flush=True)
    return updates


def training_ops(train, prior):
    ops = {k: torch.stack([d[k] for d in train]).double() for k in sorted(train[0])}
    assert hashes(ops) == prior["training_bank_sha256"]
    return ops


def prepare(name, model, files, validation=True):
    data = experiment(name)
    prior = read(V3 / f"{name}_v3_val_manifest.json")
    subjects = data.roster()[: 20 if validation else 16]
    assert [s.key for s in subjects] == prior["order"][: len(subjects)]
    assert [s.group for s in subjects] == ["train"] * 16 + ["val"] * (
        len(subjects) - 16
    )
    assert files == prior["files"] and PLAN == prior["teacher_config"]
    assert digest(data.probes()) == prior["probe_sha256"]
    updates = fit(model, data, subjects, prior)
    ops = training_ops(updates[:16], prior)
    original, probes, grid = freeze_grid(model, data.probes(), updates[:16])
    payload = json.dumps(grid, sort_keys=True, separators=(",", ":")) + "\n"
    assert hashlib.sha256(payload.encode()).hexdigest() == prior["grid_sha256"]
    assert sha(V3 / f"{name}_grid.json") == prior["grid_sha256"]
    signals = []
    with torch.no_grad():
        for s, delta in zip(subjects, updates, strict=True):
            record = prior["development"][s.key]
            assert (
                hashes({"z": original.signature(delta=delta)})
                == record["signature_sha256"]
            )
            grouped = {k: p.observe(delta) for k, p in probes.items()}
            assert hashes(grouped) == record["grouped_sha256"]
            signals.append(grouped[MULTI])
    probe = probes[MULTI]
    assert probe.base.shape == (384, 33)
    tangents, checks = [], {}
    for s, delta in zip(subjects[:16], updates[:16], strict=True):
        col, check = derivative(probe.observe, delta, details=True)
        tangents.append(col)
        checks[s.key] = {**check, "jvp_sha256": hashes({"jvp": col})}
        print(name, s.key, "relative error", check["relative_error"], flush=True)
    bank = Bank(probe, ops, signals[:16], tangents, PENALTY[name])
    return bank, subjects[16:], signals[16:], checks


def choose(history):
    return min(range(len(history)), key=lambda i: history[i]["mean_kl"])


def validation_path(name):
    return OUT / f"{name}_v4_val_manifest.json"


def validate(name, model, files):
    bank, subjects, observations, checks = prepare(name, model, files)
    prior = read(V3 / f"{name}_v3_val_manifest.json")
    assert len(subjects) == len(observations) == 4
    history = []
    for params in GRID:
        candidates = {
            s.key: bank.predict(target, "OwnProbe", params)
            for s, target in zip(subjects, observations, strict=True)
        }
        scores = [
            r["probe_kl"]
            for arms in candidates.values()
            for arm, r in arms.items()
            if arm.endswith("/Top4Refined")
        ]
        assert len(scores) == 16
        for cap, label in zip(CAPS, ("MassCap1", "MassCapGt1"), strict=True):
            expected = prior["selection"][f"{MULTI}/{label}"]["selected"]
            assert (cap, PENALTY[name]) == (expected["cap"], expected["penalty"])
            actual = [
                arms[f"OwnProbe/FiniteSecant/{cap}/Linear"]["probe_kl"]
                for arms in candidates.values()
            ]
            assert actual == expected["by_variant"], (actual, expected)
        history.append({"params": params, "mean_kl": mean(scores), "rows": candidates})
        print(name, params, mean(scores), flush=True)
    index = choose(history)
    choice = GRID[index]
    rows = {}
    data = experiment(name)
    for i, s in enumerate(subjects):
        donor = (i + 1) % 4
        assert subjects[donor].seed == s.seed and subjects[donor].domain != s.domain
        arms = dict(history[index]["rows"][s.key])
        arms.update(bank.predict(bank.mean, "MeanProbe", choice))
        arms.update(bank.predict(observations[donor], "ShuffledProbe", choice))
        answers = dev_examples(data, s, "val")
        assert digest(answers) == prior["validation_sha256"][s.key]
        batches = model.batches(answers)
        losses = {"Base": model.evaluate(batches, {})["byte_nll"]}
        for arm, item in arms.items():
            args = (
                {} if item["abstained"] else {"delta": mix(bank.ops, item["weights"])}
            )
            losses[arm] = model.evaluate(batches, args)["byte_nll"]
        rows[s.key] = {"donor": subjects[donor].key, "arms": arms, "byte_nll": losses}
        print(name, "validation", s.key, flush=True)
    summary = {
        arm: {
            "byte_nll": mean(row["byte_nll"][arm] for row in rows.values()),
            "probe_kl": mean(row["arms"][arm]["probe_kl"] for row in rows.values()),
        }
        for arm in arms
    }
    summary["Base"] = {
        "byte_nll": mean(row["byte_nll"]["Base"] for row in rows.values()),
        "probe_kl": mean(
            next(iter(row["arms"].values()))["base_kl"] for row in rows.values()
        ),
    }
    write(
        validation_path(name),
        {
            "panel": name,
            "held_out_teachers_opened": False,
            "history": history,
            "selected_index": index,
            "selected": choice,
            "rows": rows,
            "summary": summary,
            **{
                k: prior[k]
                for k in (
                    "development",
                    "files",
                    "order",
                    "teacher_config",
                    "grid_sha256",
                    "training_bank_sha256",
                    "validation_sha256",
                    "probe_sha256",
                    "torch",
                    "transformers",
                )
            },
        },
    )
    return checks


def run(model, files):
    checks = {name: validate(name, model, files) for name in PENALTY}
    errors = [
        row["relative_error"] for panel in checks.values() for row in panel.values()
    ]
    write(
        OUT / "dev_3bv4_jvp_verification.json",
        {
            "reference_epsilon": EPS,
            "epsilon_rule": "6 divided by the Frobenius norm of each exact column",
            "reference_mean_relative_error": mean(
                r["relative_error_at_0.001"]
                for panel in checks.values()
                for r in panel.values()
            ),
            "reference_max_relative_error": max(
                r["relative_error_at_0.001"]
                for panel in checks.values()
                for r in panel.values()
            ),
            "metric": "Frobenius norm of centered difference minus JVP divided by JVP norm",
            "threshold": 0.01,
            "panels": checks,
            "max_relative_error": max(errors),
            "mean_relative_error": mean(errors),
        },
    )
