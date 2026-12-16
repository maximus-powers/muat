"""Bind the full analysis plan before admitting evaluation subjects or images."""

from __future__ import annotations

import csv
import fcntl
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(
    0, str(Path(__file__).resolve().parent.with_name("from_scratch_bakeoff"))
)

from design import TEST
from development import (
    BASE,
    HERE,
    SEEN,
    SPLIT,
    STATE,
    TEACHERS,
    Development,
    identities,
    tensor_hash,
)
from evaluate import metrics, test_panel, test_rows
from fit import SEAL, criterion, recover, reserve, sources
from inference import assignment, paired
from subjects import batch, names, panels, read, verify_teachers
from weight_decoding.from_scratch_heads import student
from weight_decoding.hillclimb_v2 import ARMS, Decoder, ridge_head, trunk

from tooling.harness.local_study import file_hash

STRICT = "ReZero-StrictUnseenSkip"
AUG = "ReZero-SkipAugmented"
MEAN, SHUFFLE = "Constant-MeanProbe", "Shuffled-Probe"
BASELINES = BASE / "study_summary.json"
RESULT = HERE / "study_summary.json"


def imported_sources():
    root = Path.cwd()
    paths = {Path(__file__).resolve(), BASELINES}
    for module in list(sys.modules.values()):
        path = getattr(module, "__file__", None)
        if path and path.endswith(".py"):
            path = Path(path).resolve()
            if path.is_relative_to(root) and path.relative_to(root).parts[0] in (
                "03_weight_decoding",
                "tooling",
            ):
                paths.add(path)
    return {str(path.relative_to(root)): file_hash(path) for path in sorted(paths)}


def baseline_tasks():
    path = STATE / "bakeoff.csv"
    if file_hash(path) != read(BASELINES)["completion"]["summary_sha256"]:
        raise ValueError("Prior panel digest mismatch")
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    out = {}
    for name in (
        "Origin-ZeroBase",
        "SANE-ChunkParallel",
        "PDiff-WeightMSEFlow",
        "PDiff-FunctionalFlow",
        "OperatorBasis-Parallel",
    ):
        for group in ("split1", "residual_seen", "residual_unseen"):
            subset = [r for r in rows if r["method"] == name and r["panel"] == group]
            for key in ("kl", "student_accuracy"):
                values = []
                for i in range(8):
                    observations = [
                        float(r[key]) for r in subset if int(r["task"]) == i
                    ]
                    if len(observations) != (3 if group == "split1" else 1):
                        raise ValueError("Incomplete prior comparison")
                    values.append(float(np.mean(observations)))
                out[name, group, key] = np.array(values)
    return out


def instantiate(plan):
    records = plan["conditions"]
    if len(records) != 10 or any(item["source"] != sources() for item in records):
        raise ValueError("Unexpected fit sources or incomplete run")
    models = {}
    for arm in ARMS:
        choices = [item for item in records if item["arm"] == arm]
        if sorted(c["lr"] for c in choices) != plan["plan"]["learning_rates"]:
            raise ValueError("Incomplete learning-rate comparison")
        selected = min(choices, key=criterion)
        if selected["file"] != plan["selected"][arm]:
            raise ValueError("Changed model selection")
        models[AUG if arm == ARMS[4] else arm] = recover(selected)
    base = models[models[AUG].mechanism]
    strict = Decoder(ARMS[4], base.penalty, mechanism=base.arm).to("mps").eval()
    # With no training skip the gate has no gradient and stays exactly zero.
    strict.load_state_dict({**base.state_dict(), "alpha": strict.alpha.detach()})
    models[STRICT] = strict
    eligible = [r for r in records if r["arm"] != ARMS[0]]
    if min(eligible, key=criterion)["arm"] != plan["control_source"]:
        raise ValueError("Unexpected control source")
    return models


def freeze(plan, models):
    if plan["teachers_sha256"] != TEACHERS or plan["split_sha256"] != SPLIT:
        raise ValueError("Changed panel")
    _, split = identities(STATE)
    extra = {
        "design": "Paired follow-up on the existing benchmark, no exclusions or retuning",
        "allowed_development": {
            "train": split["nested_order"][:96],
            "validation": names("val"),
            "layouts": SEEN,
            "row_hashes": split["row_hashes"],
            "temperature": 2,
        },
        "primary": "Split 1 task-mean T=1 KL of the validation-selected generator minus Wave0-SANE-ChunkParallel",
        "selection": "Minimum mean KL on 24 validation teachers, then LR, step, arm order. Ascending penalty within ties. Direct is diagnostic. Augment best non-augmented generator.",
        "residual_comparisons": ["Origin-ZeroBase", "PDiff-WeightMSEFlow", STRICT, AUG],
        "controls": [MEAN, SHUFFLE],
        "test_sha256": TEST,
        "source_sha256": imported_sources(),
        "model_sha256": {k: tensor_hash(m.state_dict()) for k, m in models.items()},
        "strict_source": models[STRICT].mechanism,
        "skip_gate": {k: float(models[k].alpha.detach().tanh()) for k in (STRICT, AUG)},
        "analysis": "Eight tasks, average layouts first. 1000 paired bootstrap draws. All 40320 coherent assignments. No held-out gradient steps.",
    }
    extra = json.loads(json.dumps(extra))
    if "analysis_plan" in plan:
        if plan["analysis_plan"] != extra:
            raise RuntimeError("Analysis plan changed")
    else:
        plan["analysis_plan"] = extra
        temporary = SEAL.with_suffix(".pending")
        temporary.write_text(
            json.dumps(plan, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        temporary.replace(SEAL)
    digest = file_hash(SEAL)
    print("sealed before held-out access", digest, flush=True)
    return digest


def summarize(rows):
    by_task = {
        key: np.mean([[r[key] for r in panel] for panel in rows], axis=0)
        for key in rows[0][0]
    }
    return {
        "means": {key: float(values.mean()) for key, values in by_task.items()},
        "task_kl": by_task["kl"].tolist(),
        "task_accuracy": by_task["student_accuracy"].tolist(),
        "disagreement_count": sum(r["disagreements"] for group in rows for r in group),
    }


def benchmark(model, data):
    graph = SEEN[0]
    p = data.validation[graph][0][:1]
    h = trunk(data.probe[:1], model.filters(p, graph, False), graph)
    timings = []
    for _ in range(110):
        torch.mps.synchronize()
        start = time.perf_counter_ns()
        ridge_head(h, p, model.penalty)
        torch.mps.synchronize()
        timings.append((time.perf_counter_ns() - start) / 1e6)
    return {
        "single_head_median_ms": float(np.median(timings[10:])),
        "p95_ms": float(np.percentile(timings[10:], 95)),
        "warmups": 10,
        "samples": 100,
    }


@torch.no_grad()
def score():
    reserve()
    if shutil.disk_usage("/Users/max").free < 35 * 1024**3:
        raise OSError("Insufficient aggregate disk headroom")
    plan = read(SEAL)
    models = instantiate(plan)
    dev = Development()
    if tensor_hash({"mean": dev.mean}) != plan["mean_sha256"]:
        raise RuntimeError("Development mean changed")
    timing = benchmark(models[ARMS[3]], dev)
    seal = freeze(plan, models)
    if file_hash(SEAL) != seal or verify_teachers(STATE) != TEACHERS:
        raise ValueError("Incomplete verification")
    winner = AUG if plan["control_source"] == ARMS[4] else plan["control_source"]
    sums = {arm: {} for arm in [*models, MEAN, SHUFFLE]}
    costs = np.empty((8, 8, 3))
    raw = {}
    emitted = {}
    if file_hash(STATE / "test.parquet") != TEST:
        raise ValueError("Unexpected official test file")
    images, labels = test_rows(STATE)
    for split, graph in panels(False):
        x, y = test_panel(images, labels, split)
        group = "split1" if graph in SEEN else f"residual_{split}"
        key = f"{group}.{graph}"
        raw[key] = {}

        def predict(weights, graph=graph, x=x):
            return torch.cat(
                [
                    student(part.to("mps"), graph, weights).cpu()
                    for part in x.split(125, 1)
                ],
                1,
            )

        a, b = [
            batch(STATE / "teachers", names(split), graph, rep, "mps")
            for rep in ("a", "b")
        ]
        p = a["probe_logp"]
        ta, tb = predict(a), predict(b)
        for arm, group_rows in sums.items():
            model = models.get(arm, models[winner])
            response = (
                dev.mean if arm == MEAN else p.roll(-1, 0) if arm == SHUFFLE else p
            )
            if arm == ARMS[0]:
                pred = torch.cat(
                    [
                        model(dev.probe, response, graph, v.to("mps")).cpu()
                        for v in x.split(125, 1)
                    ],
                    1,
                )
            else:
                w = model.emit(dev.probe, response, graph)
                emitted[f"{key}.{arm}"] = tensor_hash(w)
                pred = predict(w)
            records = metrics(ta, tb, pred, y)
            for j, row in enumerate(records):
                da, db, ds = (t[j].argmax(-1) for t in (ta, tb, pred))
                mask = da != db
                row["b_agreement_on_disagreements"] = float(
                    (ds[mask] == db[mask]).double().mean()
                )
            raw[key][arm] = records
            group_rows.setdefault(group, []).append(records)
            if arm == winner and group == "split1":
                for shift in range(8):
                    shifted = (
                        predict({k: v.roll(-shift, 0) for k, v in w.items()})
                        if shift
                        else pred
                    )
                    for i, row in enumerate(metrics(ta, tb, shifted, y)):
                        costs[i, (i + shift) % 8, SEEN.index(graph)] = row["kl"]
        print("scored", key, flush=True)
    summary = {
        arm: {g: summarize(rows) for g, rows in groups.items()}
        for arm, groups in sums.items()
    }
    prior = baseline_tasks()
    baseline = read(BASELINES)["methods"]
    sane = np.array(baseline["SANE-ChunkParallel"]["split1_task_kl"])
    comparisons = {}
    for arm, groups in summary.items():
        comparisons[arm] = {
            "split1_vs_sane": paired(groups["split1"]["task_kl"] - sane)
        }
        for group, row in groups.items():
            for (ref, panel, metric), values in prior.items():
                if group == panel:
                    metric_name = "task_kl" if metric == "kl" else "task_accuracy"
                    comparisons[arm][f"{group}.{metric_name}.minus.Wave0-{ref}"] = (
                        paired(np.array(row[metric_name]) - values)
                    )
            for ref in (ARMS[0], STRICT, MEAN, SHUFFLE):
                for metric in ("task_kl", "task_accuracy"):
                    diff = np.array(row[metric]) - summary[ref][group][metric]
                    comparisons[arm][f"{group}.{metric}.minus.{ref}"] = paired(diff)
    if (
        file_hash(SEAL) != seal
        or imported_sources() != plan["analysis_plan"]["source_sha256"]
    ):
        raise RuntimeError("Changed seal or source")
    result = {
        "seal_sha256": seal,
        "ridge": timing,
        "controls_from": winner,
        "methods": summary,
        "assignment": assignment(costs),
        "assignment_costs": costs.tolist(),
        "paired": comparisons,
        "wave0": baseline,
        "emitted_sha256": emitted,
        "rows": raw,
    }
    with RESULT.open("x") as out:
        json.dump(result, out, indent=2, sort_keys=True, allow_nan=False)
        out.write("\n")
    print(file_hash(RESULT), result["assignment"], timing)


if __name__ == "__main__":
    torch.set_num_threads(3)
    with (STATE / "mac_preflagship.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        score()
