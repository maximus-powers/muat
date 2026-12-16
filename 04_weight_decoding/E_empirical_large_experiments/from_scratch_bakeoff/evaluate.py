"""Require a complete training seal, then commit the interior fit before frontier access."""

from __future__ import annotations

import csv
import hashlib
import io
import subprocess
from pathlib import Path

import numpy as np
import torch
from design import SEEN, SOURCE, TEST, UNSEEN, selected, tasks
from frozen import CONTROLS, bounded, reserve
from inference import assignment, paired, surface
from subjects import batch, names, read
from teachers import load_rows
from weight_decoding.from_scratch_heads import ARMS, student

from tooling.harness.local_study import (
    MIB,
    PROTOCOL,
    fetch,
    file_hash,
)

FIT = "a3_interior_fit_and_frontier_predictions.json"


def verify_predictions(state, seal, expected):
    path = state / FIT
    if not expected or file_hash(path) != expected:
        raise RuntimeError("Expected the interior fit digest")
    relative = Path(__file__).resolve().with_name(FIT).relative_to(Path.cwd())
    committed = subprocess.check_output(["git", "show", f"HEAD:{relative}"])
    if hashlib.sha256(committed).hexdigest() != expected:
        raise RuntimeError("Commit the predictions before scoring frontier cells")
    fit = read(path)
    if (
        fit["training_seal_sha256"] != seal
        or len(fit["fit"]["predicted_frontier"]) != 8
    ):
        raise RuntimeError("Unlinked fit")
    return fit


def test_rows(state):
    dest = state / "test.parquet"
    if not dest.exists():
        fetch(SOURCE + "/test-00000-of-00001.parquet", dest, 23772751, TEST)
    if file_hash(dest) != TEST:
        raise RuntimeError("Official test digest mismatch")
    x, y = load_rows(dest, 10000)
    if not np.array_equal(np.bincount(y), np.full(100, 100)):
        raise ValueError("Unexpected class counts")
    return x, y


def test_panel(images, labels, split):
    x = []
    y = []
    mapping = tasks()
    for key in names(split):
        classes = mapping[key]
        rows = selected(labels, list(range(len(labels))), classes)
        slots = np.full(100, -1, dtype=np.int64)
        slots[classes] = np.arange(10)
        x.append(images[rows])
        y.append(torch.from_numpy(slots[labels[rows]]))
    return torch.stack(x), torch.stack(y)


def metrics(a, b, pred, y):
    logp = a.double().log_softmax(-1)
    kl = (logp.exp() * (logp - pred.double().log_softmax(-1))).sum(-1).mean(-1)
    if not torch.isfinite(kl).all():
        raise ArithmeticError("Nonfinite test KL")
    ta, tb, s = (z.argmax(-1) for z in (a, b, pred))
    disagreements = ta != tb
    out = []
    for i in range(len(y)):
        mask = disagreements[i]

        def rate(v):
            return float(v.double().mean())

        out.append(
            {
                "kl": float(kl[i]),
                "teacher_a_accuracy": rate(ta[i] == y[i]),
                "teacher_b_accuracy": rate(tb[i] == y[i]),
                "student_accuracy": rate(s[i] == y[i]),
                "teacher_a_agreement": rate(s[i] == ta[i]),
                "disagreements": int(mask.sum()),
                "agreement_on_disagreements": rate(s[i][mask] == ta[i][mask])
                if mask.any()
                else None,
            }
        )
    return out


class Evaluation:
    def __init__(self, store, *, interior):
        state = store.state
        self.students = store.students
        self.state = state
        self.interior = interior
        x, y = test_rows(state)
        self.rows = {
            s: test_panel(x, y, s)
            for s in (["unseen"] if interior else ["seen", "unseen", "fresh"])
        }
        self.teachers = {}

    @torch.no_grad()
    def run(self, key, split, graph, shift=0):
        if self.interior and (
            key not in {f"cell{i:02d}" for i in range(20)}
            or split != "unseen"
            or graph not in SEEN
            or shift
        ):
            raise ValueError("Evaluation is restricted to the interior")
        x, y = self.rows[split]

        def predict(w):
            return torch.cat(
                [student(part.to("mps"), graph, w).cpu() for part in x.split(125, 1)],
                dim=1,
            )

        if (split, graph) not in self.teachers:
            logits = []
            for rep in ("a", "b"):
                w = batch(self.state / "teachers", names(split), graph, rep, "mps")
                logits.append(predict(w))
                del w
            self.teachers[split, graph] = logits
        prefix = f"{split}.{graph}."
        weights = {
            k[len(prefix) :]: v.roll(-shift, 0).to("mps")
            for k, v in self.students[key].items()
            if k.startswith(prefix)
        }
        return metrics(*self.teachers[split, graph], predict(weights), y)

    def panel(self, key, split, shift=0):
        by_graph = {g: self.run(key, split, g, shift) for g in SEEN}
        losses = np.array([[item["kl"] for item in row] for row in by_graph.values()]).T
        return {
            "task_kl": losses.mean(1).tolist(),
            "mean_kl": float(losses.mean()),
            "graphs": by_graph,
        }


def prediction_errors(rows, predicted):
    delta = np.array([r["mean_kl"] for r in rows]) - predicted
    return {"mae": float(abs(delta).mean()), "rmse": float(np.sqrt((delta**2).mean()))}


def score_remaining(ev, sealed, fit):
    frontier = [ev.panel(f"cell{i:02d}", "unseen") for i in range(20, 28)]
    fresh = [ev.panel(f"cell{i:02d}", "fresh") for i in range(29)]
    sensitivity = ev.panel("cell28", "unseen")
    pred = fit["fit"]["predicted_frontier"]
    scaling = {
        "frontier": frontier,
        "fresh": fresh[:28],
        "original_errors": prediction_errors(frontier, pred),
        "fresh_errors": prediction_errors(fresh[20:28], pred),
        "sensitivity": {"original": sensitivity, "fresh": fresh[28]},
    }
    methods = {**sealed["selected"], **{name: name for name in CONTROLS}}
    scores = {}
    for arm, key in methods.items():
        scores[arm] = {
            "split1": ev.panel(key, "unseen"),
            "residual_seen": ev.run(key, "seen", UNSEEN),
            "residual_unseen": ev.run(key, "unseen", UNSEEN),
        }
    costs = np.empty((8, 8, 3))
    for shift in range(8):
        panel = ev.panel(sealed["control_source"], "unseen", shift)
        for j, g in enumerate(SEEN):
            for i, row in enumerate(panel["graphs"][g]):
                costs[i, (i + shift) % 8, j] = row["kl"]
    diff = (
        np.array(scores[ARMS[1]]["split1"]["task_kl"])
        - scores[ARMS[2]]["split1"]["task_kl"]
    )
    return {
        "scaling": scaling,
        "bakeoff": scores,
        "paired": paired(diff),
        "assignment": assignment(costs),
        "assignment_costs": costs.tolist(),
    }


def commit_predictions(state, sha):
    """Commit only the sealed prediction file, leaving unrelated staging intact."""
    path = Path(__file__).resolve().with_name(FIT)
    relative = str(path.relative_to(Path.cwd()))
    if (
        subprocess.check_output(["git", "branch", "--show-current"], text=True).strip()
        != "feat/yoneda-mac-preflagship"
    ):
        raise RuntimeError("Unexpected checkout")
    with path.open("xb") as f:
        f.write((state / FIT).read_bytes())
    if file_hash(path) != sha:
        raise RuntimeError("Changed predictions")
    subprocess.run(["git", "add", "--", relative], check=True)
    subprocess.run(
        [
            "git",
            "commit",
            "--only",
            "-m",
            "Freeze interior scaling fit and eight frontier predictions",
            "--",
            relative,
        ],
        check=True,
    )


def summary_csv(state, results):
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "method",
            "panel",
            "task",
            "graph",
            "kl",
            "student_accuracy",
            "teacher_a_accuracy",
            "teacher_b_accuracy",
            "teacher_a_agreement",
            "disagreements",
            "agreement_on_disagreements",
        ]
    )
    for arm, record in results["bakeoff"].items():
        for panel, graphs in [
            ("split1", record["split1"]["graphs"]),
            ("residual_seen", {UNSEEN: record["residual_seen"]}),
            ("residual_unseen", {UNSEEN: record["residual_unseen"]}),
        ]:
            for graph, rows in graphs.items():
                for i, row in enumerate(rows):
                    writer.writerow(
                        [
                            arm,
                            panel,
                            i,
                            graph,
                            *[
                                row[k]
                                for k in (
                                    "kl",
                                    "student_accuracy",
                                    "teacher_a_accuracy",
                                    "teacher_b_accuracy",
                                    "teacher_a_agreement",
                                    "disagreements",
                                    "agreement_on_disagreements",
                                )
                            ],
                        ]
                    )
    raw = output.getvalue().encode()
    if len(raw) > MIB:
        raise ValueError("Oversize summary")
    path = state / "bakeoff.csv"
    with path.with_suffix(".tmp").open("xb") as f:
        f.write(raw)
    path.with_suffix(".tmp").replace(path)
    return file_hash(path)


def evaluate(store, seal):
    state = store.state
    reserve(96)
    sealed = store.verify(seal)
    binding = {
        "protocol_v2_sha256": PROTOCOL,
        "training_seal_sha256": seal,
        "official_test_sha256": TEST,
    }
    ev = Evaluation(store, interior=True)
    interior = [ev.panel(f"cell{i:02d}", "unseen") for i in range(20)]
    del ev
    fit = surface([row["mean_kl"] for row in interior])
    reserve(64)
    predictions = bounded(
        state / FIT, dict(**binding, interior=interior, fit=fit), 4 * MIB
    )
    print("interior", predictions)
    commit_predictions(state, predictions)
    locked = verify_predictions(state, seal, predictions)
    reserve(48)
    store.verify(seal)
    ev = Evaluation(store, interior=False)
    results = score_remaining(ev, sealed, locked)
    csv_hash = summary_csv(state, results)
    sha = bounded(
        state / "study_a_results.json",
        dict(
            **binding,
            predictions_sha256=predictions,
            summary_sha256=csv_hash,
            **results,
        ),
        12 * MIB,
    )
    print("remaining", sha)
    bounded(
        state / "study_a_complete.json",
        dict(
            **binding,
            predictions_sha256=predictions,
            results_sha256=sha,
            summary_sha256=csv_hash,
        ),
        MIB,
    )
