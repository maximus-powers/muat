"""Audit the published, task-level comparison without local data or weights."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent


def test_frozen_selection_and_eight_task_analysis():
    seal = HERE / "frozen_v2_manifest.json"
    plan = json.loads(seal.read_text())
    report = json.loads((HERE / "study_summary.json").read_text())
    assert report["seal_sha256"] == hashlib.sha256(seal.read_bytes()).hexdigest()
    assert len(plan["conditions"]) == 10
    assert len(plan["analysis_plan"]["allowed_development"]["train"]) == 96
    assert len(plan["analysis_plan"]["model_sha256"]) == 6
    assert plan["analysis_plan"]["skip_gate"]["ReZero-StrictUnseenSkip"] == 0
    for arm, name in plan["selected"].items():
        choices = [c for c in plan["conditions"] if c["arm"] == arm]
        winner = min(
            choices, key=lambda c: (c["selected"]["kl"], c["lr"], c["selected"]["step"])
        )
        assert winner["file"] == name
        assert winner["selected"]["kl"] == min(
            r["kl"] for c in choices for r in c["history"]
        )
    controls = report["controls_from"]
    assert report["assignment"]["assignments"] == 40320
    assert report["assignment"]["identity"] == pytest.approx(
        report["methods"][controls]["split1"]["means"]["kl"]
    )
    assert len(report["methods"]) == 8
    assert len(report["emitted_sha256"]) == 35
    for arm, groups in report["methods"].items():
        for group, panel in groups.items():
            rows = [
                entries[arm]
                for k, entries in report["rows"].items()
                if k.startswith(group + ".")
            ]
            assert len(rows) == (3 if group == "split1" else 1)
            assert all(len(row) == 8 for row in rows)
            values = np.array([[t["kl"] for t in layout] for layout in rows])
            np.testing.assert_allclose(values.mean(0), panel["task_kl"])
            assert panel["means"]["kl"] == pytest.approx(values.mean())
    original = HERE.with_name("from_scratch_bakeoff") / "study_summary.json"
    assert report["wave0"] == json.loads(original.read_text())["methods"]


def test_supplementary_solve_matches_ridge():
    import torch
    from ridge_latency import triangular_head
    from weight_decoding.hillclimb_v2 import ridge_head

    torch.manual_seed(20261215)
    h = torch.randn(2, 256, 64, dtype=torch.float64)
    p = torch.randn(2, 256, 10, dtype=torch.float64).log_softmax(-1)
    actual = triangular_head(h, p, 10 * torch.eye(64, dtype=h.dtype))
    torch.testing.assert_close(actual, ridge_head(h, p, 10))
    data = json.loads((HERE / "ridge_latency.json").read_text())
    assert data["max_head_error"] < 1e-4 and data["samples"] == 120
