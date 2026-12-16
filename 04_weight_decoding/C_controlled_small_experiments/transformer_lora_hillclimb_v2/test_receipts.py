"""Independent arithmetic and data-boundary checks for the frozen studies."""

import hashlib
import json
from pathlib import Path
from statistics import mean

import pytest

ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT.with_name("transformer_lora_synthesis")
GATE = "OldBank+ZeroGate"
RIDGE = "LinearizedProbeLogitRidge+ProbeKLCheck"
PROJECTED = "ProjectedBank-SameMixture"
SOFT = "UnconstrainedSoftmax-16Op"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.mark.parametrize("name", ["part1", "compositional"])
def test_commitments_and_probe_only_rules(name):
    freeze = ROOT / f"frozen_3bv2_{name}_manifest.json"
    manifest = json.loads(freeze.read_text())
    receipt = ROOT / f"{name}_commitment.json"
    record = json.loads(receipt.read_text())
    result = json.loads((ROOT / f"{name}_results.json").read_text())
    assert result["commitment_sha256"] == sha(receipt)
    assert record["seal_sha256"] == sha(freeze)
    assert record["archive_sha256"] == sha(ROOT / f"{name}_emissions.b64")
    for path, expected in manifest["sources"].items():
        assert sha(ROOT.parents[2] / path) == expected
    assert len(manifest["development"]) == 20
    assert len(manifest["validation_sha256"]) == 4
    assert not set(manifest["development"]).intersection(record["outputs"])
    assert len(record["outputs"]) == 8
    assert set(record["outputs"]) == set(result["rows"])
    for entry in manifest["selection"].values():
        assert entry["selected"] == min(
            entry["history"], key=lambda row: row["byte_nll"]
        )
        for row in entry["history"]:
            assert len(row["by_variant"]) == 4
            assert row["byte_nll"] == pytest.approx(mean(row["by_variant"]))
    core = manifest["selection"]["SharedChart-FreeCore"]
    assert core["step_zero_exact"] and core["first_gate_gradient"] > 0
    for subject, item in record["outputs"].items():
        assert subject.split(".")[0] != item["shifted"].split(".")[0]
        assert subject.split(".")[-1] == item["shifted"].split(".")[-1]
        log = item["log"]
        assert set(log) == set(manifest["arms"])
        assert log[PROJECTED]["coefficients"] == log[GATE]["coefficients"]
        assert sum(log[SOFT]["coefficients"]) == pytest.approx(1)
        assert min(log[SOFT]["coefficients"]) >= 0
        assert log[GATE]["coefficients"] == pytest.approx(
            [log[GATE]["step"] * w for w in log[SOFT]["coefficients"]]
        )
        for arm in (GATE, RIDGE):
            row = log[arm]
            assert row["steps"][0] == 0
            assert row["l2"] <= 1.000001
            assert row["probe_kl"] == pytest.approx(min(row["grid_kl"]))
            assert row["grid_kl"][0] == pytest.approx(
                log["BaseModel-ZeroLoRA"]["probe_kl"]
            )


@pytest.mark.parametrize("name", ["part1", "compositional"])
def test_seed_first_aggregation_and_components(name):
    result = json.loads((ROOT / f"{name}_results.json").read_text())
    assert len(result["groups"]) == 4
    if name == "part1":
        original = json.loads((ORIGINAL / "study_summary.json").read_text())
        assert result["historical_0.5.0"] == original["methods"]
    for arm, metrics in result["methods"].items():
        for metric, value in metrics.items():
            means = []
            for group, aggregates in result["groups"].items():
                pair = [
                    r for k, r in result["rows"].items() if k.startswith(group + ".")
                ]
                assert len(pair) == 2
                means.append(mean(r["overall"][arm][metric] for r in pair))
                assert aggregates["overall"][arm][metric] == pytest.approx(means[-1])
                if name == "compositional":
                    assert set(aggregates["components"]) == set(group.split("+"))
                    for atom, table in aggregates["components"].items():
                        rows = [r["components"][atom][arm] for r in pair]
                        assert all(row["examples"] == 16 for row in rows)
                        assert table[arm][metric] == pytest.approx(
                            mean(r[metric] for r in rows)
                        )
            assert value == pytest.approx(mean(means))


def test_original_fit_rows_and_seeds_are_paired():
    old = json.loads((ORIGINAL / "frozen_v2_manifest.json").read_text())
    new = json.loads((ROOT / "frozen_3bv2_part1_manifest.json").read_text())
    tests = json.loads((ROOT / "part1_commitment.json").read_text())["outputs"]
    assert old["probe_sha256"] == new["probe_sha256"]
    assert old["files"] == new["files"]
    for subject, fit in (new["development"] | tests).items():
        for key in ("fit_sha256", "init_seed"):
            assert fit[key] == old["subjects"][subject][key]
