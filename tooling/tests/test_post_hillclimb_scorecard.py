"""Check receipt lineage, gate scope and reproducible report generation."""

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from tooling.prescale_readiness import post_hillclimb_scorecard as report
from tooling.prescale_readiness.cli import main

ROOT = Path(__file__).resolve().parents[2]


def test_committed_receipts_and_decisions() -> None:
    card = report.build(ROOT)
    for path, digest in card["inputs"].items():
        raw = subprocess.check_output(["git", "show", f"HEAD:{path}"], cwd=ROOT)
        assert hashlib.sha256(raw).hexdigest() == digest
    cifar = card["cifar100"]
    assert (cifar["baseline_status"], cifar["status"]) == ("BLOCK", "PASS")
    assert cifar["split1_paired"]["two_sided_p"] == 0.0078125
    assert cifar["split1_paired"]["mean_difference"] == pytest.approx(-0.32364048)
    assert cifar["residual_unseen"]["ridge"]["student_accuracy"] == 0.289375
    disjoint, pairs = (card["lora"][k] for k in ("disjoint", "compositional"))
    assert disjoint["abstentions"] == 6
    assert disjoint["unit_conversion"]["row_at_unit"] == pytest.approx(0.05538705)
    assert pairs["byte_nll_status"] == pairs["exact_status"] == "BLOCK"
    assert pairs["six_step"]["token_accuracy"] > pairs["base"]["token_accuracy"]
    assert pairs["six_step"]["l_min"] == pytest.approx(0.87381, abs=5e-6)
    smol = card["editing"]["SmolLM2-135M"]
    assert [stage["strict_loeo"] for stage in smol["stages"].values()] == [
        6,
        21,
        22,
        29,
        25,
    ]
    assert smol["stages"]["0.5.1"]["paraphrase_flips"] == 15
    assert smol["transfer_status"] == "HOLD"
    dev = card["fingerprinting"]["development"]
    assert dev["full"]["t1_r2"] == pytest.approx(-0.008391655)
    assert dev["parent_deduplicated"]["t3_r2"] == pytest.approx(0.87756656)


def test_cli_round_trip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["--root", str(ROOT), "--output-dir", str(tmp_path)]
    main(["build-post-hillclimb", *args])
    first = capsys.readouterr().out
    stem = tmp_path / "overnight_hillclimb_scorecard"
    assert stem.with_suffix(".json").read_text() == first
    md = stem.with_suffix(".md").read_text()
    assert md == report.markdown(json.loads(first))
    main(["--post-hillclimb", *args])
    assert capsys.readouterr().out == first
    assert stem.with_suffix(".md").read_text() == md


def test_frozen_followups() -> None:
    card = report.build(ROOT)
    pairs = card["lora"]["compositional"]["v4"]
    assert pairs["refined"]["byte_nll"] == pytest.approx(2.667683)
    assert pairs["refined"]["token_accuracy"] == pytest.approx(0.3638317)
    assert pairs["refined"]["exact_accuracy"] == 0
    assert (pairs["byte_nll_status"], pairs["exact_status"]) == ("PASS", "HOLD")
    assert pairs["improved_units"] == 2
    assert pairs["gain_share_s1_s5"] == pytest.approx(0.933, abs=0.0005)
    assert pairs["refined_minus_linear"] == pytest.approx(-0.283083)
    assert card["lora"]["disjoint"]["v4"]["refined_minus_linear"] == pytest.approx(
        0.08845441114334784
    )
    for key, (count, strict, delta) in {
        "pythia-70m": (5, 28, -0.046875),
        "SmolLM2-135M": (11, 25, -0.0625),
    }.items():
        row = card["editing"][key]
        assert row["stages"]["0.5.1"]["strict_loeo"] == 29
        assert row["stages"]["0.5.2"]["strict_loeo"] == strict
        assert row["stages"]["0.5.2"]["paraphrase_flips"] == count
        assert row["verb_difference"]["estimate"] == delta
    held = card["fingerprinting"]["lockbox"]
    assert held["status"] == "scored"
    assert card["inputs"][f"{report.JOINT}/joint_results.json"] == (
        "8871e7a387cb3238155606dedd851bc69ba055dab67a6411d7063139b4282035"
    )
    for key, n, eligible in [("full", 37, 35), ("parent_deduplicated", 20, 19)]:
        group = held["cohorts"][key]
        assert group["b1"] == {"rows": n, "parents": 20, "families": 4}
        assert group["open"] == {"rows": eligible, "parents": 19, "families": 4}
        targets = group["targets"]
        assert len(targets) == 7
        assert all(row["r2"] < 0 for row in targets["T1_accuracy_8d"].values())
        assert targets["T3_item_contrasts_768d"]["col0"]["r2"] > 0.86
        assert targets["open_domain"]["wave2b"]["r2"] > 0.99
        assert targets["open_domain"]["wave2b"]["p"] == 1 / 1001
        assert targets["open_relative"]["wave2b"]["r2"] < 0
    assert "pending" not in report.markdown(card)


def test_post_lockbox_comparison_keeps_frozen_2b() -> None:
    card = report.build(ROOT)
    probes = card["fingerprinting"]
    diagnostic = probes["post_lockbox_2c"]
    assert diagnostic["status"] == "scored"
    assert diagnostic["scope"] == "Exploratory post-lockbox diagnostic reuse only."
    assert diagnostic["target"] == "open_relative"
    assert diagnostic["arm"] == "ScaleNormalizedNLLOnly-OpenRidge"
    assert card["inputs"][f"{report.RELATIVE}/dev_2c_freeze_manifest.json"] == (
        "d3763c56abe02b8e9da0086317081dd2fb04d71b928411334a241f0a7121241d"
    )
    md = report.markdown(card)
    assert "Pre-registered 2B combined R² | Post-lockbox 2C normalized R²" in md
    assert "no independent cohort confirmation" in md
    for key, expected in {
        "full": (-0.993794, 0.913206, 0.927344, 0.907902, 0.918144),
        "parent_deduplicated": (-3.046382, 0.851182, 0.860239, 0.842598, 0.887027),
    }.items():
        group = probes["lockbox"]["cohorts"][key]
        arms = group["targets"]["open_relative"]
        assert set(arms) == {"col0", "wave2a", "wave2b", report.MASK}
        assert arms["wave2b"]["arm"] == "combined/ridge"
        row = diagnostic["cohorts"][key]
        assert row["rows"] == group["open"]["rows"]
        assert row["families"] == group["open"]["families"] == 4
        assert (
            arms["wave2b"]["r2"],
            row["development_r2"],
            row["r2"],
            row["macro_r2"],
            row["raw_nll_r2"],
        ) == pytest.approx(expected, abs=5e-7)


@pytest.mark.parametrize(
    "filename",
    [
        "joint_results.json",
        "unseal_2c_start_receipt.json",
        "dev_2c_freeze_manifest.json",
        "reserved_results.json",
    ],
)
def test_rejects_substituted_result(
    monkeypatch: pytest.MonkeyPatch, filename: str
) -> None:
    source = report.Receipts(ROOT)
    original = source._git

    def substitute(*args: str) -> bytes:
        if args[-1].endswith("/" + filename):
            return b'{"cohorts": {}}'
        return original(*args)

    monkeypatch.setattr(source, "_git", substitute)
    with pytest.raises(ValueError, match="digest"):
        if filename == "joint_results.json":
            report.lockbox(source)
        else:
            report.post_lockbox_2c(source)


def test_committed_report_matches_receipts() -> None:
    stem = ROOT / "tooling/prescale_readiness/overnight_hillclimb_scorecard"
    card = report.build(ROOT)
    assert json.loads(stem.with_suffix(".json").read_bytes()) == card
    assert stem.with_suffix(".md").read_text() == report.markdown(card)
