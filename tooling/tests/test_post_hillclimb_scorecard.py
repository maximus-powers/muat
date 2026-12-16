"""Check receipt lineage, gate scope and reproducible report generation."""

import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tooling.prescale_readiness import post_hillclimb_scorecard as report
from tooling.prescale_readiness.cli import main
from tooling.prescale_readiness.paths import study_path

ROOT = Path(__file__).resolve().parents[2]


def test_committed_receipts_and_decisions() -> None:
    card = report.build(ROOT)
    for path, digest in card["inputs"].items():
        raw = (ROOT / study_path(path)).read_bytes()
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


@pytest.fixture
def scorecard_space(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise report generation at the minimum supported free space."""
    monkeypatch.setattr(
        shutil, "disk_usage", lambda path: SimpleNamespace(free=25 * 1024**3)
    )


def test_scorecard_rejects_low_space(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        shutil, "disk_usage", lambda path: SimpleNamespace(free=25 * 1024**3 - 1)
    )
    with pytest.raises(SystemExit) as error:
        main(
            ["build-post-hillclimb", "--root", str(ROOT), "--output-dir", str(tmp_path)]
        )
    assert error.value.code == 2
    assert not list(tmp_path.iterdir())


def test_scorecard_without_git(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scorecard_space: None
) -> None:
    stem = Path("tooling/prescale_readiness/overnight_hillclimb_scorecard")
    for path in json.loads((ROOT / stem.with_suffix(".json")).read_bytes())["inputs"]:
        target = tmp_path / study_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / study_path(path), target)
    assert not (tmp_path / ".git").exists()
    monkeypatch.setenv("PATH", "")
    main(
        ["build-post-hillclimb", "--root", str(tmp_path), "--output-dir", str(tmp_path)]
    )
    for suffix in (".json", ".md"):
        expected = ROOT / stem.with_suffix(suffix)
        assert (tmp_path / expected.name).read_bytes() == expected.read_bytes()


def test_historical_receipt_after_git_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / report.PROBES / "fixtures"
    folder.mkdir(parents=True)
    raw = b'{"version": 1}'
    pin = hashlib.sha256(raw).hexdigest()
    archive = folder / "historical_pins.npz"
    np.savez(archive, allow_pickle=False, **{pin: np.frombuffer(raw, dtype=np.uint8)})
    (tmp_path / "receipt.json").write_text('{"version": 2}')
    source = report.Receipts(tmp_path)
    monkeypatch.setattr(source, "revision", "0" * 40)
    assert source.read("receipt.json", pin) == {"version": 1}
    assert source.inputs["receipt.json"] == pin
    np.savez(archive, allow_pickle=False, **{pin: np.frombuffer(b"{}", dtype=np.uint8)})
    with pytest.raises(ValueError, match="digest"):
        source.read("receipt.json", pin)


def test_cli_round_trip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], scorecard_space: None
) -> None:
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
    original = source._blob

    def substitute(path: str, expected: str | None) -> bytes:
        if path.endswith("/" + filename):
            return b'{"cohorts": {}}'
        return original(path, expected)

    monkeypatch.setattr(source, "_blob", substitute)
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


def test_compositional_scale_gate() -> None:
    gate = report.lora_scale_gate(report.Receipts(ROOT))
    assert gate["exact_status"] == "HOLD"
    assert gate["teacher_steps"] == 24
    assert gate["locked_vs_linear"] == pytest.approx(
        {"gain": 0.115927, "pair_wins": 2}, abs=5e-7
    )
    assert gate["selected_vs_base"]["pair_wins"] == 4
    for name, loss, accuracy, penalty, hits, pair in (
        ("Base", 1.965126, 27.851, None, 0, None),
        ("ConditionalPrefix", 2.230790, 32.963, None, 0, None),
        ("Direct pair teacher", 1.565985, 51.004, None, 2, "S3+S7"),
        ("OwnProbe locked Linear", 1.723252, 44.896, 10, 5, "S0+S4"),
        ("OwnProbe locked Top4Refined", 1.607325, 45.605, 10, 5, "S0+S4"),
        ("OwnProbe selected Top4Refined", 1.389223, 50.369, 100, 2, "S0+S4"),
        ("MeanProbe selected Top4Refined", 1.873230, 33.511, 100, 6, "S3+S7"),
    ):
        row = gate["arms"][name]
        assert round(row["byte_nll"], 6) == loss
        assert round(row["token_accuracy"] * 100, 3) == accuracy
        assert (row["lambda"], row["exact_count"], row["examples"]) == (
            penalty,
            hits,
            256,
        )
        assert row["exact_by_pair"].get(pair, 0) == hits


def test_paraphrase_scale_gate() -> None:
    card = report.build(ROOT)
    gate = card["paraphrase_scale_gate"]
    assert gate["transfer_status"] == "HOLD"
    assert len(gate["routes"]) == 10
    for row in gate["routes"].values():
        assert row["template_flips"] == [0, row["any_hit"]]
        assert row["both_hit"] == row["both_new"] == 0
    for name, sites, count, kept, bleed, strict, ratio in (
        ("SmolLM2-360M (8 writes) early", list(range(23, 31)), 26, 29, 2, 26, 0.99982),
        ("Pythia-410M (2 writes) early", [14, 18], 24, 29, 0, 27, 1.00460),
        ("Pythia-410M (4 writes) early", list(range(17, 21)), 30, 28, 0, 27, 1.00789),
    ):
        row = gate["routes"][name]
        assert (row["sites"], row["prompt_flips"], row["any_hit"]) == (
            sites,
            count,
            count,
        )
        assert (row["preserved"], row["intrusions"], row["controls"]) == (kept, 0, 32)
        assert (row["bleed"], row["eligible_pairs"], row["strict_loeo"]) == (
            bleed,
            896,
            strict,
        )
        assert round(row["anchor_ratio"], 5) == ratio
    for contrast, retained, gained, p in zip(
        gate["contrasts"],
        [15, 25, 8, 24, 8, 19],
        [11, 1, 16, 0, 22, 11],
        [2**-10, 1, 2**-15, 1, 2**-21, 2**-10],
        strict=True,
    ):
        assert (contrast["retained"], contrast["gained"], contrast["lost"]) == (
            retained,
            gained,
            0,
        )
        assert contrast["prompt_gain_pp"] == gained * 100 / 64
        assert contrast["any_p"] == p
        assert (contrast["both_p"], contrast["both_discordant"]) == (1.0, 0)
    md = report.markdown(card)
    for phrase in (
        "Exact compositional answers | HOLD",
        "Paraphrase transfer | HOLD",
        "every flip occurred on the second template (index 1)",
        "{subject} uses the official color",
        "For {subject}, the designated color is",
        "both_hit = 0/32 and both_new = 0/32",
        "no evidence of equivalence",
        "26/32 vs 15/32 | 0.00097656",
        "24/32 vs 8/32 | 0.00003052",
        "30/32 vs 8/32 | 4.76837e-7",
        "30/32 vs 19/32 | 0.00097656",
        "Protocol deviation",
        "No separate per-digest human approval occurred",
        "standing overnight user authorization",
        "independent automated scientific review",
        "only to the manifest digest and start timestamp",
        "causal_subject_routing_v3 (0.5.1)",
        "first line of evaluation subject names and all 32 control names",
    ):
        assert phrase in md


@pytest.mark.parametrize(
    "filename",
    [
        "results_5b.json",
        "unseal_5b_score_start.json",
        "dev_5b_freeze_manifest.json",
        "unseal_5a_start_receipt.json",
        "dev_5a_freeze_manifest.json",
        "eval_smol8_32.json",
        "eval_pythia2_32.json",
        "eval_pythia4_32.json",
        "eval_SmolLM2-135M_32.json",
        "eval_pythia-70m_32.json",
    ],
)
def test_scale_gate_rejects_changed_input(
    monkeypatch: pytest.MonkeyPatch, filename: str
) -> None:
    source = report.Receipts(ROOT)
    original = source._blob

    def substitute(path: str, expected: str | None) -> bytes:
        return b"{}" if path.endswith("/" + filename) else original(path, expected)

    monkeypatch.setattr(source, "_blob", substitute)
    with pytest.raises(ValueError, match="digest"):
        if "5b" in filename:
            report.lora_scale_gate(source)
        else:
            report.paraphrase_scale_gate(source)
