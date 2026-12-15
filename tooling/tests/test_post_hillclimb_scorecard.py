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


@pytest.mark.parametrize(
    "filename", ["reserved_lockbox_results.json", "joint_results.json"]
)
def test_discovery(monkeypatch: pytest.MonkeyPatch, filename: str) -> None:
    source = report.Receipts(ROOT)
    blobs: dict[str, bytes] = {}

    def git(*args: str) -> bytes:
        if args[0] == "ls-tree":
            return "\n".join(p for p in blobs if p.startswith(args[-1] + "/")).encode()
        assert args[:2] == ("cat-file", "blob")
        return blobs[args[-1].split(":", 1)[1]]

    monkeypatch.setattr(source, "_git", git)
    assert report.lockbox(source)["status"] == "pending_lockbox_unseal"
    path = f"{report.JOINT}/{filename}"
    result = {"pooled": {"r2": -0.25}, "permutation": {"p": 0.4}, "arm": "ridge"}
    target = {"T1": {"wave2b": result}, "T3": {"status": "unavailable"}}
    target["missing"] = {
        "available": False,
        "winner": None,
        "reason": "empty_eligible_support",
    }
    target["constant"] = {
        "wave2b": {
            "arm": "ridge",
            "pooled": {"r2": None, "r2_reason": "zero_reference_sse"},
            "permutation": {"p": None, "p_value_reason": "undefined_statistic"},
        }
    }
    blobs[path] = json.dumps({"cohorts": {"full": {"targets": target}}}).encode()
    v4 = f"{report.DECODING}/transformer_lora_secant_kl_v4"
    blobs[f"{v4}/part1_v4_results.json"] = b'{"scores": {}}'
    blobs[f"{v4}/frozen_manifest.json"] = b"{}"
    blobs[f"{report.EDITING}/relation_frame_paraphrase_v4/results/summary.json"] = (
        b'{"models": {}}'
    )
    scored = report.lockbox(source)
    assert scored["cohorts"]["full"]["T1"]["r2"] == -0.25
    assert scored["cohorts"]["full"]["T3"] == {"status": "unavailable"}
    card = report.build(ROOT)
    card["fingerprinting"]["lockbox"] = scored
    rendered = report.markdown(card)
    assert "ridge | -0.2500 | 0.4000" in rendered
    assert "unavailable (empty_eligible_support)" in rendered
    assert "zero_reference_sse | undefined_statistic" in rendered
    assert len(report.followups(source)) == 2
    assert len(source.inputs) == 3
    with pytest.raises(ValueError, match="digest"):
        source.read(path, "0" * 64)
    blobs[path] = b'{"cohorts": {}}'
    with pytest.raises(ValueError, match="Empty"):
        report.lockbox(source)
