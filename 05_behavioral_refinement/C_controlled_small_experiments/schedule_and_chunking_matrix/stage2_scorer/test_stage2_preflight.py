"""Test isolated scoring and verify saved validation and held-out evidence."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import torch
from torch import Tensor

from .. import analysis, measurement, protocol, splits
from .. import schedules as sch
from ..chunkings import RANK, WIDTH
from ..splits import CFG, Record
from . import evaluate_heldout as scorer

SYNTHETIC = "0" * 64
REF = "human:session-42"


@pytest.fixture(autouse=True)
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch.set_num_threads(1)
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setattr(scorer, "OUTPUT", tmp_path / "stage2_scorer" / "results")
    monkeypatch.setattr(scorer, "CLAIMS", tmp_path / "claims")
    scorer.CLAIMS.mkdir()
    scorer.OUTPUT.parent.mkdir()


@pytest.mark.parametrize(
    "ref", ["", "  ", "agent-only", "human:agent-only", "human:referee", "human:"]
)
def test_authorization(ref: str) -> None:
    with pytest.raises(ValueError, match="human"):
        scorer.authorization(ref)


def test_wrong_pin() -> None:
    with pytest.raises(ValueError, match="Wrong freeze"):
        scorer.score(SYNTHETIC, REF)
    assert not scorer.OUTPUT.exists() and not list(scorer.CLAIMS.iterdir())


def test_changed_binding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scorer, "HERE", tmp_path)
    monkeypatch.setattr(scorer, "FREEZE", SYNTHETIC)
    monkeypatch.setattr(protocol, "verify", lambda pin: {})
    monkeypatch.setattr(scorer, "gpu_processes", list)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        scorer, "binding", lambda manifest: {"scorer_sha256": "changed"}
    )
    binding = tmp_path / "scorer_binding.json"
    protocol.write(binding, {"scorer_sha256": "frozen"})
    (tmp_path / "SHA256SUMS_STAGE2").write_text(
        f"{protocol.hash_file(binding)}  scorer_binding.json\n"
    )
    with pytest.raises(ValueError, match="binding"):
        scorer.score(SYNTHETIC, REF)
    assert not scorer.OUTPUT.exists() and not list(scorer.CLAIMS.iterdir())


def shared_claim() -> Path:
    return scorer.CLAIMS / f"{scorer.STUDY}_claim.json"


def test_claim_second_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    scorer.claim({"run": 1})
    assert shared_claim().read_bytes() == (scorer.OUTPUT / scorer.START).read_bytes()
    with pytest.raises(FileExistsError):
        scorer.claim({"run": 2})
    monkeypatch.setattr(scorer, "OUTPUT", tmp_path / "other")
    with pytest.raises(FileExistsError):
        scorer.claim({"run": 3})
    assert json.loads(shared_claim().read_text()) == {"run": 1}
    assert not scorer.OUTPUT.exists()


@pytest.mark.parametrize(
    "prior", [scorer.START, scorer.SUMMARY, scorer.REPORT, "shared"]
)
def test_orphan_receipt(prior: str) -> None:
    scorer.OUTPUT.mkdir()
    path = shared_claim() if prior == "shared" else scorer.OUTPUT / prior
    path.write_bytes(b"partial")
    with pytest.raises(FileExistsError, match="Prior"):
        scorer.claim({})
    assert path.read_bytes() == b"partial"
    assert shared_claim().exists() == (prior == "shared")


def test_interrupted_claim(monkeypatch: pytest.MonkeyPatch) -> None:
    write = scorer.exclusive

    def interrupted(path: Path, data: bytes) -> None:
        if path.name == scorer.START:
            raise OSError("write interrupted")
        write(path, data)

    monkeypatch.setattr(scorer, "exclusive", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        scorer.claim({})
    assert shared_claim().exists()
    with pytest.raises(FileExistsError):
        scorer.claim({})


def test_concurrent_claim() -> None:
    def attempt(i: int) -> bool:
        try:
            scorer.claim({"attempt": i})
        except FileExistsError:
            return False
        return True

    with ThreadPoolExecutor(max_workers=4) as workers:
        assert sum(workers.map(attempt, range(4))) == 1
    assert shared_claim().read_bytes() == (scorer.OUTPUT / scorer.START).read_bytes()


def test_failed_screen(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(CFG, "seed", 9100000)
    monkeypatch.setitem(CFG, "max_screen_relative_mse", -1)
    calls = []
    lineage = splits.lineage

    def counted(split: str, regime: str, index: int) -> int:
        calls.append((regime, index))
        return lineage(split, regime, index)

    monkeypatch.setattr(splits, "lineage", counted)
    with pytest.raises(ValueError, match="Stop without replacement"):
        scorer.cohort(splits.inputs(2048, 8000000, False))
    assert calls == [("A", 0)]


def test_pinned_binding() -> None:
    frozen = json.loads(protocol.MANIFEST.read_text())
    path = scorer.HERE / "scorer_binding.json"
    bound = json.loads(path.read_text())
    assert bound["scorer_sha256"] == protocol.hash_file(Path(scorer.__file__))
    assert bound["modules"] == frozen["source"]["package"]
    assert (
        bound["freeze_sha256"] == protocol.hash_file(protocol.MANIFEST) == scorer.FREEZE
    )
    assert bound["validation_selection"] == frozen["analysis"]["promotion"]["selected"]
    assert bound["protocol"] == CFG
    if torch.cuda.is_available() and torch.cuda.get_device_name() == "NVIDIA L4":
        assert scorer.check_binding(frozen) == protocol.hash_file(path)


def test_validation_reload(monkeypatch: pytest.MonkeyPatch) -> None:
    manifest = json.loads(protocol.MANIFEST.read_text())
    allowed = {k for k in CFG["panels"] if not k.endswith("_test")}
    read = scorer.panel

    def validation_only(name: str, frozen: Record) -> Tensor:
        assert name in allowed
        return read(name, frozen)

    monkeypatch.setattr(scorer, "panel", validation_only)
    if not protocol.BASIS.exists():
        pytest.skip("External validation basis required")
    basis, dev, parity = scorer.reload_validation(manifest)
    assert splits.digest(basis) == manifest["basis_sha256"]
    assert [row["subject"] for row in parity] == ["val/A/0", "val/A/8", "val/B/0"]
    screen = dev["X_screen_and_pretrain"]
    for r, i in (("A", 0), ("A", 8), ("B", 0)):
        expected = splits.subject("val", r, i, screen)
        rebuilt = scorer.screened_subject(
            r, i, splits.lineage("val", r, i), i == 8, screen
        )
        assert rebuilt.screens == expected.screens
        for swap in (False, True):
            assert torch.equal(
                rebuilt.target(dev["P_target"], swap),
                expected.target(dev["P_target"], swap),
            )
    with pytest.raises(ValueError, match="Basis digest"):
        scorer.reload_validation({**manifest, "basis_sha256": SYNTHETIC})


def test_validation_bootstrap() -> None:
    rows = [
        json.loads(line)
        for line in (protocol.RESULTS / "validation.jsonl").read_text().splitlines()
    ]
    width = {
        k: sorted(
            [
                {**r, "heldout_target_mse": r["target_mse"]}
                for r in rows
                if (r["regime"], r["chunking"], r["schedule"]) == ("A", WIDTH, k)
            ],
            key=lambda r: r["subject"],
        )
        for k in (sch.CYCLIC, sch.GREEDY, sch.ORDER, sch.JOINT_RIDGE)
    }
    assert (
        scorer.primary(width)
        == json.loads(protocol.MANIFEST.read_text())["analysis"]["primary"]
    )


def test_heldout_receipt_and_primary() -> None:
    """Replay the frozen estimator from saved observations without scoring."""
    results = scorer.HERE / "results"
    summary = results / scorer.SUMMARY
    if not summary.exists():
        pytest.skip("No held-out summary available")

    report = json.loads(summary.read_text())
    receipt = json.loads((results / scorer.START).read_text())
    binding_path = scorer.HERE / "scorer_binding.json"
    bound = json.loads(binding_path.read_text())
    assert report["receipt"] == receipt
    assert receipt["binding_sha256"] == protocol.hash_file(binding_path)
    assert receipt["freeze_sha256"] == scorer.FREEZE == bound["freeze_sha256"]
    for key in ("scorer_sha256", "basis_sha256", "runtime"):
        assert receipt[key] == bound[key]
    assert scorer.authorization(receipt["human_authorization_ref"])
    assert [c["validation"] for c in report["e1_candidates"]] == bound[
        "validation_selection"
    ]

    rows = [
        {**row, "target_mse": row["heldout_target_mse"]}
        for row in report["rows"]
        if row["regime"] == "A" and row["chunking"] == WIDTH
    ]
    assert analysis.primary(rows) == report["primary"]


def test_synthetic_scoring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scorer, "FREEZE", SYNTHETIC)
    monkeypatch.setattr(scorer, "HERE", tmp_path)
    monkeypatch.setitem(CFG, "seed", 9100000)
    monkeypatch.setitem(CFG["per_regime"], "test", 2)
    selected = [
        {"schedule": name, "chunking": RANK}
        for name in (sch.CYCLIC, sch.JOINT, sch.ONE)
    ]
    panels = {}
    for i, (key, n) in enumerate(CFG["panels"].items()):
        if key.endswith("_test"):
            data = splits.inputs(n, 9100000 + 2 * i, "collateral" in key)
            panels[key] = {"raw_sha256": splits.digest(data)}
    manifest = {
        "split": {"panels": panels},
        "analysis": {"promotion": {"selected": selected}},
        "basis_sha256": splits.digest(torch.eye(32)),
    }
    screen = splits.inputs(2048, 8000000, False)
    screen[1::2] = splits.inputs(1024, 8000001, True)
    dev = {
        "P_target": splits.inputs(256, 8000002, False),
        "P_retention_anchor": splits.inputs(256, 8000003, True),
        "X_screen_and_pretrain": screen,
    }
    monkeypatch.setattr(protocol, "verify", lambda pin: manifest)
    monkeypatch.setattr(
        scorer, "reload_validation", lambda frozen: (torch.eye(32), dev, [])
    )
    if torch.cuda.is_available():
        binding = tmp_path / "scorer_binding.json"
        protocol.write(binding, scorer.binding(manifest))
        (tmp_path / "SHA256SUMS_STAGE2").write_text(
            f"{protocol.hash_file(binding)}  scorer_binding.json\n"
        )
    else:
        receipt = {
            "freeze_sha256": SYNTHETIC,
            "binding_sha256": SYNTHETIC,
            "gpu_processes": [],
        }
        monkeypatch.setattr(
            scorer,
            "preflight",
            lambda pin, ref: (manifest, torch.eye(32), dev, receipt),
        )
        monkeypatch.setattr(scorer, "gpu_processes", list)
        monkeypatch.setattr(torch.cuda, "Stream", lambda: None)
        monkeypatch.setattr(
            measurement,
            "latency",
            lambda *args: {"compiled_us": 2.0, "inference_us": 1.0},
        )
    lineage = splits.lineage

    def guarded(split: str, regime: str, index: int) -> int:
        assert (
            shared_claim().read_bytes() == (scorer.OUTPUT / scorer.START).read_bytes()
        )
        seed = lineage(split, regime, index)
        assert seed >= 9100000
        return seed

    monkeypatch.setattr(splits, "lineage", guarded)
    scorer.score(SYNTHETIC, REF)
    result = json.loads((scorer.OUTPUT / scorer.SUMMARY).read_text())
    assert "Fixed-read parallel width" in (scorer.OUTPUT / scorer.REPORT).read_text()
    assert len(result["cells"]) == 70 and len(result["cost_controls"]) == 12
    assert len(result["rows"]) == 164 and len(result["screens"]) == 4
    assert [entry["validation"] for entry in result["e1_candidates"]] == selected
    assert set(result["secondary"]["A"]) == {
        *CFG["secondary"]["eligible"],
        "equal_mean",
    }
    p = result["primary"]
    assert len(p["pairs"]) == 2 and p["interval"] == pytest.approx(
        [p["difference"]] * 2
    )
    assert set(p["means"]) == {sch.GREEDY, sch.CYCLIC, sch.ORDER, sch.JOINT_RIDGE}
    for c in result["cells"]:
        assert c["target_minus_probe_mse"] == pytest.approx(
            c["heldout_target_mse"] - c["probe_mse"]
        )
        assert (
            min(
                c[k]
                for k in (
                    "synthesis_ms",
                    "flops",
                    "inference_us",
                    "merged_inference_us",
                )
            )
            > 0
        )
        if c["regime"] == "B":
            assert (
                0 <= c["collateral_pass_rate"] <= 1
                and c["heldout_collateral_drift_mse"] >= 0
            )
        else:
            assert len(c["home_regret"]) == 4 and c["collateral_pass_rate"] is None
    assert all(
        c["proposals"] == 60
        for c in result["cells"] + result["cost_controls"]
        if c["schedule"] in (sch.BEAM, sch.BUDGET)
    )
