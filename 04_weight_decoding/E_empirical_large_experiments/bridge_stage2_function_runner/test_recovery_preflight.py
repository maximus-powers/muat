"""Local ledgers, synthetic tensors and an isolated copy of the frozen verifier."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

# isort: split
from orthogonal_1b_8b_bridge_gate import content, decisions, paired
from orthogonal_1b_8b_bridge_gate import score_frozen as frozen
from orthogonal_1b_8b_bridge_gate.stage2_scorer import evaluate_heldout as stage

from . import run_recovery as r


class Ledger(dict[str, str]):
    def contains(self, key: str) -> bool:
        return key in self

    def put(self, key: str, value: str, *, skip_if_exists: bool) -> bool:
        assert skip_if_exists
        if key in self:
            return False
        self[key] = value
        return True


class Trial:
    def __init__(self, tmp: Path):
        self.layout = r.Layout(tmp / "volume", tmp / r.STUDY / "results")
        self.layout.first.parent.mkdir(parents=True)
        self.layout.first.write_bytes((r.ORIGINAL + "\n").encode())
        self.layout.results.mkdir(parents=True)
        (self.layout.state / "hf").mkdir(parents=True)
        self.ledger = Ledger({r.STUDY: r.ORIGINAL})
        self.digest = r.sha(r.BINDING.read_bytes())
        self.commit = Mock()
        self.panel = Mock()
        self.endpoint = Mock()
        self.ready = Mock()
        self.authorization = "human:synthetic-only"

    def invoke(self) -> None:
        def run() -> r.Inventory:
            self.panel()
            self.endpoint()
            return {}

        r.binding(self.digest, self.authorization)
        r.once(self.layout, self.ledger, self.digest, self.commit, self.ready, run)

    def denied(self) -> None:
        with pytest.raises(RuntimeError):
            self.invoke()
        self.panel.assert_not_called()
        self.endpoint.assert_not_called()


@pytest.mark.parametrize(
    "args",
    [
        ["--recovery-binding-sha256", "0" * 64],
        ["--human-authorization", "human:synthetic-only"],
        ["--recovery-binding-sha256", "0" * 64, "--human", "human:synthetic-only"],
    ],
)
def test_cli_requires_both(
    monkeypatch: pytest.MonkeyPatch, args: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["run_recovery.py", "execute", *args])
    with pytest.raises(SystemExit) as failure:
        r.main()
    assert failure.value.code == 2
    assert "required" in capsys.readouterr().err


def test_duplicate(tmp_path: Path) -> None:
    t = Trial(tmp_path)
    t.invoke()
    t.panel.reset_mock()
    t.endpoint.reset_mock()
    t.denied()
    t.commit.assert_called_once()


def test_commit_failure(tmp_path: Path) -> None:
    t = Trial(tmp_path)
    t.commit.side_effect = RuntimeError("uncertain commit")
    t.denied()
    assert t.ledger[r.KEY] == t.digest
    assert t.layout.recovery.read_bytes() == (t.digest + "\n").encode()
    t.denied()
    t.commit.assert_called_once()


@pytest.mark.parametrize(
    "fault",
    [
        "missing_dict",
        "wrong_dict",
        "missing_lock",
        "short",
        "wrong_lock",
        "recovery_lock",
        "dict_only",
        "cache",
        "durable",
        "bad_digest",
        "wrong_digest",
        "empty",
        "review",
        "blank",
        *r.OUTPUTS,
        "heldout_report.md",
    ],
)
def test_reject_before_reserve(tmp_path: Path, fault: str) -> None:
    t = Trial(tmp_path)
    p = t.layout
    if fault == "missing_dict":
        del t.ledger[r.STUDY]
    elif fault == "wrong_dict":
        t.ledger[r.STUDY] = "0" * 64
    elif fault == "missing_lock":
        p.first.unlink()
    elif fault == "short":
        p.first.write_text(r.ORIGINAL)
    elif fault == "wrong_lock":
        p.first.write_text("0" * 64 + "\n")
    elif fault == "recovery_lock":
        p.recovery.touch()
    elif fault == "dict_only":
        t.ledger[r.KEY] = "uncertain"
    elif fault == "cache":
        (p.state / "hf/models--Qwen--Qwen2.5-7B").mkdir()
    elif fault == "durable":
        p.durable.mkdir()
        (p.durable / "partial").touch()
    elif fault in ("bad_digest", "wrong_digest"):
        t.digest = "x" if fault == "bad_digest" else "0" * 64
    elif fault in ("empty", "review", "blank"):
        t.authorization = {
            "empty": "",
            "review": "scientific:approved",
            "blank": "human:   ",
        }[fault]
    else:
        (p.results / fault).touch()
    before = dict(t.ledger)
    t.denied()
    assert t.ledger == before
    t.commit.assert_not_called()


@pytest.mark.parametrize(
    "fault", ["first_value", "second_value", "first_lock", "second_lock"]
)
def test_readback(tmp_path: Path, fault: str) -> None:
    t = Trial(tmp_path)

    def corrupt() -> None:
        if fault.endswith("value"):
            t.ledger[r.STUDY if fault.startswith("first") else r.KEY] = "wrong"
        else:
            (
                t.layout.first if fault.startswith("first") else t.layout.recovery
            ).write_bytes(b"")

    t.commit.side_effect = corrupt
    t.denied()
    assert r.KEY in t.ledger


def test_lost_atomic_insert(tmp_path: Path) -> None:
    t = Trial(tmp_path)

    class Race(Ledger):
        def put(self, key: str, value: str, *, skip_if_exists: bool) -> bool:
            self[key] = "competitor"
            return super().put(key, value, skip_if_exists=skip_if_exists)

    t.ledger = Race(t.ledger)
    t.denied()
    assert t.ledger[r.KEY] == "competitor" and not t.layout.recovery.exists()


def test_ast(tmp_path: Path) -> None:
    r.verify_ast()
    for old, new in [
        ("allow_unsealed_heldout=True", "allow_unsealed_heldout=False"),
        ("binding=digest,", "binding=None,"),
    ]:
        path = tmp_path / "changed.py"
        path.write_text((r.HERE / "run_recovery.py").read_text().replace(old, new))
        with pytest.raises(RuntimeError, match="AST mismatch"):
            r.verify_ast(path)


def test_synthetic(tmp_path: Path) -> None:
    t = Trial(tmp_path)
    b = r.binding(t.digest, t.authorization)
    root = t.layout.results.parent
    shutil.copytree(
        frozen.ROOT,
        root,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__", ".*", "heldout_*"),
    )
    spec = importlib.util.spec_from_file_location(
        r.STUDY + ".isolated", root / "score_frozen.py"
    )
    assert spec and spec.loader
    f = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(f)
    m = f.check()
    items = [
        SimpleNamespace(item_id=i, cluster_id=g, answer="ABCD"[j % 4])
        for j, (i, g) in enumerate(m["order"])
    ]
    t.panel.load_split.return_value = items
    t.endpoint.return_value = str(tmp_path / "invented")
    c = SimpleNamespace(
        NAMES=content.NAMES,
        SMOL=content.SMOL,
        STATE=tmp_path,
        source=Path,
        BASE="invented",
        PINS={"sealed": {"invented": "synthetic"}},
    )
    gen = torch.Generator().manual_seed(8)

    def capture(
        path: Path, rows: list[object], alpha: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.randn((len(rows), 4), generator=gen, dtype=torch.float64),
            torch.ones((len(rows), 2)),
        )

    def load(path: Path) -> dict[str, torch.Tensor]:
        return {
            "mean": torch.zeros(2),
            "centers": torch.ones((1, 2)),
            "weights": torch.ones((1, 11)) / 11,
            "enabled": torch.zeros(1, dtype=torch.bool),
        }

    def run() -> r.Inventory:
        t.commit.assert_called_once()
        manifest, rows = r.score(
            m, t.panel, c, decisions, capture, torch, load, t.endpoint
        )
        assert len(rows) == 375 and all(v["kl"][0] == v["kl"][1] for v in rows)
        r.export(f, stage.write, paired.replay, manifest, rows, r.ORIGINAL)
        receipt = {
            "original_scorer_binding_sha256": r.ORIGINAL,
            "recovery_binding_sha256": t.digest,
            "attempt1_abort_record": b["attempt1_abort_record"],
            "function_call_id": "synthetic",
            "container_id": "synthetic",
            "human_authorization": t.authorization,
            "started_at": r.now(),
            "claimed_at": r.now(),
        }
        return r.persist(t.layout, receipt, t.commit)

    inventory = r.once(t.layout, t.ledger, t.digest, t.commit, t.ready, run)
    assert t.commit.call_count == 2
    t.endpoint.assert_called_once()
    t.panel.load_split.assert_called_once()
    summary = json.loads(f.SUMMARY.read_bytes())
    assert summary["binding"] == r.ORIGINAL and not summary["results"]["C"]["passes"]
    files = {p.name: p.read_bytes() for p in t.layout.durable.iterdir()}
    expected = {str(r.EXPORT / Path(k).name): v for k, v in inventory.items()}
    checkout = tmp_path / "checkout" / r.STUDY
    shutil.copytree(root, checkout, ignore=shutil.ignore_patterns("heldout_*"))
    r.materialize(checkout, expected, files, t.digest)
    assert all((checkout / "results" / n).read_bytes() == files[n] for n in r.OUTPUTS)
    print(
        "Synthetic rows=375 claims=mock exports=3 frozen offline and git-free replay OK"
    )
