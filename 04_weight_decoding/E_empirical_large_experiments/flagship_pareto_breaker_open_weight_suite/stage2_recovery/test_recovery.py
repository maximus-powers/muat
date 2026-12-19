"""Exercise custody with local, disposable copies of deterministic fixtures."""

from __future__ import annotations

import copy
import gzip
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

import custody
import development
import score_frozen as score
from metrics import EOS, ROSTER, Row, canonical, load, parse, retention, sha
from panels import PANELS
from stage2_recovery import records
from stage2_recovery import run_recovery as run
from synthetic import fixture

TOKEN = custody.TOKEN + "_recovery"


@pytest.mark.parametrize("length", [1, 511, 512, 513])
@pytest.mark.parametrize("last", [151645, 151643, 7])
@pytest.mark.parametrize("reason", ["stop", "length", "error"])
@pytest.mark.parametrize("stopped", [True, False, 1, 0, None])
def test_boundary(length: int, last: int, reason: str, stopped: object) -> None:
    tokens = [7] * (length - 1) + [last]
    n = max(0, length - int(last in EOS) - 3)
    witness = dict(
        id=0,
        token_ids=tokens,
        total_4grams=n,
        unique_4grams=int(n > 0),
        finish_reason=reason,
        stopped_on_eos=stopped,
        completion_sha256=sha(b"example"),
        prose_logprobs=[-1.0],
        prose_token_count=1,
    )
    if (stopped is True and reason == "stop" and last in EOS and length <= 512) or (
        stopped is False and reason == "length" and length == 512
    ):
        result = retention([witness], [0])
        assert result["eos"] == int(stopped)
        assert result["repetition"] == ((n - 1) / n if n else 0)
        assert result["perplexity"] == math.e
    else:
        with pytest.raises(ValueError):
            retention([witness], [0])


class Storage(dict[str, str]):
    def __init__(self, root: Path) -> None:
        super().__init__()
        self.root = root
        self.states: list[str] = []

    def put(self, key: str, value: str, *, skip_if_exists: bool) -> bool:
        assert skip_if_exists
        if key in self:
            return False
        self[key] = value
        return True

    def commit(self) -> None:
        self.states.append(custody.state(self.root))

    def reload(self) -> None:
        pass


@pytest.fixture(scope="module")
def sealed() -> tuple[Row, Row]:
    return score.inspect(score.ROOT)


def simulate(root: Path, dev: Row, pin: Row, offline: bool) -> Row:
    """Replace only the external input identities in memory. Never open a volume."""
    sim = fixture(score.ROOT, dev, copy.deepcopy(pin))
    prior = pin["production"]
    original = dict(
        binding=prior["binding"],
        execution="in-simulated-original",
        referee=dict(
            binding=prior["binding"], scope=records.ORIGINAL, status="independent-pass"
        ),
    )
    (root / "records").mkdir()
    hashes = {}
    for arm, groups in sim["arms"].items():
        for g, row in groups.items():
            if not offline:
                row["execution"].update(
                    call=f"fc-simulated-{arm}-{g}", task=f"in-simulated-{arm}-{g}"
                )
            name = f"records/{arm}.{g}.json"
            raw = canonical(row)
            hashes[name] = sha(raw)
            (root / name).write_bytes(raw)
    inputs = {k: sim[k] for k in records.PREPARED}
    for name, body in zip(
        custody.STEPS[:4],
        (
            original,
            dict(**original, authorization_sha256=sha(custody.TOKEN.encode())),
            dict(**original, roster=list(ROSTER), groups=list(PANELS)),
            dict(**original, inputs=inputs, records=hashes),
        ),
        strict=True,
    ):
        (root / name).write_bytes(canonical(body))
    prior.update(
        records=hashes,
        records_sha256=sha(canonical(hashes)),
        custody={name: sha((root / name).read_bytes()) for name in records.CUSTODY},
    )
    return sim


class Example:
    def __init__(
        self, base: Path, dev: Row, pin: Row, *, offline: bool = False
    ) -> None:
        self.prod = base / "original"
        self.review = base / "decision"
        self.ledger = base / "ledger"
        self.study = base / "study"
        for p in (self.prod, self.review, self.ledger):
            p.mkdir()
        shutil.copytree(
            score.ROOT,
            self.study,
            ignore=shutil.ignore_patterns(*score.CACHES, *score.EXTRA),
        )
        self.storage = Storage(self.ledger)
        self.pin = copy.deepcopy(pin)
        self.sim = simulate(self.prod, dev, self.pin, offline)
        (self.review / records.REVIEW).write_bytes(records.review(self.pin))

    def read(self, name: str) -> bytes:
        return (self.ledger / name).read_bytes()

    def readback(self, pin: Row) -> str:
        assert custody.state(self.ledger) == records.PARTIAL
        return sha(run.validate(self.study, self.read, pin, False)[0])

    def recover(self, token: str = TOKEN) -> str:
        return run.coordinate(
            self.study,
            self.prod,
            self.review,
            self.ledger,
            self.storage,
            self.storage,
            token,
            self.pin,
            "in-simulated-recovery",
            self.readback,
        )


@pytest.fixture
def example(
    tmp_path: Path, sealed: tuple[Row, Row], monkeypatch: pytest.MonkeyPatch
) -> Example:
    dev, pin = sealed
    case = Example(tmp_path, dev, pin)
    # The simulated index and workers are intentionally outside the real commitments.
    partition = score.partition
    monkeypatch.setattr(score, "inspect", lambda root: (dev, case.pin))
    monkeypatch.setattr(
        score,
        "partition",
        lambda root, d, index, synthetic: partition(root, d, index, True),
    )
    monkeypatch.setattr(records, "CUSTODY", case.pin["production"]["custody"])
    return case


def test_recovery_and_export(example: Example, sealed: tuple[Row, Row]) -> None:
    e = example
    assert custody.state(e.ledger) == "0/0/0/0/0"
    assert custody.state(e.prod) == records.PARTIAL
    old = score.hashes(e.study)
    original = {p: sha(p.read_bytes()) for p in e.prod.rglob("*") if p.is_file()}
    digest = e.recover()
    assert e.storage.states == [
        "1/0/0/0/0",
        "1/1/0/0/0",
        "1/1/1/0/0",
        records.PARTIAL,
        records.PARTIAL,
        records.FINAL,
    ]
    assert original == {
        p: sha(p.read_bytes()) for p in e.prod.rglob("*") if p.is_file()
    }
    with pytest.raises(ValueError, match="spent"):
        e.recover()
    assert run.export(e.study, e.read, e.storage, e.pin) == digest
    assert score.hashes(e.study) == old
    report = score.verify(e.study)
    assert report["provenance"]["recovery"]["export_state"] == records.FINAL
    assert (
        report["provenance"]["production"]["binding"] == e.pin["production"]["binding"]
    )
    assert set(report["arms"]) == set(ROSTER)
    receipt = parse(gzip.decompress(e.read(score.EXPORT)))
    assert receipt["arms"] == e.sim["arms"]
    with pytest.raises(ValueError, match="existing export"):
        run.export(e.study, e.read, e.storage, e.pin)
    for key in (
        "authorization_sha256",
        "volume",
        "production_state",
        "export_state",
        "referee",
    ):
        altered = copy.deepcopy(receipt)
        altered["recovery"][key] = "different"
        with pytest.raises(ValueError):
            score.heldout(e.study, altered, sealed[0], e.pin)
    receipt["arms"]["3B"]["lm"]["arm"] = "other"
    with pytest.raises(ValueError, match="original inputs or records"):
        score.heldout(e.study, receipt, sealed[0], e.pin)


@pytest.mark.parametrize(
    "name",
    [*records.CUSTODY, "records/3B.lm.json", "commitment.json", "records/extra.json"],
)
def test_changed_source(example: Example, name: str) -> None:
    (example.prod / name).write_bytes(b"{}")
    with patch.object(run, "assemble") as assemble, pytest.raises(ValueError):
        example.recover()
    assemble.assert_not_called()
    assert not example.storage and not any(example.ledger.iterdir())


def test_approval_and_reservation(example: Example) -> None:
    e = example
    with pytest.raises(ValueError, match="human authorization"):
        e.recover(custody.TOKEN)
    path = e.review / records.REVIEW
    correct = path.read_bytes()
    path.unlink()
    with pytest.raises(ValueError, match="independent review"):
        e.recover()
    for other in (
        load(e.prod / "claim.json")["referee"],
        dict(parse(correct), synthetic=True),
        dict(parse(correct), binding=dict(e.pin, checksums="0" * 64)),
    ):
        path.write_bytes(canonical(other))
        with pytest.raises(ValueError, match="independent recovery"):
            e.recover()
    assert not e.storage and not any(e.ledger.iterdir())
    path.write_bytes(correct)
    e.storage[records.SCOPE] = "earlier reservation"
    with pytest.raises(ValueError, match="already reserved"):
        e.recover()
    assert not any(e.ledger.iterdir())


def test_readback_interruption_is_spent(example: Example) -> None:
    e = example
    with (
        patch.object(e, "readback", return_value="different"),
        pytest.raises(ValueError, match="readback"),
    ):
        e.recover()
    assert custody.state(e.ledger) == records.PARTIAL
    assert run.ANCHOR not in e.storage
    with pytest.raises(ValueError, match="spent"):
        e.recover()
    (e.ledger / "commitment.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="uncommitted"):
        run.export(e.study, e.read, e.storage, e.pin)
    assert not any((e.study / n).exists() for n in score.EXTRA)


def test_disconnected_export(tmp_path: Path, sealed: tuple[Row, Row]) -> None:
    """Keep the real freeze and replay only the exact labeled offline fixture."""
    dev, pin = sealed
    e = Example(tmp_path, dev, pin, offline=True)
    untouched = (e.study / "SHA256SUMS").read_bytes()
    simulated = e.pin
    e.pin = pin
    (e.review / records.REVIEW).write_bytes(records.review(pin))
    read_source = run.source

    def local_source(prod: Path, current: Row) -> Row:
        assert current == pin
        return read_source(prod, simulated)

    def synthetic_envelope(original: Row, rec: Row) -> Row:
        assert rec["referee"]["binding"] == pin
        # Use only the assembled data. The offline fixture has no real claim.
        return dict(
            kind="synthetic",
            binding=pin,
            **{k: original[k] for k in (*records.PREPARED, "arms")},
        )

    with (
        patch.object(run, "source", local_source),
        patch.object(run, "envelope", synthetic_envelope),
    ):
        digest = e.recover()
        assert run.export(e.study, e.read, e.storage, pin) == digest
    assert custody.state(e.ledger) == records.FINAL
    assert gzip.decompress((e.study / score.EXPORT).read_bytes()) == canonical(e.sim)
    assert not (e.study / ".git").exists()
    assert (e.study / "SHA256SUMS").read_bytes() == untouched
    result = subprocess.check_output(
        [sys.executable, "-S", "score_frozen.py", "--verify"],
        cwd=e.study,
        env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
    )
    report = parse(result)
    assert report["kind"] == "synthetic" and set(report["arms"]) == set(ROSTER)
    assert report["binding"] == pin


def test_cpu_registration(tmp_path: Path, sealed: tuple[Row, Row]) -> None:
    """Record decorator arguments without contacting Modal or creating a volume."""
    from unittest.mock import MagicMock

    _, pin = sealed
    mocks = {name: MagicMock() for name in (*run.READ_ONLY.values(), records.VOLUME)}
    mocks[records.REFEREE].read_file.return_value = [records.review(pin)]

    def lookup(name: str, **options: object) -> object:
        if name != records.VOLUME:
            assert not options
        return mocks[name]

    study = tmp_path / "study"
    study.mkdir()
    shutil.copyfile(score.ROOT / "packages.json", study / "packages.json")
    with (
        patch.object(run, "modal") as sdk,
        patch.object(development, "packages"),
        patch.object(score, "ROOT", study),
    ):
        sdk.Volume.from_name.side_effect = lookup
        run.launch(TOKEN, pin)
        calls = sdk.App.return_value.function.call_args_list
    assert len(calls) == 2
    reader, coordinator = (c.kwargs for c in calls)
    for options in (reader, coordinator):
        assert options.get("gpu") is None and options["retries"] == 0
        assert options["single_use_containers"] and options["block_network"]
    assert set(run.READ_ONLY.values()) == {
        "muat-study47-stage2-prod-vol",
        "muat-study47-clean-flagship-vol",
        "muat-study47-stage1-muat-vol",
        "muat-study47-independent-audit",
        "muat-study47-independent-audit-recovery",
    }
    for mount, name in run.READ_ONLY.items():
        mocks[name].with_mount_options.assert_called_once_with(read_only=True)
        assert (
            coordinator["volumes"][mount] is mocks[name].with_mount_options.return_value
        )
    ledger = mocks[records.VOLUME]
    assert coordinator["volumes"]["/recovery"] is ledger
    assert set(coordinator["volumes"]) == {*run.READ_ONLY, "/recovery"}
    ledger.with_mount_options.assert_called_once_with(read_only=True)
    assert reader["volumes"] == {"/recovery": ledger.with_mount_options.return_value}


def test_partial_source_and_linked_record(example: Example) -> None:
    e = example
    target = e.prod / "outputs.json"
    raw = target.read_bytes()
    target.unlink()
    with pytest.raises(ValueError, match="production state"):
        e.recover()
    target.write_bytes(raw)
    worker = e.prod / "records/3B.lm.json"
    backup = worker.rename(e.prod.parent / "backup")
    worker.symlink_to(backup)
    with pytest.raises(ValueError, match="linked file"):
        e.recover()
    assert not e.storage and not any(e.ledger.iterdir())
