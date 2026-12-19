from __future__ import annotations
import io
from pathlib import Path
import tarfile
import zipfile
import shutil
import subprocess
import sys
import pytest
import confirmation
import custody
import freeze
import score_frozen as score
from grid import PRICE, SEED, sizes
from metrics import Row, canonical, latency, parse, layer_bytes, sha
from worker import workload
from synthetic import fixture


class Volume:
    def commit(self) -> None:
        pass

    def reload(self) -> None:
        pass


class Registry:
    reserved = False

    def put(self, key: str, value: str, skip_if_exists: bool) -> bool:
        assert key == score.SCOPE and skip_if_exists and len(value) == 64
        if self.reserved:
            return False
        self.reserved = True
        return True


def directory(tmp_path: Path) -> Path:
    study = tmp_path / "copy"
    shutil.copytree(
        score.ROOT, study, ignore=shutil.ignore_patterns(*score.IGNORED, *score.EXPORT)
    )
    return study


def offline_verify(root: Path) -> Row:
    assert not (root / ".git").exists()
    script = """import sys,runpy
def deny(event,args):
    if event.startswith('socket.'):
        raise RuntimeError(event)
sys.addaudithook(deny)
sys.argv=['score_frozen.py','--verify']
runpy.run_path('score_frozen.py',run_name='__main__')
"""
    out = subprocess.check_output([sys.executable, "-S", "-c", script], cwd=root)
    return parse(out)


def test_offline(tmp_path: Path) -> None:
    root = directory(tmp_path)
    assert offline_verify(root)["status"] == "sealed"
    (root / "heldout.sha256").touch()
    with pytest.raises(ValueError, match="partial"):
        score.verify(root)
    (root / "metrics.py").write_bytes(b"")
    with pytest.raises(ValueError, match="freeze"):
        score.verify(root)


def test_metrics() -> None:
    assert set(sizes("development")).isdisjoint(sizes("heldout"))
    assert len(set(SEED.values())) == 2
    assert len(PRICE) == 3
    s = latency([float(i) for i in range(1, 12)], 6, 2, "L4", 2**30)
    assert s == dict(
        p50_ms=6, p95_ms=11, tokens_s=1000, gpu_usd_per_million=0.412, peak_gib=1
    )
    key = ["float32", 64, 32, 8, 128]
    assert layer_bytes(key, 1000, "eager") < layer_bytes(key, 1000, "peer")
    assert layer_bytes(key, 0, "linear_router") > layer_bytes(key, 0, "product_router")
    for bad in [0.0, float("nan"), -1.0, float("inf"), True]:
        with pytest.raises(ValueError):
            latency([bad] * 11, 1, 1, "L4", 1024)
    with pytest.raises(ValueError):
        parse(b'{"ms":1,"ms":2}')


def test_grid_rejects_bad_cells() -> None:
    runtime = parse((score.ROOT / "runtime.json").read_bytes())
    report = fixture({}, runtime)
    records = report["records"]
    one = records["L4-2"]["data"][0]
    one["cases"][0]["skipped"] = 1
    with pytest.raises(ValueError, match="sink assignments"):
        score.validate(records, "heldout", runtime, True)
    one["cases"][0]["skipped"] = 0
    one["key"][-1] = 1
    with pytest.raises(ValueError, match="kernel grid"):
        score.validate(records, "heldout", runtime, True)
    with pytest.raises(ValueError, match="identity"):
        score.validate(records, "development", runtime, True)


def test_auth_and_claim(tmp_path: Path) -> None:
    root = tmp_path / "prod"
    root.mkdir()
    pin = {"scope": score.SCOPE, "source": score.SOURCE}
    registry = Registry()

    def acquire(token: str) -> Row:
        return custody.acquire(
            root, Volume(), registry, token, pin, tmp_path, "in-synthetic"
        )

    with pytest.raises(ValueError, match="authorization"):
        acquire("")
    with pytest.raises(ValueError, match="independent"):
        acquire(custody.TOKEN)
    decision = dict(binding=pin, status="independent-pass", scope=score.SCOPE)
    (tmp_path / "referee.json").write_bytes(canonical(dict(decision, binding={})))
    with pytest.raises(ValueError, match="decision"):
        acquire(custody.TOKEN)
    assert custody.state(root) == "0/0/0/0/0" and not registry.reserved
    (tmp_path / "referee.json").write_bytes(canonical(decision))
    acquire(custody.TOKEN)
    assert custody.state(root) == "1/1/0/0/0"
    with pytest.raises(ValueError, match="spent"):
        acquire(custody.TOKEN)
    other = tmp_path / "empty"
    other.mkdir()
    with pytest.raises(ValueError, match="already reserved"):
        custody.acquire(
            other, Volume(), registry, custody.TOKEN, pin, tmp_path, "in-other"
        )
    with pytest.raises(ValueError):
        custody.write_once(root, "../escape", b"x")
    with pytest.raises(FileExistsError):
        custody.write_once(root, "claim.json", b"x")


def test_synthetic_export(tmp_path: Path) -> None:
    study = directory(tmp_path)
    pin = score.binding(study)
    runtime = parse((study / "runtime.json").read_bytes())
    report = fixture(pin, runtime)
    ledger = tmp_path / "ledger"
    ledger.mkdir()
    for step in range(3):
        custody.advance(ledger, Volume(), step, pin)
    (ledger / "records").mkdir()
    for name, row in report["records"].items():
        custody.write_once(ledger, "records/" + name + ".json", canonical(row))
    confirmation.finish(ledger, Volume(), report, runtime)
    assert custody.state(ledger) == "1/1/1/1/1"
    for filename in score.EXPORT:
        shutil.copy(ledger / filename, study / filename)
    result = offline_verify(study)
    assert (
        result["kind"] == "synthetic" and result["scoreboard"] == report["scoreboard"]
    )
    (study / score.EXPORT[0]).write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        score.verify(study)
    with pytest.raises(ValueError, match="binding"):
        score.check_export((ledger / score.EXPORT[0]).read_bytes(), {}, runtime)
    with pytest.raises(ValueError, match="identity|hardware"):
        score.validate(report["records"], "heldout", runtime)


def test_no_remote_access_without_human_authorization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("unexpected remote access")

    monkeypatch.setattr("modal.App", unexpected)
    with pytest.raises(ValueError, match="human authorization"):
        confirmation.launch("")


def test_source_map_and_invalid_ledger(tmp_path: Path) -> None:
    score.packages(score.ROOT)
    (tmp_path / "commitment.json").touch()
    with pytest.raises(ValueError, match="order"):
        custody.state(tmp_path)


def test_parity_failure_is_visible() -> None:
    from metrics import grid_score

    runtime = parse((score.ROOT / "runtime.json").read_bytes())
    rows = fixture({}, runtime)["records"]
    subset = {k[3:]: v["data"] for k, v in rows.items() if k.startswith("L4-")}
    case = subset["2"][0]["cases"][-1]["methods"]
    case["graph"] = dict(case["graph"], error=1e-10)
    result = grid_score(subset, "heldout", "L4")
    assert result["all_sink"] > 0 and result["parity"] is False


def test_distribution_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    study, inputs, ledger = (tmp_path / d for d in ("study", "inputs", "ledger"))
    dist = inputs / "dist"
    dist.mkdir(parents=True)
    study.mkdir()
    ledger.mkdir()
    files = {}
    for name in ("one", "two", "three"):
        source = name.encode()
        files[f"pkg/{name}/src/main.py"] = sha(source)
        with zipfile.ZipFile(dist / f"{name}-1.whl", "w") as wheel:
            wheel.writestr("main.py", source)
    archive = dist / "three-1.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        item = tarfile.TarInfo("three-1/src/main.py")
        item.size = len(source)
        tar.addfile(item, io.BytesIO(source))
    (study / "packages.json").write_bytes(canonical(dict(files=files)))
    monkeypatch.setattr(freeze, "ROOT", study)
    digests = freeze.distributions(inputs)
    (study / "runtime.json").write_bytes(canonical(dict(dist=digests)))
    pin = {"scope": score.SCOPE}
    decision = dict(binding=pin, status="independent-pass", scope=score.SCOPE)
    (tmp_path / "referee.json").write_bytes(canonical(decision))
    monkeypatch.setattr(score, "ROOT", study)
    monkeypatch.setattr(score, "verify", lambda root: dict(binding=pin))
    monkeypatch.setattr(confirmation, "INPUTS", inputs)
    monkeypatch.setattr(confirmation, "LEDGER", ledger)
    monkeypatch.setattr(confirmation, "AUDIT", tmp_path)

    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("registry reached before distribution checks")

    monkeypatch.setattr("modal.Dict.from_name", unexpected)

    def check(reason: str) -> None:
        with pytest.raises(ValueError, match=reason):
            confirmation.coordinate(custody.TOKEN, pin, {}, Volume())
        assert custody.state(ledger) == "0/0/0/0/0"
        assert not list(ledger.iterdir())

    missing = dist / "one-1.whl"
    saved = missing.read_bytes()
    missing.unlink()
    check("distribution coverage")
    missing.write_bytes(saved)
    files["pkg/one/src/main.py"] = sha(b"different")
    (study / "packages.json").write_bytes(canonical(dict(files=files)))
    check("archive source")
    files["pkg/one/src/main.py"] = sha(b"one")
    (study / "packages.json").write_bytes(canonical(dict(files=files)))
    archive.write_bytes(b"changed")
    check("distribution identity")


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("started", True, "execution"),
        ("finished", True, "execution"),
        ("count", True, "partition"),
        ("count", 1.0, "partition"),
        ("device", ["L4"], "hardware"),
        ("device", "  ", "hardware"),
    ],
)
def test_execution_types(field: str, value: object, reason: str) -> None:
    runtime = parse((score.ROOT / "runtime.json").read_bytes())
    records = fixture({}, runtime)["records"]
    row = records["L4-2"]
    if field == "finished":
        row["started"] = 0.5
    row[field] = value
    with pytest.raises(ValueError, match=reason):
        score.validate(records, "heldout", runtime, True)


def test_layout_workload() -> None:
    runtime = parse((score.ROOT / "runtime.json").read_bytes())
    records = fixture({}, runtime)["records"]
    row = records["L4-layout"]
    for field, value in (
        ("context_length", 128),
        ("decode_steps", True),
        ("seed", SEED["development"]),
        ("workload_sha256", "0" * 64),
    ):
        before = row[field]
        row[field] = value
        with pytest.raises(ValueError, match="workload"):
            score.validate(records, "heldout", runtime, True)
        row[field] = before

    original = row["data"]
    archive = score.unpack((score.ROOT / "development.json.gz").read_bytes())
    measured = archive["records"]["development/layout/L4-layout.json"]
    row["data"] = measured["data"]
    with pytest.raises(ValueError, match="layout phase"):
        score.validate(records, "heldout", runtime, True)
    row["data"] = original
    row["sources"] = measured["sources"]
    with pytest.raises(ValueError, match="worker source"):
        score.validate(records, "heldout", runtime, True)
    row["sources"] = score.confirmation_sources("layout")

    modes = row["data"]["7B"]["modes"]
    modes.reverse()
    with pytest.raises(ValueError, match="layout phase"):
        score.validate(records, "heldout", runtime, True)
    modes.reverse()
    for model in row["data"].values():
        model["modes"][0]["tokens"] = 128
    row.update(workload("heldout", "layout", SEED["heldout"], row["data"]))
    assert row["context_length"] == 128
    with pytest.raises(ValueError, match="layout phase"):
        score.validate(records, "heldout", runtime, True)


def test_volume_transport_dispatch_verifies_receipts(tmp_path: Path) -> None:
    study = directory(tmp_path)
    runtime = parse((study / "runtime.json").read_bytes())
    rows = fixture({}, runtime)["records"]
    execution = "in-transport-check"
    transport_dir = tmp_path / "transport"
    slot = transport_dir / execution
    slot.mkdir(parents=True)

    class Handle:
        def __init__(self, chip: str, kind: str, tamper: str = "") -> None:
            self.chip = chip
            self.kind = kind
            self.tamper = tamper

        def spawn(self, exec_id: str, job: str, code: dict[str, str]) -> "Handle":
            assert exec_id == execution and code
            name = f"{self.chip}-{job}"
            raw = canonical(rows[name])
            (slot / f"{name}.json").write_bytes(
                b"corrupt" if self.tamper == "bytes" else raw
            )
            self._receipt: dict[str, str | int] = {
                "sha256": "0" * 64 if self.tamper == "sha" else sha(raw),
                "size": True if self.tamper == "bool" else len(raw),
            }
            return self

        def get(self) -> dict[str, str | int]:
            return self._receipt

    workers = {
        (c, k): Handle(c, k) for c in PRICE for k in ("kernels", "layout", "serving")
    }
    ledger = tmp_path / "ledger"
    ledger.mkdir()
    out = confirmation.dispatch(
        ledger, study, workers, execution, Volume(), transport_dir
    )
    assert set(out) == set(rows)
    for tamper, match in (
        ("sha", "transport digest"),
        ("bytes", "transport digest"),
        ("bool", "transport receipt"),
    ):
        bad_ledger = tmp_path / f"ledger-{tamper}"
        bad_ledger.mkdir()
        for p in slot.iterdir():
            p.unlink()
        bad_workers = dict(workers)
        bad_workers[("L4", "kernels")] = Handle("L4", "kernels", tamper)
        with pytest.raises(ValueError, match=match):
            confirmation.dispatch(
                bad_ledger, study, bad_workers, execution, Volume(), transport_dir
            )
