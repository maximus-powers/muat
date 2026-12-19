"""Exercise disk and integrity limits without downloading a checkpoint."""

import hashlib
import io

import numpy as np
import pytest


def test_verified_file_size_and_cleanup(tmp_path, monkeypatch):
    import extract_multichannel_mps as runner

    payload = b"data"
    item = {"size": 4, "sha256": hashlib.sha256(payload).hexdigest()}
    local = tmp_path / "config.json"
    monkeypatch.setattr(runner, "disk_guard", lambda reserve: None)
    runner.copy_verified(io.BytesIO(payload), local, item)
    assert local.read_bytes() == payload
    for bad in [b"dat", b"data+", b"xxxx"]:
        with pytest.raises(ValueError):
            runner.copy_verified(io.BytesIO(bad), tmp_path / "other.json", item)
        assert not (tmp_path / "other.json").exists()


def test_disk_floor_and_record_cap(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import extract_multichannel_mps as runner
    import study_data

    monkeypatch.setattr(
        study_data.shutil, "disk_usage", lambda path: SimpleNamespace(free=25 * 2**30)
    )
    with pytest.raises(OSError):
        runner.disk_guard(1)
    monkeypatch.setattr(runner, "disk_guard", lambda reserve: None)
    path = tmp_path / "response.npz"
    with pytest.raises(ValueError):
        runner.store(
            path, {"data": np.random.default_rng(42).random(200000)}, {"test": 1}
        )
    assert not path.exists()
    runner.store(path, {"data": np.arange(100)}, {"test": 1})
    assert path.stat().st_size <= 600000
    with np.load(path, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["data"], np.arange(100))


def test_failure_evicts_isolated_scratch(tmp_path, monkeypatch):
    import extract_multichannel_mps as runner

    monkeypatch.setattr(runner, "disk_guard", lambda reserve: None)

    def fail(row, folder):
        (folder / "model.safetensors").write_bytes(b"partial")
        raise ValueError("incomplete")

    monkeypatch.setattr(runner, "download", fail)
    with pytest.raises(ValueError, match="incomplete"):
        runner.collect({"expected_bytes": 11}, tmp_path)
    assert not list(tmp_path.iterdir())


def test_nonblocking_shared_lock(tmp_path):
    import fcntl

    import extract_multichannel_mps as runner

    shared = tmp_path / "shared.lock"
    shared.write_bytes(b"record")
    with shared.open("rb") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError), runner.locks(tmp_path, shared):
            pytest.fail("shared lock was bypassed")
    other = tmp_path / "other.lock"
    other.touch()
    with (
        runner.locks(tmp_path, shared),
        pytest.raises(BlockingIOError),
        runner.locks(tmp_path, other),
    ):
        pytest.fail("overlapping workers")
    assert shared.read_bytes() == b"record"


def test_attempts_survive_failures_and_cap(tmp_path, monkeypatch):
    import json

    import extract_multichannel_mps as runner

    monkeypatch.setattr(runner, "disk_guard", lambda reserve: None)
    row = {"index": 0, "expected_bytes": 40_000_000_000}

    def fail(row, folder):
        raise OSError("interrupted")

    monkeypatch.setattr(runner, "download", fail)
    for _ in range(2):
        with pytest.raises(OSError, match="interrupted"):
            runner.attempt(tmp_path, row, [row])
    path = tmp_path / "transfers_2b.json"
    ledger = json.loads(path.read_text())
    assert ledger["total"] == 80_000_000_000 and len(ledger["attempts"]) == 2
    with pytest.raises(ValueError, match="budget"):
        runner.attempt(tmp_path, row, [row])
    assert json.loads(path.read_text()) == ledger
    ledger["total"] = 0
    path.write_text(json.dumps(ledger))
    with pytest.raises(ValueError, match="ledger"):
        runner.attempt(tmp_path, row, [row])


def test_tensor_identity_before_model_load(tmp_path, monkeypatch):
    import json

    import extract_multichannel_mps as runner
    import torch
    from safetensors.torch import save_file

    monkeypatch.setattr(runner, "disk_guard", lambda reserve: None)

    def stage(row, folder):
        save_file(
            {"x": torch.arange(4, dtype=torch.float32, device="cpu")},
            folder / "model.safetensors",
        )

    stage(None, tmp_path)
    header = json.dumps(["x", "torch.float32", [4]], separators=(",", ":")).encode()
    digest = hashlib.sha256(
        len(header).to_bytes(8, "big")
        + header
        + np.arange(4, dtype=np.float32).tobytes()
    ).hexdigest()
    assert runner.tensor_digest(tmp_path / "model.safetensors") == (digest, 4)
    monkeypatch.setattr(runner, "download", stage)
    with pytest.raises(ValueError, match="tensor identity"):
        runner.collect(
            {"expected_bytes": 8, "weights_sha256": "wrong", "parameters": 4}, tmp_path
        )


def test_completion_requires_all_receipts_and_matching_npz(tmp_path, monkeypatch):
    import json

    import extract_multichannel_mps as runner

    monkeypatch.setattr(runner, "disk_guard", lambda reserve: None)
    rows = [
        {
            "index": i,
            "repo_id": f"repo-{i}",
            "revision_sha": str(i),
            "weights_sha256": f"weights-{i}",
            "entry_sha256": str(i),
            "expected_bytes": 5,
        }
        for i in range(200)
    ]
    materials = runner.sources()
    arrays = {
        key: np.zeros(shape, dtype=dtype)
        for key, (shape, dtype) in runner.SCHEMA.items()
    }
    ledger = {
        "attempts": [{"index": i, "charged_bytes": 5} for i in range(200)],
        "total": 1000,
        "cap": runner.TRANSFER_CAP,
    }
    runner.atomic_json(tmp_path / "transfers_2b.json", ledger)
    for row in rows[:-1]:
        runner.record(tmp_path, row, materials, arrays)
    with pytest.raises(FileNotFoundError):
        runner.complete(tmp_path, rows, materials)
    assert not (tmp_path / "complete_2b.json").exists()
    runner.record(tmp_path, rows[-1], materials, arrays)
    path = tmp_path / "002.npz"
    original = path.read_bytes()
    path.write_bytes(original + b"changed")
    with pytest.raises(ValueError):
        runner.complete(tmp_path, rows, materials)
    assert not (tmp_path / "complete_2b.json").exists()
    path.write_bytes(original)
    with pytest.raises(ValueError):
        runner.check_record(tmp_path, rows[2], {**materials, "panel": "wrong"})
    runner.complete(tmp_path, rows, materials)
    proof = json.loads((tmp_path / "complete_2b.json").read_text())
    assert len(proof["receipts"]) == 200
    rec = json.loads((tmp_path / "002.json").read_text())
    assert rec["npz_sha256"] == hashlib.sha256(original).hexdigest()
    assert rec["identity"]["sources"] == materials
