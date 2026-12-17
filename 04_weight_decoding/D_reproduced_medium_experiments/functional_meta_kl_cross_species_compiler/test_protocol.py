"""CPU-only checks. All confirmation artifacts in these tests are synthetic."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import pytest
import torch
from panel import Teacher, development, manifest, tokens
from score_frozen import (
    BINDING,
    CLAIM,
    OUTPUTS,
    RESULTS,
    ROOT,
    authorize,
    check_input,
    digest,
    encode,
    read,
    replay,
    summarize,
)


def test_open_split_identity() -> None:
    banks = development()
    assert set(banks) == {"P_core", "P_fit", "P_select", "G_cov", "G_cal"}
    with pytest.raises(ValueError):
        manifest({**banks, "P_fit": banks["P_select"]})
    t = tokens(banks["P_fit"], "cpu")
    for species in ("selective_ssm", "sparse_moe"):
        y, h = Teacher(species, 41, "cpu")(t)
        assert y.shape == (1, 32, 2, 64)
        assert h.shape == (1, 4, 32, 32)
        assert not torch.allclose(h[:, 0], h[:, -1])
        assert float(h.amin()) < 0.95


def test_input_and_authorization() -> None:
    for worker in ("in-ab1", "in-0BBB:173462405-0"):
        check_input(worker)
    for bad in ("", "in-", "in-x:2", "in-z:5-3-4", "in-x:3-q", "in-x\n"):
        with pytest.raises(ValueError):
            check_input(bad)
    for bad in ("human:", str(uuid.uuid4()), "human:" + str(uuid.UUID(int=0))):
        with pytest.raises(ValueError):
            authorize(bad)


def test_single_use(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from stage2_scorer import evaluate_heldout as referee

    log = []

    class Claims:
        def put(self, key: str, value: dict[str, str], *, skip_if_exists: bool) -> bool:
            assert key == CLAIM and skip_if_exists
            log.append("claim")
            return len(log) == 1

    class Volume:
        def commit(self) -> None:
            assert read(tmp_path / "lock") == request
            log.append("commit")

    request = {"authorization": "human:" + str(uuid.uuid4()), "input": "in-z:35-4"}
    monkeypatch.setattr(referee, "LOCK", tmp_path / "lock")
    monkeypatch.setattr(referee, "claims", lambda: Claims())
    monkeypatch.setattr(referee, "VOL", Volume())
    referee.reserve(request)
    with pytest.raises(FileExistsError):
        referee.reserve(request)
    assert log == ["claim", "commit", "claim"]


def synthetic(folder: Path) -> str:
    data = read(RESULTS / "validation.json")
    del data["diagnostics"]
    for row in data["rows"]:
        if row["mode"] == "G_val_unseen":
            row["mode"] = "G_heldout_unseen"
        row["seed"] += 20
        for m in row["metrics"].values():
            m.update(retained=True, retention_ratio=1.0)
    auth = "human:" + str(uuid.uuid4())
    vectors, summary, receipt = (folder / name for name in OUTPUTS)
    vectors.write_bytes(encode(data))
    summary.write_bytes(encode(summarize(data, True)))
    receipt.write_bytes(
        encode(
            {
                "claim": CLAIM,
                "authorization": auth,
                "input": "in-synthetic:9-0",
                "binding": digest(BINDING),
                "hashes": {
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (vectors, summary)
                },
            }
        )
    )
    return auth


def test_git_free_and_tampering(tmp_path: Path) -> None:
    path = tmp_path / "experiment"
    shutil.copytree(ROOT, path, ignore=shutil.ignore_patterns("__pycache__", ".*"))

    def run(*args: str) -> str:
        return subprocess.check_output(
            [sys.executable, "-S", "score_frozen.py", *args], cwd=path, text=True
        ).strip()

    assert run() == "Development freeze verified. Stage 2 remains sealed."
    auth = synthetic(tmp_path)
    assert (
        run("--replay", str(tmp_path), "--human-authorization", auth)
        == "Held-out replay verified."
    )
    record = tmp_path / OUTPUTS[0]
    record.write_bytes(record.read_bytes() + b" ")
    with pytest.raises(ValueError):
        replay(tmp_path, digest(BINDING), auth)
    (path / "experiment.py").write_text("drift")
    with pytest.raises(subprocess.CalledProcessError):
        run()
