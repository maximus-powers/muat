"""Synthetic confirmation records and crash-consistent custody transitions."""

from __future__ import annotations

import json
import itertools
from pathlib import Path
from typing import Any
import pytest

from confirmation import (
    APPROVER,
    COUNTERS,
    SCOPE,
    authorize,
    coordinate,
    judge,
    state,
    validate_export,
)
from design import PRIMARY
from metrics import Row, IMAGES, PINS, canonical, sha
from score_frozen import ROOT


class Storage:
    spent = False

    def put(self, key: str, value: str, *, skip_if_exists: bool) -> bool:
        assert key == SCOPE and len(value) == 64 and skip_if_exists
        if self.spent:
            return False
        self.spent = True
        return True

    def reload(self) -> None:
        pass

    def commit(self) -> None:
        pass


def fixture() -> tuple[Row, Row, Row, Row, Row]:
    split = json.loads((ROOT / "splits_manifest.json").read_bytes())
    binding = dict(
        scope=SCOPE, status="frozen", eligible=True, study="a" * 64, checkpoint="b" * 64
    )
    panel: Row = dict(
        ids={k: ["sealed"] for k in (*PRIMARY, "mbpp")},
        passages=list(range(1000000, 1000128)),
    )
    decision = dict(
        status="independent-pass",
        scope=SCOPE,
        binding=binding,
        panel_sha256=sha(canonical(panel)),
    )
    records: Row = {}
    for task in panel["ids"]:
        pkg = (
            "evalplus"
            if task in ("humaneval", "mbpp")
            else "lighteval"
            if task == "math_500"
            else "lm_eval"
        )
        cmd = {
            "lm_eval": ["lm_eval", "run"],
            "lighteval": ["lighteval", "vllm"],
            "evalplus": ["evalplus.evaluate", "--model"],
        }[pkg]
        records[task] = dict(
            checkpoint=binding["checkpoint"],
            vllm="0.10.1.1",
            image=IMAGES[pkg],
            package=pkg,
            version=PINS[pkg],
            command=cmd,
            task=task,
            active_suite=task,
            artifacts={"file": "c" * 64},
            scores={"sealed": 0},
        )
        if pkg == "evalplus":
            records[task]["outcomes"] = {"sealed": ["pass", "timeout"]}
    w = [
        dict(
            id=i,
            token_ids=[42] * 511 + [151645],
            stopped_on_eos=False,
            finish_reason="length",
            prose_logprobs=[-1.0],
            total_4grams=508,
            unique_4grams=1,
        )
        for i in panel["passages"]
    ]
    records["retention"] = dict(
        checkpoint=binding["checkpoint"],
        vllm="0.10.1.1",
        image=IMAGES["lm_eval"],
        task="retention",
        witnesses=w,
    )
    from metrics import INSTALLATIONS

    for r in records.values():
        pkg = r.get("package", "lm_eval")
        count, checksum = INSTALLATIONS[pkg]
        r["packages"] = "e" * 64
        r["panel_sha256"] = decision["panel_sha256"]
        r["installation"] = dict(
            package=pkg,
            image=IMAGES[pkg],
            version=PINS[pkg],
            packages=r["packages"],
            verified_files=count,
            installed_sha256=checksum,
        )
    return binding, decision, panel, split, records


@pytest.mark.parametrize(
    "pair", list(itertools.product(("pass", "fail", "timeout"), repeat=2))
)
def test_judgement(pair: tuple[str, str]) -> None:
    assert judge(list(pair)) == int(pair == ("pass", "pass"))


@pytest.mark.parametrize(
    "pair", [["pass"], ["pass", "unknown"], ["timeout", "fail", "pass"], None]
)
def test_invalid_judgement(pair: Any) -> None:
    with pytest.raises(ValueError):
        judge(pair)


def test_export(tmp_path: Path) -> None:
    binding, decision, panel, split, records = fixture()
    store = Storage()

    def evaluate(p: Row, workers: int) -> Row:
        assert p == panel and workers == 6 and state(tmp_path) == [1, 1, 1, 1, 0]
        return records

    def once() -> Row:
        return coordinate(
            tmp_path,
            store,
            store,
            APPROVER,
            decision,
            binding,
            split,
            lambda: panel,
            evaluate,
        )

    assert state(tmp_path) == [0] * 5
    result = once()
    assert result == json.loads((tmp_path / "exports.json").read_bytes())
    assert state(tmp_path) == [1] * 5
    assert (
        validate_export(result, panel, split, decision, binding)["retention"][
            "eos_count"
        ]
        == 0
    )
    with pytest.raises(ValueError):
        once()
    records["mbpp"]["installation"]["verified_files"] -= 1
    with pytest.raises(ValueError, match="Unverified"):
        validate_export(result, panel, split, decision, binding)
    records["mbpp"]["installation"]["verified_files"] += 1
    records["humaneval"]["scores"]["sealed"] = 1
    with pytest.raises(ValueError, match="EvalPlus"):
        validate_export(result, panel, split, decision, binding)
    records["humaneval"]["scores"]["sealed"] = 0
    result["counts"][COUNTERS[3]] = 0
    with pytest.raises(ValueError, match="custody"):
        validate_export(result, panel, split, decision, binding)


def test_fail_closed(tmp_path: Path) -> None:
    binding, decision, panel, split, records = fixture()
    for grant, review, study in [
        ("wrong", decision, binding),
        (APPROVER, dict(decision, status="fail"), binding),
        (APPROVER, decision, dict(binding, eligible=False)),
    ]:
        with pytest.raises(ValueError):
            authorize(grant, review, study)
    panel["ids"]["mbpp"] = split["open"]["mbpp"][:1]
    decision["panel_sha256"] = sha(canonical(panel))
    store = Storage()
    with pytest.raises(ValueError, match="overlap"):
        coordinate(
            tmp_path,
            store,
            store,
            APPROVER,
            decision,
            binding,
            split,
            lambda: panel,
            lambda p, n: records,
        )
    assert state(tmp_path) == [1, 1, 1, 0, 0]
    with pytest.raises(ValueError, match="Already claimed"):
        coordinate(
            tmp_path,
            store,
            store,
            APPROVER,
            decision,
            binding,
            split,
            lambda: panel,
            lambda p, n: records,
        )


@pytest.mark.parametrize(
    "pair", list(itertools.product(("pass", "fail", "timeout"), repeat=2))
)
def test_export_outcomes(pair: tuple[str, str]) -> None:
    binding, decision, panel, split, records = fixture()
    for k in ("humaneval", "mbpp"):
        records[k]["outcomes"]["sealed"] = list(pair)
        records[k]["scores"]["sealed"] = int(pair == ("pass", "pass"))
    export = dict(
        binding=binding,
        counts=dict.fromkeys(COUNTERS, 1),
        panel_sha256=decision["panel_sha256"],
        records=records,
    )
    verified = validate_export(export, panel, split, decision, binding)
    assert (
        verified["mbpp"]["correct"]
        == verified["humaneval"]["correct"]
        == int(pair == ("pass", "pass"))
    )


def test_interrupted_registry(tmp_path: Path) -> None:
    binding, decision, panel, split, records = fixture()
    store = Storage()
    store.spent = True

    def never() -> Row:
        raise AssertionError("The panel was accessed after the claim")

    with pytest.raises(ValueError, match="Duplicate production"):
        coordinate(
            tmp_path,
            store,
            store,
            APPROVER,
            decision,
            binding,
            split,
            never,
            lambda p, n: records,
        )
    assert state(tmp_path) == [0] * 5


def test_transport_binding() -> None:
    from confirmation import fetch_record

    raw = canonical(
        dict(
            task="retention",
            panel_sha256="a" * 64,
            checkpoint="b" * 64,
            items=["word"] * 5000,
        )
    )
    digest = sha(raw)
    assert len(raw) > 8192 and len(digest.encode()) < 256

    class Transport:
        data = raw

        def read_file(self, path: str) -> list[bytes]:
            assert path == digest + ".json"
            return [self.data[:19], self.data[19:]]

    store = Transport()

    def fetch(
        value: str = digest,
        task: str = "retention",
        panel: str = "a" * 64,
        model: str = "b" * 64,
    ) -> Row:
        return fetch_record(store, value, task, panel, model)

    assert fetch() == json.loads(raw)
    for invalid in ("/" * 64, "a" * 65, "", raw.decode()):
        with pytest.raises(ValueError, match="receipt"):
            fetch(invalid)
    for key in ("task", "panel", "model"):
        with pytest.raises(ValueError, match="binding"):
            fetch(**{key: "other"})
    store.data = raw[:-1]
    with pytest.raises(ValueError, match="digest"):
        fetch()


def test_offline_worker_digest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the serialized worker body with a synthetic evaluator and no cloud access."""
    import inspect
    import io
    import runpy
    import subprocess
    import sys
    import tarfile
    from types import SimpleNamespace

    writes = []

    def lookup(key: str) -> Any:
        writes.append(key)
        return SimpleNamespace(commit=lambda: writes.append("commit"))

    fake = SimpleNamespace(
        Image=SimpleNamespace(from_id=lambda value: value),
        Volume=SimpleNamespace(from_name=lookup),
        current_input_id=lambda: str(tmp_path / "worker"),
    )
    monkeypatch.setitem(sys.modules, "modal", fake)
    module = runpy.run_path(str(ROOT / "dispatch.py"))

    def decorator(**options: Any) -> Any:
        assert (
            options["serialized"]
            and options["block_network"]
            and options["retries"] == 0
        )
        return lambda fn: fn

    worker = module["register"](
        SimpleNamespace(function=decorator), "lm", {"/transport": object()}, sealed=True
    )
    assert inspect.getclosurevars(worker).nonlocals == dict(image="lm", sealed=True)
    monkeypatch.setitem(worker.__globals__, "TRANSPORT_ROOT", str(tmp_path))
    monkeypatch.setenv("MODAL_IMAGE_ID", "synthetic")
    assert not writes
    raw = canonical(
        dict(
            task="retention",
            panel_sha256="a" * 64,
            checkpoint="b" * 64,
            payload="x" * 20000,
        )
    )

    def pretend(args: list[str], **kwargs: Any) -> Any:
        if args[0] != "nvidia-smi":
            (kwargs["cwd"] / "receipt.json").write_bytes(raw)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", pretend)
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        item = tarfile.TarInfo(
            "04_domain/D_studies/from_scratch_multiresolution_test/sealed.py"
        )
        tar.addfile(item, io.BytesIO())
    receipt = worker(buffer.getvalue(), "retention", "closed", "a" * 64)
    assert receipt == sha(raw) and len(receipt.encode()) < 256
    assert (tmp_path / (receipt + ".json")).read_bytes() == raw
    assert writes == [module["TRANSPORT"], "commit"]
