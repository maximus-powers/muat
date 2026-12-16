"""Only fake ledgers, temporary files, synthetic suffixes and fabricated bits."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from copy import deepcopy
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock

import modal
import pytest

import offline
import recovery_core as core
import run_recovery as runner
import verify_recovery as audit

HUMAN = "human:recovery:synthetic.test"
ORIGINAL = audit.ORIGINAL_SHA
IDENTITY = {
    k: p + "-" + "A" * 26 for k, p in (("task", "ta"), ("input", "in"), ("call", "fc"))
}
BARE_INPUT = "in-01MA09QT5JXFZTB1NJ1AGEEGJ3"
STREAM_INPUT = BARE_INPUT + ":1797454127572-0"
TINY = "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T"


class Ledger(dict[str, Any]):
    def contains(self, key: str) -> bool:
        return key in self

    def put(self, key: str, value: object, *, skip_if_exists: bool) -> bool:
        assert key == audit.KEY and skip_if_exists
        if key in self:
            return False
        self[key] = deepcopy(value)
        return True


@pytest.fixture
def recovery() -> str:
    return audit.frozen.digest(audit.BOUND)


@pytest.fixture
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> core.State:
    state = core.State(
        Ledger({audit.frozen.KEY: audit.FIRST}),
        Mock(),
        tmp_path / "mount" / audit.STUDY,
    )
    state.root.mkdir(parents=True)
    state.original.parent.mkdir()
    state.original.write_bytes(audit.FIRST.encode())
    monkeypatch.setattr(core, "live", lambda: IDENTITY.copy())
    return state


@pytest.mark.parametrize(
    "value",
    [
        "",
        "human:old",
        "agent:recovery:abc",
        "human:recovery:",
        "human:recovery:abc\n",
        "human:recovery:" + "a" * 129,
    ],
)
def test_invalid_reference(value: str) -> None:
    with pytest.raises(ValueError):
        audit.authorization(value)


@pytest.mark.parametrize("side", ["original", "recovery"])
def test_approval(side: str, recovery: str) -> None:
    with pytest.raises(ValueError, match="Unapproved"):
        audit.verify(
            "0" * 64 if side == "original" else ORIGINAL,
            "1" * 64 if side == "recovery" else recovery,
        )


@pytest.mark.parametrize(
    "fault",
    [
        "missing_dict",
        "changed_dict",
        "missing_lock",
        "newline",
        "spent_key",
        "spent_lock",
        "partial",
        "prior",
        "lost_race",
        "lock_race",
        "commit",
        "reload",
        "lost_lock",
        "lost_key",
        "first_changed",
    ],
)
def test_before_render(
    state: core.State, recovery: str, fault: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger: Any = state.ledger
    volume: Any = state.volume
    if fault == "missing_dict":
        del ledger[audit.frozen.KEY]
    elif fault == "changed_dict":
        ledger[audit.frozen.KEY] = IDENTITY["task"]
    elif fault == "missing_lock":
        state.original.unlink()
    elif fault == "newline":
        state.original.write_text(audit.FIRST + "\n")
    elif fault == "spent_key":
        ledger[audit.KEY] = None
    elif fault == "spent_lock":
        state.lock.touch()
    elif fault in ("partial", "prior"):
        folder = state.root / ("results" if fault == "partial" else "recovery")
        folder.mkdir()
        (folder / (".tmp" if fault == "partial" else audit.RECEIPT)).touch()
    elif fault == "lost_race":
        monkeypatch.setattr(ledger, "put", Mock(return_value=False))
    elif fault == "lock_race":

        def compete(*args: Any, **kwargs: Any) -> bool:
            state.lock.write_bytes(b"winner")
            return True

        monkeypatch.setattr(ledger, "put", compete)
    elif fault in ("commit", "reload"):
        getattr(volume, fault).side_effect = OSError
    elif fault == "lost_lock":
        volume.reload.side_effect = state.lock.unlink
    elif fault == "lost_key":
        volume.reload.side_effect = lambda: ledger.pop(audit.KEY)
    else:
        volume.reload.side_effect = lambda: state.original.write_bytes(b"changed")
    with pytest.raises((ValueError, OSError)):
        state.reserve(recovery, HUMAN)
    if fault == "lock_race":
        assert state.lock.read_bytes() == b"winner"
    if fault == "lost_race":
        assert not state.lock.exists()


@pytest.mark.parametrize(
    "field",
    [
        "task",
        "call",
        "input",
        "original_binding",
        "recovery_binding",
        "human_authorization",
        "attempt1_task",
    ],
)
@pytest.mark.parametrize("record", ["dict", "lock", "both"])
def test_every_claim_field(
    state: core.State, recovery: str, field: str, record: str
) -> None:
    claim = state.reserve(recovery, HUMAN)
    changed = {**claim, field: "different"}
    ledger: Any = state.ledger
    if record != "dict":
        state.lock.write_text(audit.frozen.canonical(changed))
    if record != "lock":
        ledger[audit.KEY] = changed
    with pytest.raises(ValueError):
        state.guard(claim, recovery, HUMAN)


@pytest.mark.parametrize("key", ["task", "input", "call"])
@pytest.mark.parametrize("change", ["missing", "first", "different"])
def test_live_identity(
    state: core.State,
    recovery: str,
    key: str,
    change: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    claim = state.reserve(recovery, HUMAN)
    first = json.loads(audit.EVIDENCE.read_bytes())["attempt1"]
    value = {
        "missing": "",
        "first": first[key],
        "different": IDENTITY[key].replace("A", "B"),
    }[change]
    monkeypatch.setattr(core, "live", lambda: {**IDENTITY, key: value})
    with pytest.raises(ValueError):
        state.guard(claim, recovery, HUMAN)


@pytest.mark.parametrize(
    "value", [BARE_INPUT, STREAM_INPUT, BARE_INPUT.lower() + ":1-23"]
)
def test_input_id(value: str, recovery: str) -> None:
    claim = audit.claim_record({**IDENTITY, "input": value}, recovery, HUMAN)
    assert claim["input"] == value


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("input", BARE_INPUT[:-1]),
        ("input", BARE_INPUT + "A"),
        ("input", BARE_INPUT + ":1"),
        ("input", BARE_INPUT + ":-0"),
        ("input", BARE_INPUT + ":1-"),
        ("input", BARE_INPUT + ":a-0"),
        ("input", BARE_INPUT + ":1-a"),
        ("input", BARE_INPUT + ":1-2-3"),
        ("input", STREAM_INPUT + "\n"),
        (
            "input",
            json.loads(audit.EVIDENCE.read_bytes())["attempt1"]["input"] + ":1-0",
        ),
        ("task", IDENTITY["task"] + ":1-0"),
        ("call", IDENTITY["call"] + ":1-0"),
    ],
)
def test_invalid_identity_before_reservation(
    state: core.State,
    recovery: str,
    monkeypatch: pytest.MonkeyPatch,
    key: str,
    value: str,
) -> None:
    monkeypatch.setattr(core, "live", lambda: {**IDENTITY, key: value})
    with pytest.raises(ValueError, match="Invalid Modal identity"):
        state.reserve(recovery, HUMAN)
    assert not state.ledger.contains(audit.KEY) and not state.lock.exists()


def test_preflight_identity(monkeypatch: pytest.MonkeyPatch, recovery: str) -> None:
    monkeypatch.setenv("MODAL_TASK_ID", IDENTITY["task"])
    monkeypatch.setattr(modal, "current_function_call_id", lambda: IDENTITY["call"])
    monkeypatch.setattr(modal, "current_input_id", lambda: STREAM_INPUT)
    monkeypatch.setattr(core, "mounted", Mock())
    monkeypatch.setattr(core, "precheck", lambda *args: ({}, {}))
    torch = MagicMock()
    torch.cuda.device_count.return_value = 0
    monkeypatch.setitem(sys.modules, "torch", torch)
    with pytest.warns(UserWarning, match="executing locally"):
        info = runner.preflight.local(ORIGINAL, recovery)
    assert info["live_identity_valid"] is True
    assert info["live_identity"] == {**IDENTITY, "input": STREAM_INPUT}
    monkeypatch.delenv("MODAL_TASK_ID")
    with (
        pytest.warns(UserWarning, match="executing locally"),
        pytest.raises(ValueError, match="Invalid Modal identity"),
    ):
        runner.preflight.local(ORIGINAL, recovery)


def test_once(state: core.State, recovery: str) -> None:
    claim = state.reserve(recovery, HUMAN)
    assert state.guard(claim, recovery, HUMAN)
    assert state.original.read_bytes() == audit.FIRST.encode()
    assert state.lock.read_bytes() == audit.frozen.canonical(claim).encode()
    with pytest.raises(ValueError, match="Spent"):
        state.reserve(recovery, HUMAN)


def test_shards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audit.freeze, "ROOT", tmp_path)
    revision = json.loads((audit.ORIGINAL / "pins.json").read_bytes())[TINY]
    path = (
        tmp_path
        / "hf/hub"
        / ("models--" + TINY.replace("/", "--"))
        / "snapshots"
        / revision
    )
    with pytest.raises(ValueError):
        offline.snapshot(TINY)
    path.mkdir(parents=True)
    (path / "config.json").write_text("{}")
    shard = path / "model.safetensors"
    shard.write_bytes(b"unit")
    assert offline.snapshot(TINY) == path
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"x": "one.safetensors", "y": "two.safetensors"}})
    )
    shard.rename(path / "one.safetensors")
    with pytest.raises(ValueError):
        offline.snapshot(TINY)
    (path / "two.safetensors").write_bytes(b"unit")
    assert offline.snapshot(TINY) == path
    shard.touch()
    with pytest.raises(ValueError):
        offline.snapshot(TINY)


class Tokenizer:
    def __init__(self) -> None:
        self.name_or_path = "/snapshot"
        self.init_kwargs = {"name_or_path": self.name_or_path}

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        if text == "Answer:":
            return [9]
        return [259 if text.startswith(" ") else 29871, int(text.split()[0])]

    def decode(self, ids: list[int]) -> str:
        return "Answer:" if ids == [9] else f"Answer: {ids[-1]:03d} units"


@pytest.fixture
def modules(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HOME", "/unused")
    for name in ("torch", "transformers", "arms", "routing", "fluency"):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    for name in ("capture", "evaluate"):
        monkeypatch.delitem(sys.modules, name, raising=False)
        # Track subsequent imports for removal even when no entry existed.
        monkeypatch.setitem(sys.modules, name, None)
        del sys.modules[name]
    transformers: Any = import_module("transformers")

    def fake_tokenizer(*args: Any, **kwargs: Any) -> Tokenizer:
        return Tokenizer()

    transformers.AutoTokenizer.from_pretrained.side_effect = fake_tokenizer
    panel: Any = import_module("panel")
    monkeypatch.setattr(offline, "snapshot", lambda name: Path("/snapshot"))
    capture = import_module("capture")
    evaluate = import_module("evaluate")
    return SimpleNamespace(
        panel=panel, capture=capture, evaluate=evaluate, transformers=transformers
    )


def test_continuation_uses_logical_name(
    modules: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    tok = offline.tokenizer(TINY, Path("/snapshot"))
    assert tok.name_or_path == tok.init_kwargs["name_or_path"] == TINY
    strings = [f" {j:03d} units" for j in range(1000)]
    rows = [SimpleNamespace(prompt="synthetic", options=strings)]

    def ids(tokenizer: Tokenizer) -> list[list[int]]:
        batches: list[list[int]] = []

        def intercept(t: Tokenizer, texts: list[str]) -> tuple[None, None]:
            if texts == ["synthetic"]:
                return None, None
            batches.extend(t.encode(s, add_special_tokens=False) for s in texts)
            raise StopIteration

        monkeypatch.setattr(modules.capture, "batch", intercept)
        with pytest.raises(StopIteration):
            modules.capture.continuation(None, tokenizer, rows)
        return batches

    assert ids(tok) == [[29871, j] for j in range(1000)]
    assert ids(Tokenizer()) == [[259, j] for j in range(1000)]


def synthetic_collection(modules: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    # Replace the renderers themselves. The real collect loop still looks up
    # generate and load by value and reaches the synthetic fluency function.
    panel = modules.panel
    evaluate = modules.evaluate
    data = import_module("test_study").synthetic()

    def generate(split: str, *, claimed: bool) -> list[object]:
        assert split == "heldout" and claimed and panel.authorized()
        assert evaluate.load is modules.capture.load is offline.load
        return []

    def prose(*args: Any, **kwargs: Any) -> list[object]:
        assert panel.authorized()
        return []

    def fluency(*args: Any, **kwargs: Any) -> Any:
        import_module("fluency").prose()
        return data["prose"]["base"]

    monkeypatch.setattr(panel, "generate", generate)
    monkeypatch.setattr(evaluate, "generate", generate)
    monkeypatch.setattr(panel, "prose", prose)
    monkeypatch.setattr(import_module("fluency"), "prose", prose)
    monkeypatch.setattr(evaluate, "NAMES", [TINY])
    monkeypatch.setattr(evaluate, "BASE", TINY)
    monkeypatch.setattr(evaluate, "ARMS", ())
    monkeypatch.setattr(evaluate, "score", Mock())
    monkeypatch.setattr(evaluate, "cohort", Mock(return_value=data))
    monkeypatch.setattr(evaluate, "fluency", fluency)
    monkeypatch.setattr(core, "precheck", Mock(return_value=({"selected": "wide"}, {})))


@pytest.mark.parametrize("where", ["generate", "prose", "adapter"])
def test_guard_failure_restores_scope(
    modules: Any,
    state: core.State,
    recovery: str,
    monkeypatch: pytest.MonkeyPatch,
    where: str,
) -> None:
    synthetic_collection(modules, monkeypatch)
    saved = modules.panel.authorized, modules.capture.load, modules.evaluate.load
    if where == "adapter":
        modules.transformers.AutoTokenizer.from_pretrained.side_effect = ValueError(
            "synthetic"
        )
    else:

        def invalidate(*args: Any, **kwargs: Any) -> None:
            if where == "generate":
                state.original.write_bytes(b"wrong")
            else:
                state.lock.write_bytes(b"wrong")
            modules.panel.authorized()
            pytest.fail("reached rendering")

        target = modules.evaluate if where == "generate" else import_module("fluency")
        monkeypatch.setattr(target, where, invalidate)
        monkeypatch.setattr(modules.panel, where, invalidate)
    with pytest.raises(ValueError, match="claim mismatch|synthetic"):
        core.score(state, ORIGINAL, recovery, HUMAN)
    assert saved == (
        modules.panel.authorized,
        modules.capture.load,
        modules.evaluate.load,
    )
    assert state.ledger.contains(audit.KEY)
    assert not (state.root / "results").exists()


def copy_checkout(target: Path) -> tuple[Path, Path]:
    repo = audit.HERE.parents[2]
    for path in [
        audit.ORIGINAL,
        audit.HERE,
        *(repo / p for p in audit.freeze.PACKAGES),
    ]:
        shutil.copytree(
            path,
            target / path.relative_to(repo),
            ignore=shutil.ignore_patterns(
                "*.pyc", "__pycache__", ".*cache", "*.egg-info", "heldout_*"
            ),
        )
    assert not (target / ".git").exists()
    return target / audit.ORIGINAL.relative_to(repo), target / audit.HERE.relative_to(
        repo
    )


def invoke(folder: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-S", *args],
        cwd=folder,
        check=False,
        text=True,
        capture_output=True,
    )


def test_synthetic_export(
    modules: Any,
    state: core.State,
    recovery: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(core, "live", lambda: {**IDENTITY, "input": STREAM_INPUT})
    synthetic_collection(modules, monkeypatch)
    saved = modules.panel.authorized, modules.capture.load, modules.evaluate.load
    expected = core.score(state, ORIGINAL, recovery, HUMAN)
    assert saved == (
        modules.panel.authorized,
        modules.capture.load,
        modules.evaluate.load,
    )
    assert modules.transformers.AutoTokenizer.from_pretrained.call_count == 2
    modules.transformers.AutoTokenizer.from_pretrained.assert_called_with(
        "/snapshot", trust_remote_code=False, local_files_only=True
    )
    model = modules.transformers.AutoModelForCausalLM.from_pretrained
    model.assert_called_with(
        "/snapshot",
        trust_remote_code=False,
        use_safetensors=True,
        weights_only=True,
        dtype=import_module("torch").bfloat16,
        device_map="cuda",
        local_files_only=True,
    )
    model.return_value.eval.return_value.requires_grad_.assert_called_with(False)
    assert {p.name for p in (state.root / "results").iterdir()} == audit.OUTPUTS
    assert {p.name for p in (state.root / "recovery").iterdir()} == {audit.RECEIPT}
    reader = core.State(state.ledger, Mock(), state.root)
    monkeypatch.setattr(core, "mounted", lambda volume: reader)
    read = runner.recovery_export_reader.local
    with pytest.warns(UserWarning, match="executing locally"):
        files = read(ORIGINAL, recovery, HUMAN)
    volume: Any = reader.volume
    volume.reload.assert_called_once()
    volume.commit.assert_not_called()
    proof = json.loads(files[audit.RECEIPT])
    assert proof["recovery"]["value"] == state.ledger.get(audit.KEY)
    assert proof["sha256"] == {n: audit.sha(files[n]) for n in audit.OUTPUTS}
    assert json.loads(files["heldout_receipt.json"])["binding"] == ORIGINAL
    original, sibling = copy_checkout(tmp_path / "checkout")
    with monkeypatch.context() as isolated:
        isolated.setattr(core, "HERE", sibling)
        isolated.setattr(audit.frozen, "RESULTS", original / "results")
        with pytest.raises(ValueError, match="Export changed"):
            core.export_local(files, recovery, HUMAN, "0" * 64)
        core.export_local(files, recovery, HUMAN, expected)
        with pytest.raises(ValueError):
            core.export_local(files, recovery, HUMAN, expected)
    verified = invoke(original, "score_frozen.py", "replay", "--verify")
    assert verified.stdout == "Held-out replay verified.\n", verified.stderr
    args = (
        "verify_recovery.py",
        "--approved-original-binding",
        ORIGINAL,
        "--approved-recovery-binding",
        recovery,
        "--human-authorization",
        HUMAN,
    )
    audited = invoke(sibling, *args)
    assert audited.stdout == "Recovery replay verified.\n", audited.stderr
    (sibling / "results" / audit.RECEIPT).write_bytes(files[audit.RECEIPT] + b" ")
    assert invoke(sibling, *args).returncode != 0
    (original / "results" / "heldout_summary.json").write_text("{}")
    assert invoke(original, "score_frozen.py", "replay", "--verify").returncode != 0
    (state.root / "results" / "heldout_report.md").write_text("changed")
    with (
        pytest.warns(UserWarning, match="executing locally"),
        pytest.raises(ValueError, match="Changed export"),
    ):
        read(ORIGINAL, recovery, HUMAN)


def test_binding_without_git(tmp_path: Path, recovery: str) -> None:
    original, sibling = copy_checkout(tmp_path / "portable")
    args = ("verify_recovery.py", "--approved-recovery-binding", recovery)
    result = invoke(sibling, *args)
    assert result.stdout == "Recovery freeze verified. Scoring remains on hold.\n", (
        result.stderr
    )
    for file in (
        sibling / "attempt1_abort_evidence.json",
        sibling / "run_recovery.py",
        sibling / audit.SUMS.name,
        original / "panel.py",
        original / "stage2_scorer/evaluate_heldout.py",
    ):
        saved = file.read_bytes()
        file.write_bytes(saved + b" ")
        assert invoke(sibling, *args).returncode != 0
        file.write_bytes(saved)


@pytest.mark.parametrize(
    "fault",
    [
        "original_key",
        "original_lock",
        "recovery_key",
        "recovery_lock",
        "partial_results",
        "partial_recovery",
    ],
)
def test_claim_lost_after_reload(state: core.State, recovery: str, fault: str) -> None:
    claim = state.reserve(recovery, HUMAN)
    ledger: Any = state.ledger
    if fault == "original_key":
        del ledger[audit.frozen.KEY]
    elif fault == "original_lock":
        state.original.unlink()
    elif fault == "recovery_key":
        del ledger[audit.KEY]
    elif fault == "recovery_lock":
        state.lock.unlink()
    else:
        folder = state.root / fault.removeprefix("partial_")
        folder.mkdir()
        (folder / ".partial").touch()
    with pytest.raises((OSError, ValueError)):
        state.guard(claim, recovery, HUMAN)


def test_no_unapproved_reservation(state: core.State, recovery: str) -> None:
    with pytest.raises(ValueError):
        core.score(state, ORIGINAL, recovery, "human:prior-decision")
    assert not state.ledger.contains(audit.KEY) and not state.lock.exists()


def test_offline_required(modules: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_HUB_OFFLINE")
    with pytest.raises(ValueError, match="Offline"):
        offline.load(TINY)
    modules.transformers.AutoTokenizer.from_pretrained.assert_not_called()


def test_boundary_mismatch(modules: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Tokenizer, "decode", lambda self, ids: "wrong")
    with pytest.raises(ValueError, match="Continuation boundary"):
        offline.load(TINY)
