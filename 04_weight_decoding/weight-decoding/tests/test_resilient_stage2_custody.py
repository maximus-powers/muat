import hashlib
import os
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
from weight_decoding.resilient_stage2_custody import (
    PILLARS,
    Authorization,
    Binding,
    CoordinatorLedger,
    publish_exclusive,
    screen_fit_corpus,
    worker_options,
)

TOKEN = "human:16fd2706-8baf-433b-82eb-8c7fada847da:proofs"
BINDING = Binding("proofs/run", "a" * 64, "b" * 64)
APPROVAL = Authorization("proofs", hashlib.sha256(TOKEN.encode()).hexdigest(), BINDING)


class Volume:
    def __init__(self) -> None:
        self.events: list[str] = []

    def reload(self) -> None:
        self.events.append("reload")

    def commit(self) -> None:
        self.events.append("commit")


@dataclass
class Handle:
    object_id: str
    preempt: bool = False

    def get(self) -> str:
        if self.preempt:
            raise InterruptedError
        return self.object_id


def test_short_writes_mount_alias_and_exclusivity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    actual = tmp_path / "volume"
    actual.mkdir()
    write = os.write
    for name in ("cache", "spool"):
        mount = tmp_path / name
        mount.symlink_to(actual, target_is_directory=True)
        data = b"worker plan"
        path = Path("nested") / name
        with monkeypatch.context() as m:
            m.setattr(os, "write", lambda fd, data: write(fd, data[:2]))
            assert (
                publish_exclusive(mount, path, data) == hashlib.sha256(data).hexdigest()
            )
        with pytest.raises(FileExistsError):
            publish_exclusive(mount, path, b"changed")
        assert (actual / path).read_bytes() == data
    (actual / "escape").symlink_to(tmp_path, target_is_directory=True)
    for path in (Path("escape/bad"), Path("escape")):
        with pytest.raises(OSError):
            publish_exclusive(mount, path, b"bad")
    assert not (tmp_path / "bad").exists()
    with pytest.raises(ValueError):
        publish_exclusive(mount, Path("../bad"), b"bad")
    monkeypatch.setattr(os, "write", lambda fd, data: len(data))
    with pytest.raises(OSError, match="read-back"):
        publish_exclusive(mount, Path("incomplete"), b"x")


def test_resume_only_original_calls(tmp_path: Path) -> None:
    volume = Volume()
    launched: list[str] = []
    attached: list[str] = []

    def spawn(worker: str) -> Handle:
        assert volume.events[-1] == "commit"
        launched.append(worker)
        return Handle("fc-" + worker, True)

    def attach(call_id: str) -> Handle:
        attached.append(call_id)
        return Handle(call_id)

    def run(
        execution: str = "one",
        claim: str = "c" * 64,
        plan: tuple[str, ...] = ("alpha", "beta"),
    ) -> tuple[str, ...]:
        return CoordinatorLedger(tmp_path, volume).coordinate(
            claim_sha256=claim,
            execution_id=execution,
            workers=plan,
            approval=APPROVAL,
            binding=BINDING,
            scope="proofs",
            token=TOKEN,
            spawn=spawn,
            from_id=attach,
        )

    with pytest.raises(InterruptedError):
        run()
    assert launched == ["alpha", "beta"]
    folder = tmp_path / "claims" / ("c" * 64)
    assert (folder / "plan.json").exists() and "fc-beta" in (
        folder / "1.json"
    ).read_text()
    assert all(TOKEN not in p.read_text() for p in tmp_path.rglob("*") if p.is_file())
    assert run() == ("fc-alpha", "fc-beta")
    assert attached == ["fc-alpha", "fc-beta"]
    assert volume.events.count("reload") == 2
    for execution, claim, plan in [
        ("two", "c" * 64, ("alpha", "beta")),
        ("one", "d" * 64, ("alpha", "beta")),
        ("one", "c" * 64, ("beta", "alpha")),
    ]:
        with pytest.raises(ValueError, match="Spent"):
            run(execution, claim, plan)
    assert launched == ["alpha", "beta"]
    assert worker_options() == {"retries": 0, "nonpreemptible": True}


def test_interrupted_spawn_cannot_trigger_a_second_dispatch(tmp_path: Path) -> None:
    calls: list[str] = []

    def interrupted(name: str) -> Handle:
        calls.append(name)
        raise InterruptedError

    def run() -> None:
        CoordinatorLedger(tmp_path, Volume()).coordinate(
            claim_sha256="e" * 64,
            execution_id="one",
            workers=("worker",),
            approval=APPROVAL,
            binding=BINDING,
            scope="proofs",
            token=TOKEN,
            spawn=interrupted,
            from_id=Handle,
        )

    with pytest.raises(InterruptedError):
        run()
    with pytest.raises(RuntimeError, match="intent"):
        run()
    assert calls == ["worker"]


def test_scoped_authorization() -> None:
    assert APPROVAL.validate(TOKEN, "proofs", BINDING)
    for binding in (
        replace(BINDING, claim_key="other"),
        replace(BINDING, freeze_manifest_sha256="f" * 64),
        replace(BINDING, scorer_binding_sha256="0" * 64),
    ):
        with pytest.raises(ValueError):
            APPROVAL.validate(TOKEN, "proofs", binding)
    with pytest.raises(ValueError):
        APPROVAL.validate(TOKEN, "code", BINDING)
    invalid = TOKEN.replace("-433b-", "-133b-")
    with pytest.raises(ValueError, match="UUIDv4"):
        replace(
            APPROVAL, token_sha256=hashlib.sha256(invalid.encode()).hexdigest()
        ).validate(invalid, "proofs", BINDING)


def test_benchmark_first_screening() -> None:
    prompts = tuple(
        f"Find a circuit in the complete directed graph with {i} vertices."
        for i in range(164)
    )
    candidates = {
        p: [
            prompts[-1].upper(),
            "Solve this carefully. " + prompts[0],
            p + " distinct exercise",
        ]
        for p in PILLARS
    }
    clean = screen_fit_corpus({"unsplit": prompts}, candidates, min_panel=164)
    assert clean == {p: (p + " distinct exercise",) for p in PILLARS}
    assert len(prompts) == 164
    with pytest.raises(ValueError):
        screen_fit_corpus({"too_small": prompts[:63]}, candidates)
