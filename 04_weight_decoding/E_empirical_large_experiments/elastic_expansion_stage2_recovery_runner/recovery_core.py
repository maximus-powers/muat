"""One reservation, scoped collection and independent durable export checks."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any, Protocol, cast

import modal

import offline
from verify_recovery import (
    FIRST,
    HERE,
    KEY,
    MANIFEST_SHA,
    ORIGINAL,
    ORIGINAL_SHA,
    OUTPUTS,
    RECEIPT,
    STUDY,
    VOLUME,
    Record,
    authorization,
    check,
    claim_record,
    freeze,
    frozen,
    receipt,
    sha,
    verify,
)

REMOTE = Path("/opt/muat")
PARENT = Path("04_weight_decoding/E_empirical_large_experiments")
BASE = Path("/vol/refinement_state") / STUDY


class Ledger(Protocol):
    def contains(self, key: str) -> bool: ...
    def get(self, key: str) -> object: ...
    def put(self, key: str, value: object, *, skip_if_exists: bool) -> bool: ...


class Volume(Protocol):
    def commit(self) -> None: ...
    def reload(self) -> None: ...


def live() -> dict[str, str]:
    return {
        "task": os.environ.get("MODAL_TASK_ID", ""),
        "call": modal.current_function_call_id() or "",
        "input": modal.current_input_id() or "",
    }


def exclusive(path: Path, data: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(data)


def empty(path: Path) -> None:
    check(
        not path.is_symlink() and (not path.exists() or not any(path.iterdir())),
        "Partial or prior output",
    )


@dataclass(frozen=True)
class State:
    ledger: Ledger
    volume: Volume
    root: Path

    @property
    def original(self) -> Path:
        return self.root.parent / "unseal_claims" / (STUDY + ".lock")

    @property
    def lock(self) -> Path:
        return self.original.with_suffix(".recovery.lock")

    def intact(self) -> None:
        check(
            self.ledger.get(frozen.KEY) == FIRST
            and not self.original.is_symlink()
            and self.original.read_bytes() == FIRST.encode(),
            "Original claim mismatch",
        )

    def unscored(self) -> None:
        empty(self.root / "results")
        empty(self.root / "recovery")
        empty(HERE / "results")
        check(not list(frozen.RESULTS.glob("heldout_*")), "Already exported")

    def unused(self) -> None:
        self.intact()
        check(
            not self.ledger.contains(KEY) and not os.path.lexists(self.lock),
            "Spent recovery",
        )
        self.unscored()

    def both(self, claim: Record) -> None:
        self.intact()
        check(
            self.ledger.get(KEY) == claim
            and not self.lock.is_symlink()
            and self.lock.read_bytes() == frozen.canonical(claim).encode(),
            "Recovery claim mismatch",
        )

    def guard(self, claim: Record, recovery: str, human: str) -> bool:
        check(claim == claim_record(live(), recovery, human), "Live claim mismatch")
        self.both(claim)
        self.unscored()
        return True

    def reserve(self, recovery: str, human: str) -> Record:
        self.unused()
        claim = claim_record(live(), recovery, human)
        check(
            self.ledger.put(KEY, claim, skip_if_exists=True) is True, "Reservation lost"
        )
        exclusive(self.lock, frozen.canonical(claim).encode())
        self.volume.commit()
        self.volume.reload()
        self.guard(claim, recovery, human)
        return claim


def mounted(volume: modal.Volume) -> State:
    volume.hydrate()
    check(
        volume.object_id == VOLUME
        and Path("/vol").resolve(strict=True).name == VOLUME
        and ORIGINAL == REMOTE / PARENT / STUDY
        and HERE == REMOTE / PARENT / "elastic_expansion_stage2_recovery_runner"
        and freeze.ROOT == BASE,
        "Wrong mount",
    )
    ledger = modal.Dict.from_name(
        "muat-refinement-unseal-claims",
        environment_name="main",
        create_if_missing=False,
    )
    return State(cast(Ledger, ledger), volume, BASE)


def precheck(state: State, original: str, recovery: str) -> tuple[Record, Record]:
    state.volume.reload()
    manifest = verify(original, recovery)
    state.unused()
    for package in freeze.PACKAGES:
        module = import_module(Path(package).name.replace("-", "_"))
        check(
            bool(module.__file__)
            and Path(module.__file__ or "").is_relative_to(REMOTE / package / "src"),
            "Wrong package import",
        )
    authorizer = import_module("panel").authorized
    for name in (
        "panel",
        "capture",
        "arms",
        "evaluate",
        "routing",
        "fit",
        "fluency",
        "analysis_plan",
    ):
        module = import_module(name)
        check(module.__file__ == str(ORIGINAL / (name + ".py")), "Wrong module")
        if name != "panel":
            check(
                all(value is not authorizer for value in vars(module).values()),
                "Copied authorizer",
            )
    fitted = manifest["fitted"]
    check(
        len(fitted) == 36
        and set(fitted) == {p.name for p in state.root.glob("*.pt")}
        and all(
            frozen.digest(state.root / name) == digest
            for name, digest in fitted.items()
        ),
        "Fitted state changed",
    )
    count = offline.inspect_snapshots(manifest["models"])
    state.unused()
    return manifest, {
        "packages": 3,
        "fitted": len(fitted),
        "offline_snapshots": count,
        "tokenizers": count,
        "configs": count,
        "shard_inventories": count,
        "logical_names": count,
        "special_ids": count,
        "continuation_checks": 2 * count,
        "synthetic_suffixes": 1000 * count,
        "attempt1_dict": FIRST,
        "attempt1_lock": FIRST,
        "recovery_claims": 0,
        "recovery_locks": 0,
        "heldout_outputs": 0,
        "partial_outputs": 0,
        "reserved_prompts": 0,
    }


def score(state: State, original: str, recovery: str, human: str) -> str:
    authorization(human)
    manifest, _ = precheck(state, original, recovery)
    panel: Any = import_module("panel")
    capture: Any = import_module("capture")
    evaluate: Any = import_module("evaluate")
    saved = panel.authorized, capture.load, evaluate.load
    check(
        capture.load is evaluate.load
        and evaluate.generate is panel.generate
        and import_module("fluency").prose is panel.prose,
        "Unexpected frozen imports",
    )
    claim = state.reserve(recovery, human)
    try:
        panel.authorized = lambda: state.guard(claim, recovery, human)
        capture.load = evaluate.load = offline.load
        vectors = evaluate.collect("heldout", claimed=True)
    finally:
        panel.authorized, capture.load, evaluate.load = saved
    state.guard(claim, recovery, human)
    texts = frozen.exported(
        vectors, manifest["selected"], MANIFEST_SHA, original, human
    )
    files = {name: text.encode() for name, text in texts.items()}
    proof = receipt(claim, files)
    state.guard(claim, recovery, human)
    results = state.root / "results"
    sibling = state.root / "recovery"
    results.mkdir(exist_ok=True)
    sibling.mkdir(exist_ok=True)
    for name, data in files.items():
        exclusive(results / name, data)
    exclusive(sibling / RECEIPT, proof)
    state.volume.commit()
    return sha(proof)


def read_export(
    state: State, original: str, recovery: str, human: str
) -> dict[str, bytes]:
    authorization(human)
    state.volume.reload()
    manifest = verify(original, recovery)
    results = state.root / "results"
    sibling = state.root / "recovery"
    check(
        {p.name for p in results.iterdir()} == OUTPUTS
        and {p.name for p in sibling.iterdir()} == {RECEIPT},
        "Unexpected output set",
    )
    proof = (sibling / RECEIPT).read_bytes()
    claim = claim_record(json.loads(proof)["recovery"]["value"], recovery, human)
    state.both(claim)
    files = {name: (results / name).read_bytes() for name in OUTPUTS}
    check(proof == receipt(claim, files), "Changed export")
    frozen.replay(results, manifest["selected"], MANIFEST_SHA, ORIGINAL_SHA)
    return {**files, RECEIPT: proof}


def export_local(
    files: dict[str, bytes], recovery: str, human: str, expected: str | None
) -> None:
    check(set(files) == OUTPUTS | {RECEIPT}, "Wrong export set")
    proof = files[RECEIPT]
    claim = claim_record(json.loads(proof)["recovery"]["value"], recovery, human)
    check(
        (expected is None or expected == sha(proof))
        and proof == receipt(claim, {k: files[k] for k in OUTPUTS}),
        "Export changed",
    )
    empty(HERE / "results")
    check(not list(frozen.RESULTS.glob("heldout_*")), "Already exported")
    (HERE / "results").mkdir(exist_ok=True)
    for name in sorted(OUTPUTS):
        exclusive(frozen.RESULTS / name, files[name])
    exclusive(HERE / "results" / RECEIPT, proof)
