"""Single-use, restartable worker custody and benchmark-first fit screening.

Use a shared ledger root on a mounted volume and one coordinator per claim.
Register workers with worker_options(). Never infer permission to spawn again
from a missing result. An intent without a call ID needs reconciliation.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Protocol, TypedDict, TypeVar
from uuid import UUID

from .detached_modal_runner import Call


class Volume(Protocol):
    def commit(self) -> None: ...
    def reload(self) -> None: ...


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


@contextmanager
def _parent(root: Path, relative: Path, *, create: bool) -> Iterator[tuple[int, str]]:
    """Only the caller-designated mount point may be a symlink."""
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ValueError("Expected a path below the volume root")
    flags = os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW
    directory = os.open(root.resolve(strict=True), flags)
    try:
        for part in relative.parts[:-1]:
            if create:
                try:
                    os.mkdir(part, dir_fd=directory)
                except FileExistsError:
                    pass
            child = os.open(part, flags, dir_fd=directory)
            os.close(directory)
            directory = child
        yield directory, relative.name
    finally:
        os.close(directory)


def _read_at(directory: int, name: str) -> bytes:
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("Expected a regular ledger file")
        return stream.read()


def publish_exclusive(root: Path, relative: Path, data: bytes) -> str:
    """Publish once. Readers must reject incomplete or unverified records."""
    expected = _sha(data)
    with _parent(root, relative, create=True) as (directory, name):
        fd = os.open(
            name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644, dir_fd=directory
        )
        try:
            rest = memoryview(data)
            while rest:
                count = os.write(fd, rest)
                if count <= 0:
                    raise OSError("Incomplete volume write")
                rest = rest[count:]
            os.fsync(fd)
        finally:
            os.close(fd)
        observed = _read_at(directory, name)
        if len(observed) != len(data) or _sha(observed) != expected:
            raise OSError("Volume read-back mismatch")
    return expected


def _read(root: Path, relative: Path) -> bytes | None:
    try:
        with _parent(root, relative, create=False) as (directory, name):
            return _read_at(directory, name)
    except FileNotFoundError:
        return None


def _digest(value: str) -> str:
    if not re.fullmatch("[a-f0-9]{64}", value):
        raise ValueError("Expected a SHA-256 digest")
    return value


@dataclass(frozen=True)
class Binding:
    claim_key: str
    freeze_manifest_sha256: str
    scorer_binding_sha256: str

    def __post_init__(self) -> None:
        if not self.claim_key.strip():
            raise ValueError("Missing claim key")
        _digest(self.freeze_manifest_sha256)
        _digest(self.scorer_binding_sha256)


@dataclass(frozen=True)
class Authorization:
    """Load the approved token digest and binding from a trusted registry."""

    scope: str
    token_sha256: str
    binding: Binding

    def validate(self, token: str, scope: str, binding: Binding) -> str:
        parts = token.split(":")
        if (
            len(parts) != 3
            or parts[0] != "human"
            or not scope.strip()
            or parts[2] != scope
            or scope != self.scope
            or binding != self.binding
            or _sha(token.encode()) != _digest(self.token_sha256)
        ):
            raise ValueError("Unauthorized token, study or binding")
        identifier = UUID(parts[1])
        if identifier.version != 4 or str(identifier) != parts[1]:
            raise ValueError("Expected a canonical UUIDv4")
        return _sha(identifier.bytes)


class WorkerOptions(TypedDict):
    retries: int
    nonpreemptible: bool


def worker_options() -> WorkerOptions:
    """Pass as keyword arguments when decorating each Modal worker."""
    return {"retries": 0, "nonpreemptible": True}


Result = TypeVar("Result")


@dataclass(frozen=True)
class CoordinatorLedger:
    root: Path
    volume: Volume

    def _bind(self, path: Path, payload: bytes) -> None:
        try:
            publish_exclusive(self.root, path, payload)
        except FileExistsError:
            if _read(self.root, path) != payload:
                raise ValueError(
                    "Spent token, changed plan or distinct execution"
                ) from None
        self.volume.commit()

    def coordinate(
        self,
        *,
        claim_sha256: str,
        execution_id: str,
        scope: str,
        binding: Binding,
        token: str,
        approval: Authorization,
        workers: tuple[str, ...],
        spawn: Callable[[str], Call[Result]],
        from_id: Callable[[str], Call[Result]],
    ) -> tuple[Result, ...]:
        """Supply Modal FunctionCall.from_id and deterministic serialized worker inputs.

        Reentry with the same immutable record resumes the original calls.
        Commit each intent before dispatch and each ID before any wait. If a
        coordinator dies inside spawn, the unresolved intent blocks a retry.
        """
        if (
            not execution_id.strip()
            or not workers
            or len(set(workers)) != len(workers)
            or any(not name.strip() for name in workers)
        ):
            raise ValueError("Expected an execution and unique worker inputs")
        spent = approval.validate(token, scope, binding)
        claim = Path("claims") / _digest(claim_sha256)
        record = _json(
            {
                "claim": claim_sha256,
                "execution": execution_id,
                "approval": asdict(approval),
                "workers": workers,
                "options": worker_options(),
            }
        )
        self.volume.reload()
        self._bind(Path("tokens") / spent, record)
        self._bind(Path("bindings") / _sha(binding.claim_key.encode()), record)
        self._bind(claim / "plan.json", record)
        plan_hash = _sha(record)
        handles: list[Call[Result]] = []
        ids: set[str] = set()

        def register(call_id: str) -> None:
            if not re.fullmatch(r"fc-[A-Za-z0-9_-]+", call_id) or call_id in ids:
                raise ValueError("Invalid or duplicate function call")
            ids.add(call_id)

        for index, worker in enumerate(workers):
            path = claim / f"{index}.json"
            existing = _read(self.root, path)
            if existing is None:
                try:
                    publish_exclusive(
                        self.root, claim / f"{index}.intent", _json(worker)
                    )
                except FileExistsError:
                    raise RuntimeError(
                        "Unresolved dispatch intent, refusing to respawn"
                    ) from None
                self.volume.commit()
                handle = spawn(worker)
                call_id = handle.object_id
                register(call_id)
                receipt = _json([plan_hash, index, call_id])
                publish_exclusive(self.root, path, receipt)
                self.volume.commit()
            else:
                plan, position, call_id = json.loads(existing)
                if (
                    plan != plan_hash
                    or position != index
                    or not isinstance(call_id, str)
                ):
                    raise ValueError("Call does not match worker plan")
                register(call_id)
                handle = from_id(call_id)
                if handle.object_id != call_id:
                    raise ValueError("Reattached a different function call")
            handles.append(handle)
        return tuple(handle.get() for handle in handles)


PILLARS = (
    "math_proofs",
    "algorithmic_code",
    "logical_deduction",
    "verifiable_constraints",
)


def screen_fit_corpus(
    benchmarks: Mapping[str, Sequence[str]],
    candidates: Mapping[str, Sequence[str]],
    *,
    min_panel: int = 64,
    tau_decontam: float = 0.5,
) -> dict[str, tuple[str, ...]]:
    """Keep whole benchmark banks intact before any split, dropping fit conflicts.

    Use the same fingerprinting screen for probe candidates. Its default
    cosine is lexical. No evaluation labels or model scores enter selection.
    """
    from behavioral_fingerprinting.decontamination import (
        hashed_lexical_projection,
        scan_overlap,
    )

    if (
        set(candidates) != set(PILLARS)
        or not benchmarks
        or min_panel < 64
        or any(
            isinstance(bank, str) or len(set(bank)) < min_panel
            for bank in benchmarks.values()
        )
    ):
        raise ValueError("Expected four pillars and sufficiently large unsplit banks")
    # Cache projections for the duration of this screen only. For a clean
    # batch, a single comparison suffices. Bisect only overlapping batches.
    embed = lru_cache(maxsize=sum(map(len, benchmarks.values())) + 128)(
        hashed_lexical_projection
    )

    def screen(rows: tuple[str, ...]) -> Iterator[str]:
        if not rows:
            return
        if scan_overlap(benchmarks, {"fit": rows}, tau_decontam, embed=embed).passed:
            yield from rows
        elif len(rows) > 1:
            mid = len(rows) // 2
            yield from screen(rows[:mid])
            yield from screen(rows[mid:])

    clean: dict[str, tuple[str, ...]] = {}
    for pillar in PILLARS:
        prompts = candidates[pillar]
        if isinstance(prompts, str):
            raise TypeError("Expected a sequence of prompts")
        unique = tuple(dict.fromkeys(prompts))
        clean[pillar] = tuple(
            text
            for i in range(0, len(unique), 64)
            for text in screen(unique[i : i + 64])
        )
        if not clean[pillar]:
            raise ValueError(f"No clean prompts for {pillar}")
    return clean
