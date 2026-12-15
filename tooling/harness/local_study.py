"""Bound local study writes and bind each completed condition to its inputs."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import urllib.request
from pathlib import Path
from typing import Any

PROTOCOL = "62e35d470365c0cc2440002e9b16f1786914521298123327299177e30f92d0bb"
MIB = 2**20
CAP = 3584 * MIB
FLOOR = 13824 * MIB


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def file_hash(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def state_dir() -> Path:
    state = Path(os.environ["MUAT_STATE"]).resolve()
    if (
        file_hash(state / "protocol.md") != PROTOCOL
        or os.environ.get("MUAT_PROTOCOL_SHA256") != PROTOCOL
    ):
        raise RuntimeError("Reviewed protocol required")
    lock = state / "mac_preflagship.lock"
    fd = int(os.environ["MUAT_LOCK_FD"])
    if not os.path.samestat(lock.stat(), os.fstat(fd)):
        raise RuntimeError("Expected the supervisor's lock")
    return state


def allocated(path: Path) -> int:
    return sum(
        p.lstat().st_blocks * 512 for p in (path, *path.rglob("*")) if p.exists()
    )


def admit(increment: int) -> dict[str, int]:
    state = state_dir()
    repo = state.parents[1]
    delta = allocated(state.parent) + max(
        0, allocated(repo / ".git") - int(os.environ["MUAT_GIT_BASELINE"])
    )
    delta += sum(allocated(Path(path)) for path in json.loads(os.environ["MUAT_EXTRA"]))
    if list((repo / ".git" / "worktrees").glob("*/gitdir")):
        raise RuntimeError("Unaccounted secondary checkout")
    free = shutil.disk_usage(repo).free
    if increment < 0 or delta + increment > CAP or free - increment < FLOOR:
        raise OSError(f"Storage reservation refused at {delta=} {increment=} {free=}")
    return {"baseline_bytes": delta, "additional_bytes": increment, "free_bytes": free}


def atomic_json(path: Path, value: Any) -> str:
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    tmp = path.with_suffix(".json.tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tmp.open("wb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)
    return hashlib.sha256(raw).hexdigest()


def fetch(
    url: str, path: Path, size: int, checksum: str, *, git_blob: bool = False
) -> None:
    """Stream a pinned file once. Verify the declared length and content before use."""
    if (
        not url.startswith("https://huggingface.co/")
        or not 0 < size <= 11 * 2**30 // 10
    ):
        raise ValueError("Unsupported source or size")
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(path.suffix + ".part")
    hasher = (
        hashlib.sha1(f"blob {size}\0".encode(), usedforsecurity=False)
        if git_blob
        else hashlib.sha256()
    )
    admit(size + 16 * MIB)
    total = 0
    try:
        with (
            urllib.request.urlopen(url, timeout=45) as response,
            tmp.open("xb") as dest,
        ):
            while data := response.read(MIB):
                total += len(data)
                if total > size:
                    raise ValueError("Oversized response")
                if (
                    total % (16 * MIB) == 0
                    and shutil.disk_usage(path.parent).free < FLOOR + size - total + MIB
                ):
                    raise OSError("Disk floor")
                hasher.update(data)
                dest.write(data)
        if total != size or hasher.hexdigest() != checksum:
            raise ValueError("Source digest or length mismatch")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
