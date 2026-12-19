"""Trusted coordinator alone can write. Every interruption consumes its claim."""

from __future__ import annotations

import hmac
import os
from pathlib import Path
from typing import Any, Protocol

from metrics import Row, canonical, need, parse, sha
from score_frozen import SCOPE as SCOPE

TOKEN = "human:88988207-ed6b-428e-923a-8d3985c20ef1:" + SCOPE + "_v2"
STEPS = (
    "claim.json",
    "reservation.json",
    "run.json",
    "outputs.json",
    "commitment.json",
)


class Volume(Protocol):
    def reload(self) -> None: ...
    def commit(self) -> None: ...


def state(root: Path) -> str:
    names = {item.name for item in root.iterdir()}
    flags = [int(name in names) for name in STEPS]
    need(flags == sorted(flags, reverse=True), "invalid custody order")
    need(
        names
        <= set(STEPS)
        | ({"records"} if flags[2] else set())
        | ({"heldout.json.gz", "heldout.sha256"} if flags[3] else set()),
        "unknown custody material",
    )
    need(not any(p.is_symlink() for p in root.iterdir()), "custody alias")
    return "/".join(map(str, flags))


def authenticate(token: str, pin: Row, audit: Path) -> Row:
    need(
        hmac.compare_digest(token.encode(), TOKEN.encode()) and pin["scope"] == SCOPE,
        "human authorization",
    )
    file = audit / "referee.json"
    need(file.is_file() and not file.is_symlink(), "independent referee missing")
    decision = parse(file.read_bytes())
    need(
        decision == dict(binding=pin, status="independent-pass", scope=SCOPE),
        "independent decision",
    )
    return decision


def write_once(root: Path, name: str, raw: bytes) -> None:
    target = root / name
    need(
        target.parent in (root, root / "records")
        and not Path(name).is_absolute()
        and ".." not in Path(name).parts,
        "unsafe destination",
    )
    if target.parent != root:
        need(not target.parent.is_symlink(), "linked records")
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    need(target.read_bytes() == raw, "write verification")


def advance(root: Path, volume: Volume, step: int, body: Row) -> None:
    need(
        state(root) == "/".join(map(str, [1] * step + [0] * (5 - step))),
        "prior custody",
    )
    raw = canonical(body)
    write_once(root, STEPS[step], raw)
    volume.commit()
    volume.reload()
    need((root / STEPS[step]).read_bytes() == raw, "committed record")


def acquire(
    root: Path,
    volume: Volume,
    registry: Any,
    token: str,
    pin: Row,
    audit: Path,
    execution: str,
) -> Row:
    decision = authenticate(token, pin, audit)
    need(execution.startswith("in-"), "execution identity")
    volume.reload()
    need(state(root) == "0/0/0/0/0", "spent")
    rec = dict(binding=pin, execution=execution, referee=decision)
    # Atomic across independent app launches. The volume is the permanent ledger.
    need(
        registry.put(SCOPE, sha(canonical(rec)), skip_if_exists=True),
        "already reserved",
    )
    volume.reload()
    need(not any(root.iterdir()), "production changed")
    advance(root, volume, 0, rec)
    advance(root, volume, 1, dict(**rec, authorization_sha256=sha(token.encode())))
    return rec
