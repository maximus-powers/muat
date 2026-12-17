"""One-use reservation. Any interruption after CAS spends the claim."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from runtime import KEY, Record, canonical
from score_frozen import authorization, identity, require


def owns(
    store: Any, lock: Path, claim: Record, live: Record, binding: str, human: str
) -> None:
    identity(live)
    authorization(human)
    expected = {
        **live,
        "key": KEY,
        "owner": live["input"],
        "binding": binding,
        "authorization": human,
    }
    require(
        claim == expected
        and store.get(KEY) == expected
        and lock.read_bytes() == canonical(expected).encode(),
        "Reservation mismatch",
    )
    require(
        store.get(KEY + ":approval") == {"binding": binding, "authorization": human},
        "Missing approval",
    )


def reserve(
    vol: Any, store: Any, lock: Path, live: Record, binding: str, human: str
) -> Record:
    identity(live)
    authorization(human)
    require(
        store.get(KEY + ":approval") == {"binding": binding, "authorization": human},
        "Missing approval",
    )
    claim = {
        **live,
        "key": KEY,
        "owner": live["input"],
        "binding": binding,
        "authorization": human,
    }
    require(store.put(KEY, claim, skip_if_exists=True), "Spent claim")
    with lock.open("x") as f:
        f.write(canonical(claim))
    vol.commit()
    vol.reload()
    owns(store, lock, claim, live, binding, human)
    return claim
