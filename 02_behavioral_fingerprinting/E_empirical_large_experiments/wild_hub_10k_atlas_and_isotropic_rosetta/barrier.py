"""Validate open commitments before the one-shot persistence barrier."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any


def input_id(value: str | None) -> str:
    if not value or not re.fullmatch(r"in-[A-Za-z0-9]+(?::[0-9]+-[0-9]+)?", value):
        raise ValueError("input ID")
    return value


def authorization(auth: str) -> str:
    if not re.fullmatch(
        r"human:[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}", auth
    ) or not auth.removeprefix("human:").replace("-", "").strip("0"):
        raise ValueError("authorization")
    return auth


def validate_claim(claim: dict[str, str], bound: str) -> dict[str, str]:
    if (
        set(claim) != {"binding", "authorization", "owner", "call_id"}
        or claim["binding"] != bound
        or not re.fullmatch("[a-f0-9]{64}", bound)
    ):
        raise ValueError("claim binding")
    input_id(claim["owner"])
    authorization(claim["authorization"])
    if not re.fullmatch(r"fc-[A-Za-z0-9]+", claim["call_id"]):
        raise ValueError("call ID")
    return claim


def reserve(
    state: Path,
    claims: Any,
    volume: Any,
    key: str,
    auth: str,
    owner: str,
    bound: str,
    verify: Callable[[], str],
    call_id: str,
) -> dict[str, str]:
    from weight_decoding.gauss_seidel_multisweep_contract import (
        verify_persisted_volume_lock_after_reload,
    )

    if verify() != bound or not re.fullmatch("[a-f0-9]{64}", bound):
        raise ValueError("binding")
    claim = validate_claim(
        {"binding": bound, "authorization": auth, "owner": owner, "call_id": call_id},
        bound,
    )
    volume.reload()
    if state.exists() or not claims.put(key, claim.copy(), skip_if_exists=True):
        raise RuntimeError("spent")
    state.mkdir(parents=True, exist_ok=False)
    lock = state / "lock.json"
    with lock.open("x") as out:
        out.write(json.dumps(claim, sort_keys=True, separators=(",", ":")) + "\n")
    volume.commit()
    verify_persisted_volume_lock_after_reload(volume, lock, claim, bound, owner)
    if claims[key] != claim or verify() != bound or claim["authorization"] != auth:
        raise RuntimeError("claim drift")
    return claim
