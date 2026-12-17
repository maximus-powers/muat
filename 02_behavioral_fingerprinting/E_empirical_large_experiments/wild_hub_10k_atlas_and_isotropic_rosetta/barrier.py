"""Validate open commitments before the one-shot persistence barrier."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any


def input_id(value: str | None) -> str:
    if not value or not re.fullmatch(r"in-[A-Za-z0-9]+(?::[0-9]+-[0-9]+)?", value):
        raise ValueError("input ID")
    return value


AUTHORIZED_HUMAN_TOKEN_SHA256 = (
    "a5474fbe8a1cc9f2479d922c38b902bfebdd14847f7018c90243fbcc83473f1e"
)


def validate_token_format(value: str) -> None:
    if not re.fullmatch(
        r"^human:[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$",
        value,
    ):
        raise ValueError("human authorization required")


def authorization(value: str) -> str:
    validate_token_format(value)
    if hashlib.sha256(value.encode()).hexdigest() != AUTHORIZED_HUMAN_TOKEN_SHA256:
        raise ValueError("human authorization required")
    return value


def validate_claim(claim: dict[str, str], bound: str) -> dict[str, str]:
    if (
        set(claim) != {"binding", "authorization", "owner", "call_id"}
        or claim["binding"] != bound
        or not re.fullmatch("[a-f0-9]{64}", bound)
    ):
        raise ValueError("claim binding")
    input_id(claim["owner"])
    validate_token_format(claim["authorization"])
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
    authorization(auth)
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
