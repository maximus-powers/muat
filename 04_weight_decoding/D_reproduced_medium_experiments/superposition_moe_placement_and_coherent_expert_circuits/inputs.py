"""Validate the entire fixed plan once before making any custody publication."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from assets import CACHE, RECEIVERS, SUITES, checkpoint
from harness import records
from integrity import inventory, require_native
from pools import PLUS, digest, encode
from score_frozen import read, require, sha, verify_panel_ids

Record = dict[str, Any]


def panels(bank: Record) -> Record:
    """Commit to the ordered rows and upstream task keys without disclosing the draw."""
    from transformers import AutoTokenizer

    result: Record = {}
    for name in SUITES:
        ids = bank["indices"][name]
        rows = records(name, ids)
        result[name] = {"indices_sha256": digest(encode(ids))}
        if name in PLUS:
            keys = [row["task_id"] for row in rows]
            if len(set(keys)) != 64:
                raise ValueError("Invalid code inventory")
            result[name]["keys_sha256"] = digest(encode(keys))
    for role in ("reserved_chat", "reserved_prose"):
        if len(bank[role]) != 64 or len(set(bank[role])) != 64:
            raise ValueError("Invalid retention panel")
    counts = set()
    for model in RECEIVERS:
        tokenizer = AutoTokenizer.from_pretrained(
            checkpoint(model), trust_remote_code=False
        )
        counts.add(
            sum(
                len(tokenizer.encode(x, add_special_tokens=False)) - 1
                for x in bank["reserved_prose"]
            )
        )
    (tokens,) = counts
    result["retention"] = {"prose_tokens": tokens}
    return result


def verify_inputs(study: Path, cache: Path, dev: Record) -> None:
    if dev["scope"] == "synthetic":
        require(
            read(study / "inputs.json") == {"workers": dev["workers"]},
            "Synthetic input drift",
        )
        return
    require(cache == CACHE.resolve(strict=True), "Wrong input mount")
    bank = read(cache / "reserved.json")
    require(digest(encode(bank)) == dev["reserved_sha256"], "Reservation changed")
    for key, expected in read(study / "evidence/public.json").items():
        require(
            sha((cache / "public" / key).read_bytes()) == expected,
            "Benchmark input changed",
        )
    require(set(bank["indices"]) == set(SUITES), "Wrong benchmark suite")
    screen = read(study / "screen.json")
    diagnostic = read(study / "validation.json")
    for suite, ids in bank["indices"].items():
        verify_panel_ids(ids, dev["panels"][suite])
        require(
            max(ids) < screen["pool_counts"][suite]
            and set(ids).isdisjoint(
                screen["open_indices"][suite] + diagnostic.get(suite, [])
            ),
            "Invalid benchmark split",
        )
    require(panels(bank) == dev["panels"], "Unexpected worker inputs")
    specs = read(study / "evidence/checkpoints.json")
    sources = read(study / "evidence/sources.json")

    def check(name: str) -> None:
        if name in RECEIVERS:
            model, expected = checkpoint(name), sources[name]
        else:
            spec = specs[name]
            model, expected = cache / "matrix" / name, spec["files"]
            require_native(checkpoint(spec["plan"]["receiver"]), model)
        actual = inventory(model)
        actual.pop("inventory.json", None)
        require(actual == expected, f"Checkpoint changed: {name}")

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(check, (*RECEIVERS, *specs)))
