"""Replay the emitted JSON bundle with the Python standard library alone."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from pathlib import Path
from typing import Any


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(payload: Any) -> Any:
    return json.loads(json.dumps(payload, allow_nan=False))


def write(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(canonical(payload), sort_keys=True, indent=2, allow_nan=False) + "\n"
    )


def paired(groups: list[list[int]], seed: int) -> int:
    """Lower 5% empirical quantile on integer paired sums, stratified by task."""
    if not groups or any(
        not g or any(type(i) is not int or abs(i) > 1 for i in g) for g in groups
    ):
        raise ValueError("Invalid paired differences")
    rng = random.Random(seed)
    draws = [sum(sum(rng.choices(g, k=len(g))) for g in groups) for _ in range(10000)]
    return sorted(draws)[499]


def summarize(
    records: dict[str, Any], cfg: dict[str, Any], count: int
) -> dict[str, Any]:
    if (
        set(records) != set(cfg["arms"])
        or len({r["panel"] for r in records.values()}) != 1
    ):
        raise ValueError("Mismatched arms or evaluation panels")
    summary: dict[str, Any] = {}
    baseline = records["1.5B"]
    for arm, r in records.items():
        scores = r["scores"]
        if (
            set(scores) != set(cfg["tasks"])
            or any(
                not isinstance(g, list)
                or len(g) != count
                or any(type(x) is not int or x not in (0, 1) for x in g)
                for g in scores.values()
            )
            or not isinstance(r["repeated"], list)
            or len(r["repeated"]) != 4
            or any(type(x) is not int or not 0 <= x <= 252 for x in r["repeated"])
            or type(r["ppl"]) not in (int, float)
            or not 0 < r["ppl"] < math.inf
            or type(r["params"]) is not int
            or r["params"] < 1
            or not re.fullmatch("[a-f0-9]{64}", r["panel"])
        ):
            raise ValueError("Invalid measurements")
        total = sum(map(sum, scores.values()))
        drift = sum(r["repeated"]) - sum(baseline["repeated"])
        ratio = r["ppl"] / baseline["ppl"]
        summary[arm] = {
            "params": r["params"],
            "correct": total,
            "score": total / (count * len(scores)),
            "ppl_ratio": ratio,
            "drift_pp": 100 * drift / 1012,
            "guards": ratio <= 1.010 and 100 * drift <= 1012,
        }
    candidate = records["sequence"]
    ref = records["3B"]
    differences = [
        [
            a - b
            for a, b in zip(candidate["scores"][name], ref["scores"][name], strict=True)
        ]
        for name in sorted(cfg["tasks"])
    ]
    lower = paired(differences, cfg["seed"])
    displacement = (
        lower > 0
        and summary["sequence"]["guards"]
        and 3 * candidate["params"] <= 2 * ref["params"] <= 5 * candidate["params"]
    )
    return {"table": summary, "lower_sum": lower, "displacement": displacement}


CONFIRMATION = "confirmation.json"


def valid_claim(claim: dict[str, str], binding: str) -> bool:
    return (
        set(claim) == {"binding", "authorization", "owner"}
        and re.fullmatch("[0-9a-f]{64}", binding) is not None
        and claim["binding"] == binding
        and claim["authorization"] == "confirm:" + binding
        and re.fullmatch(r"in-[A-Za-z0-9]+(?::[0-9]+-[0-9]+)?", claim["owner"])
        is not None
    )


def encoded(data: Any) -> bytes:
    return json.dumps(
        data, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()


def receipt(payload: dict[str, Any]) -> dict[str, Any]:
    return {**payload, "receipt_sha256": hashlib.sha256(encoded(payload)).hexdigest()}


def held_out(
    data: dict[str, Any], binding: str, manifest: dict[str, Any]
) -> dict[str, Any]:
    data = data.copy()
    checksum = data.pop("receipt_sha256")
    if (
        set(data) != {"claim", "records", "overlap", "summary"}
        or checksum != receipt(data)["receipt_sha256"]
        or not valid_claim(data["claim"], binding)
    ):
        raise ValueError("Invalid confirmation receipt or claim")
    cfg = manifest["config"]
    overlap = data["overlap"]
    if set(overlap) != set(cfg["tasks"]) | {"prose"}:
        raise ValueError("Incomplete overlap screen")
    for report in overlap.values():
        expected = {
            "exact_overlap_count": 0,
            "ngram_overlap_count": 0,
            "ast_overlap_count": 0,
            "tau_decontam": 0.5,
            "max_sim": report["max_sim"],
        }
        if (
            encoded(report) != encoded(expected)
            or type(report["max_sim"]) not in (int, float)
            or not 0 <= report["max_sim"] < 0.5
        ):
            raise ValueError("Failed overlap screen")
    records = data["records"]
    for arm, row in records.items():
        if (
            set(row)
            != {"panel", "params", "scores", "ppl", "repeated", "rollout_digest"}
            or row["params"] != manifest["summary"]["table"][arm]["params"]
            or row["panel"] == manifest["open_digest"]
            or not re.fullmatch("[0-9a-f]{64}", row["rollout_digest"])
        ):
            raise ValueError("Invalid held-out measurement")
    result = summarize(records, cfg, cfg["confirmation_count"])
    if encoded(result) != encoded(data["summary"]):
        raise ValueError("Held-out score drift")
    return result


def unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def replay(root: Path, *, announce: bool = False) -> dict[str, Any]:
    try:
        result, confirmed = _replay(root)
    except (KeyError, TypeError, AttributeError, OSError, ArithmeticError) as exc:
        raise ValueError("Malformed replay bundle") from exc
    if announce:
        print(
            "Held-out replay verified."
            if confirmed
            else "Development freeze verified. Stage 2 remains sealed."
        )
    return result


def _replay(root: Path) -> tuple[dict[str, Any], bool]:
    binding_path = root / "scorer_binding.json"
    binding = json.loads(binding_path.read_text(), object_pairs_hook=unique_keys)
    if (
        set(binding) != {"study", "packages", "manifest", "config"}
        or not binding["packages"]
        or any(
            not re.fullmatch("[0-9a-f]{64}", digest)
            for digest in [
                binding["config"],
                *binding["study"].values(),
                *binding["packages"].values(),
            ]
        )
    ):
        raise ValueError("Invalid source binding")
    if sha(root / "dev_freeze_manifest.json") != binding["manifest"]:
        raise ValueError("Manifest mismatch")
    manifest = json.loads((root / "dev_freeze_manifest.json").read_text())
    if (
        sha(root / "validation.json") != manifest["validation"]
        or sha(root / "score_frozen.py") != binding["study"]["score_frozen.py"]
    ):
        raise ValueError("Replay inputs changed")
    records = json.loads((root / "validation.json").read_text())
    cfg = manifest["config"]
    if any(row["panel"] != manifest["open_digest"] for row in records.values()):
        raise ValueError("Panel drift")
    result = summarize(records, cfg, cfg["open_count"])
    if encoded(result) != encoded(manifest["summary"]):
        raise ValueError("Score drift")
    path = root / "results" / CONFIRMATION
    if path.is_symlink():
        raise ValueError("Linked confirmation receipt")
    if not path.exists():
        return result, False
    data = json.loads(path.read_text(), object_pairs_hook=unique_keys)
    return held_out(data, sha(binding_path), manifest), True


if __name__ == "__main__":
    replay(Path(__file__).resolve().parent, announce=True)
