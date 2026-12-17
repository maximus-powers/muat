"""Standard-library replay of reserved retention measurements."""

from __future__ import annotations

import hashlib
import math
from typing import Any

Row = dict[str, Any]
# Both frozen Qwen generation configurations specify these stop IDs.
STOP_IDS = [151643, 151645]
CAP = 1536


def passage_id(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def summarize(rollouts: list[Row], passages: list[Row]) -> Row:
    rates = []
    completed = 0
    for rollout in rollouts:
        tokens = rollout["token_ids"]
        if (
            not isinstance(tokens, list)
            or not 0 < len(tokens) <= CAP
            or any(type(t) is not int or t < 0 for t in tokens)
            or any(t in STOP_IDS for t in tokens[:-1])
        ):
            raise ValueError("Invalid continuation")
        if tokens[-1] in STOP_IDS:
            completed += 1
            tokens = tokens[:-1]
        elif len(tokens) != CAP:
            raise ValueError("Short continuation without EOS")
        grams = [tuple(tokens[i : i + 4]) for i in range(len(tokens) - 3)]
        rates.append((len(grams) - len(set(grams))) / len(grams) if grams else 0.0)
    if len(rates) != 64 or not passages:
        raise ValueError("Incomplete retention evidence")
    for row in passages:
        nll, n = row["nll_sum"], row["token_count"]
        if (
            type(n) is not int
            or n <= 0
            or type(nll) not in (int, float)
            or not math.isfinite(nll)
            or nll < 0
            or not math.isfinite(row["ppl"])
            or row["ppl"] < 1
            or not math.isclose(
                math.log(row["ppl"]), nll / n, abs_tol=1e-12, rel_tol=1e-12
            )
        ):
            raise ValueError("Invalid passage likelihood")
    return {
        "count": len(rates),
        "eos_count": completed,
        "eos_rate": completed / len(rates),
        "repetition_rate": math.fsum(rates) / len(rates),
        "ppl": math.exp(
            math.fsum(r["nll_sum"] for r in passages)
            / sum(r["token_count"] for r in passages)
        ),
    }


def validate_retention(row: Row, ids: list[int], prose: list[str]) -> None:
    if (
        row.get("stop_ids") != STOP_IDS
        or [r["prompt_id"] for r in row.get("rollouts", [])] != ids
        or [r["sha256"] for r in row.get("passages", [])]
        != [passage_id(s) for s in prose]
    ):
        raise ValueError("Wrong retention panel")
    expected = summarize(row["rollouts"], row["passages"])
    for k, v in expected.items():
        if type(row.get(k)) is not type(v) or not math.isclose(
            row[k], v, rel_tol=1e-12
        ):
            raise ValueError("Inconsistent retention summary")
