"""Single-use production evaluation. Run as a module from the study root."""

import argparse
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from analysis import bootstrap
from circuits import response, teacher, transform
from decoder import accumulate, coupled, truncations
from matrix import Hypernet, Row, errors, hypernet, measure, panel, training
from protocol import BINDING, LOCK, OUTPUT, digest, save, verify
from run_study import aggregate, write


def authorize(reference: str, expected: str, actual: str) -> None:
    if (
        not re.fullmatch(r"human:[A-Za-z0-9._-]+", reference)
        or not re.fullmatch(r"[a-f0-9]{64}", expected)
        or expected != actual
    ):
        raise ValueError("Independent authorization and reviewed binding required")


def claim(path: Path, receipt: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(receipt, f, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def replay(rows: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    if [row["index"] for row in rows] != list(range(32)):
        raise ValueError("Expected the complete ordered paired cohort")
    return {
        "A": bootstrap(
            [v["optimal"] - (v["low_probes"] + v["low_rank"]) / 2 for v in rows]
        ),
        "B": bootstrap([v["behavior"] - v["raw"] for v in rows]),
    }


def components(
    index: int, seed: int, n: int, arms: dict[str, list[list[float]]], net: Hypernet
) -> dict[str, float]:
    model = teacher(seed)
    q = panel(model, seed + 200, n)
    combined = transform(model, "combined", seed + 300)
    if not float((response(combined, q.x) - q.y).abs().max()) < 1e-11:
        raise ArithmeticError("Combined gauge mismatch")
    row: dict[str, float] = {"index": index}
    for name in ("optimal", "low_probes", "low_rank"):
        ((p, r, weight),) = arms[name]
        if weight != 1:
            raise ValueError("Expected one allocation per arm")
        stats = next(accumulate(model, seed + 100, (int(p),)))
        w = coupled(stats, int(r))
        row[name], row[name + "_kl"] = errors(q, w)
        if name == "optimal":
            alt = next(accumulate(combined, seed + 100, (int(p),)))
            behavior = coupled(alt, int(r))
            if not float((q.z @ (w - behavior)).abs().max()) < 1e-11:
                raise ArithmeticError("Combined decoder mismatch")
            raw = truncations(net.predict(combined), (int(r),))[int(r)]
            row["behavior"], row["behavior_kl"] = errors(q, behavior)
            row["raw"], row["raw_kl"] = errors(q, raw)
    return row


def score(reference: str, expected: str) -> None:
    authorize(reference, expected, digest(BINDING))
    manifest = verify()
    receipt = {
        "authorization": reference,
        "binding": expected,
        "time": datetime.now(timezone.utc).isoformat(),
    }
    claim(LOCK, receipt)
    claim(OUTPUT / "unseal_start_receipt.json", receipt)
    net = hypernet(training())
    pairs = []
    observations: list[Row] = []
    for i in range(32):
        seed = 5000 + i
        pairs.append(components(i, seed, 4096, manifest["arms"], net))
        save(OUTPUT / "paired_components.json", pairs)
        observations.extend(measure(seed, i, 4096, net))
    write(OUTPUT / "matrix.csv", observations)
    write(OUTPUT / "summary.csv", aggregate(observations, 32))
    save(OUTPUT / "contrasts.json", replay(pairs))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--human-authorization-ref", required=True)
    parser.add_argument("--binding-sha256", required=True)
    args = parser.parse_args()
    score(args.human_authorization_ref, args.binding_sha256)


if __name__ == "__main__":
    main()
