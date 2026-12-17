"""Screen each donor independently for each task family."""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

Row = dict[str, Any]


def template_status(native: bool) -> str:
    if type(native) is not bool:
        raise ValueError("template evidence")
    return "native_chat_template" if native else "missing_chat_template_raw_fallback"


def verify_template(row: Row) -> None:
    if "chat_template" not in row or row.get("chat_template_status") != template_status(
        row["chat_template"]
    ):
        raise ValueError("template provenance")


def eligibility(rows: list[Row]) -> Row:
    from behavioral_fingerprinting.decontamination import (
        per_benchmark_mink_eligibility_matrix,
    )

    tokens = {r["repo"]: r["canaries"] for r in rows if "fingerprint" in r}
    if len(tokens) != sum("fingerprint" in r for r in rows):
        raise ValueError("duplicate donor")
    matrix = per_benchmark_mink_eligibility_matrix(tokens, k=20.0, gap_threshold=2.0)
    return {
        name: {suite: asdict(cell) for suite, cell in columns.items()}
        for name, columns in matrix.items()
    }


def verify_matrix(rows: list[Row], matrix: Row, screening: Row) -> None:
    """Independently reconstruct every decision without site packages."""

    def tail(values: list[float]) -> float:
        if not values or any(not math.isfinite(v) or v > 0 for v in values):
            raise ValueError("invalid token likelihood")
        k = max(1, len(values) // 5)
        return math.fsum(sorted(values)[:k]) / k

    if screening["claims"] != 0 or not matrix:
        raise ValueError("screening")
    if screening.get("ngrams") != {
        "word": {str(n): 0 for n in range(8, 14)},
        "subword": {str(n): 0 for n in range(10, 14)},
    }:
        raise ValueError("n-gram screen")
    for channel in ("projection", "semantic"):
        control = screening[channel]
        if not control["max_sim"] < control["tau_decontam"] == 0.5 or any(
            control[k]
            for k in (
                "ngram_overlap_count",
                "ast_overlap_count",
                "verbatim50_overlap_count",
                "exact_overlap_count",
            )
        ):
            raise ValueError("overlap")
    observed = {r["repo"]: r for r in rows if "fingerprint" in r}
    if observed.keys() != matrix.keys():
        raise ValueError("eligibility coverage")
    for name, row in observed.items():
        verify_template(row)
        pairs = row["canaries"]
        if (
            len(pairs) != 13
            or pairs.keys() != matrix[name].keys()
            or len(row["fingerprint"]) != 256
        ):
            raise ValueError("incomplete profile")
        for suite, (canonical, twin) in pairs.items():
            gap = tail(canonical) - tail(twin)
            if matrix[name][suite] != {"gap": gap, "eligible": gap <= 2.0}:
                raise ValueError("eligibility mismatch")


def save_matrix(root: Path) -> None:
    folder = root / "results"
    rows = json.loads((folder / "open.json").read_bytes())["rows"]
    (folder / "eligibility.json").write_text(
        json.dumps(
            eligibility(rows), sort_keys=True, allow_nan=False, separators=(",", ":")
        )
        + "\n"
    )


if __name__ == "__main__":
    import sys

    save_matrix(Path(sys.argv[1]))
