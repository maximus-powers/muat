"""Inspect larger safetensors headers while retaining the same model size caps."""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest.mock import patch

from behavioral_algebra import wild_hub_ingestor as hub
from survey import group, inspect_candidate

Row = dict[str, Any]


def extend(rows: list[Row]) -> list[Row]:
    def inspect(row: Row) -> Row:
        if row["status"] != "large_header":
            return row
        result = inspect_candidate(row)
        result["initial_status"] = "large_header"
        if result["status"] == "eligible" and "base" not in result:
            raw, _, _ = hub.fetch(row, row["file"], 0, 7)
            data, _, _ = hub.fetch(
                row, row["file"], 8, int.from_bytes(raw, "little") + 7
            )
            result["parameters"] = sum(
                math.prod(v["shape"])
                for k, v in json.loads(data).items()
                if k != "__metadata__"
            )
        return result

    # The shared reader checks both Content-Range endpoints before reading bytes.
    with patch.object(hub, "LIMIT", 4_194_304), ThreadPoolExecutor(8) as pool:
        result = list(pool.map(inspect, rows))
    group(sorted(result, key=lambda x: (x["stage"], "initial_status" in x)))
    return result


if __name__ == "__main__":
    path = Path(__file__).parent / "headers.json"
    rows = json.loads(path.read_bytes())
    if len(rows) != 5000 or any(r["stage"] != 1 for r in rows):
        raise ValueError("open only")
    extended = extend(rows)
    from collections import Counter

    print(Counter(r["status"] for r in extended if "initial_status" in r))
    print(
        Counter(
            r.get("base")
            for r in extended
            if "initial_status" in r and r["status"] == "eligible"
        )
    )
    path.write_text(json.dumps(extended, sort_keys=True) + "\n")
