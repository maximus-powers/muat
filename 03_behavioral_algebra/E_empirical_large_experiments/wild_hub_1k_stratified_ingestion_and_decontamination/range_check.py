"""Disambiguate an oversized JSON file from inconsistent transport metadata."""

from __future__ import annotations

from typing import Any

import requests
from behavioral_algebra.wild_hub_ingestor import fetch


def resolve(row: dict[str, Any]) -> dict[str, Any]:
    if row["status"] != "inconsistent_range":
        return row
    file = row["file"]
    if not file.endswith(".json"):
        if not row.get("layout"):
            return row
        file = "adapter_config.json" if file.startswith("adapter_") else "config.json"
    try:
        # One byte is enough. The reader checks the exact Content-Range and length.
        _, size, _ = fetch(row, file, 0, 0)
    except (ValueError, OSError, requests.RequestException):
        return row
    if size <= 65536:
        return row
    return dict(
        row,
        status="oversized_json",
        metadata_bytes=size,
        metadata_file=file,
        read=row["read"] + 1,
    )


if __name__ == "__main__":
    import json
    import sys
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    path = Path(sys.argv[1])
    payload = json.loads(path.read_bytes())
    rows = payload["rows"] if isinstance(payload, dict) else payload
    if any(r["stage"] != 1 for r in rows):
        raise ValueError("open only")
    with ThreadPoolExecutor(8) as pool:
        rows[:] = list(pool.map(resolve, rows))
    print(
        sum(r["status"] == "oversized_json" for r in rows),
        sum(r["status"] == "inconsistent_range" for r in rows),
    )
    path.write_text(json.dumps(payload, sort_keys=True) + "\n")
