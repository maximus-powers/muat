"""Inspect only pinned open metadata and bounded headers."""

import json
import time
from collections import Counter
from pathlib import Path

from behavioral_algebra.wild_hub_ingestor import WildHubStreamingIngestor
from range_check import resolve

ROOT = Path(__file__).parent
if __name__ == "__main__":
    start = time.process_time()
    rows = json.loads((ROOT / "roster.json").read_text())
    result = WildHubStreamingIngestor().survey([r for r in rows if r["stage"] == 1])
    result = [resolve(row) for row in result]
    for row in result:
        if row["status"] == "mirror":
            row["clone_alias_of"] = row["source"]
        row["parent_eligible"] = not any(
            t in row["repo"].lower() for t in ("nf4", "4bit", "4-bit", "int4")
        )
    for stage in (1,):
        print(stage, Counter(r["status"] for r in result if r["stage"] == stage))
    (ROOT / "results/headers.json").write_text(
        json.dumps(
            {"cpu_seconds": time.process_time() - start, "rows": result}, sort_keys=True
        )
        + "\n"
    )
