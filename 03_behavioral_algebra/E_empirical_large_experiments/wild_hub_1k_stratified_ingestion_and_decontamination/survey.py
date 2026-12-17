"""Metadata and bounded headers only for both cohorts."""

import json
import time
from collections import Counter
from pathlib import Path

from behavioral_algebra.wild_hub_ingestor import WildHubStreamingIngestor

ROOT = Path(__file__).parent
if __name__ == "__main__":
    start = time.process_time()
    rows = json.loads((ROOT / "roster.json").read_text())
    result = WildHubStreamingIngestor().survey(rows)
    for stage in (1, 2):
        print(stage, Counter(r["status"] for r in result if r["stage"] == stage))
    (ROOT / "results/headers.json").write_text(
        json.dumps(
            {"cpu_seconds": time.process_time() - start, "rows": result}, sort_keys=True
        )
        + "\n"
    )
