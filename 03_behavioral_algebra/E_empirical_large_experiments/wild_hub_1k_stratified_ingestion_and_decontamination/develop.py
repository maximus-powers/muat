"""Open cohort only. No volume or claim access."""

from __future__ import annotations

import json
import sys
import time
from typing import Any

import modal
from runtime import APP, ROOT, mounted


@APP.function(
    image=mounted(),
    gpu="L4",
    memory=16384,
    timeout=2400,
    retries=0,
    serialized=True,
    include_source=False,
    single_use_containers=True,
)
def development(pilot: bool) -> dict[str, Any]:
    from measure import ROOT as directory
    from measure import collect

    rows = json.loads((directory / "results/headers.json").read_text())["rows"]
    return collect([r for r in rows if r["stage"] == 1], 43491, pilot)


if __name__ == "__main__":
    pilot = "--pilot" in sys.argv
    with modal.enable_output(), APP.run():
        start = time.monotonic()
        result = development.remote(pilot)
        result["dispatch_seconds"] = time.monotonic() - start
        (ROOT / "results" / ("pilot.json" if pilot else "open.json")).write_text(
            json.dumps(result, allow_nan=False) + "\n"
        )
