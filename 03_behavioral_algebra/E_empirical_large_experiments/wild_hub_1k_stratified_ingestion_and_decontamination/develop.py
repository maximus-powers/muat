"""Open cohort only. No volume or claim access."""

from __future__ import annotations

import json
import sys
import time
from typing import Any

import modal
from runtime import APP, ROOT, mounted
from weight_decoding.detached_modal_runner import run_detached


@APP.function(
    image=mounted(),
    gpu="L4",
    memory=16384,
    timeout=2400,
    retries=0,
    max_containers=1,
    serialized=True,
    include_source=False,
    single_use_containers=True,
)
def development(pilot: bool) -> dict[str, Any]:
    from collection import collect
    from measure import ROOT as directory

    rows = json.loads((directory / "results/headers.json").read_text())["rows"]
    return dict(
        collect([r for r in rows if r["stage"] == 1], 771341, pilot),
        fc_id=modal.current_function_call_id(),
    )


if __name__ == "__main__":
    pilot = "--pilot" in sys.argv
    with modal.enable_output():
        start = time.monotonic()
        result: dict[str, Any] = run_detached(
            APP,
            development,
            ROOT.parents[2]
            / ".local_agent_state"
            / ROOT.name
            / ("pilot.json" if pilot else "open.json"),
            pilot,
        )
        result["dispatch_seconds"] = time.monotonic() - start
        (ROOT / "results" / ("pilot.json" if pilot else "open.json")).write_text(
            json.dumps(result, allow_nan=False) + "\n"
        )
