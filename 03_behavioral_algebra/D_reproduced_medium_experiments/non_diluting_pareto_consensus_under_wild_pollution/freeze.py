"""Open development driver, never generates a reserved seed."""

import argparse
from pathlib import Path

from atlas import benchmark
from inference import report, summarize
from population import OPEN
from score_frozen import (
    BINDING,
    MANIFEST,
    POLICY,
    RESULT,
    ROOT,
    SCORER,
    STAGE,
    binding,
    encode,
    read,
    sha,
    sums,
)
from study import run

OPEN_ROOT = Path("/vol/refinement_state") / ROOT.name / "open"
LIBRARY = ROOT.parents[1] / "behavioral-algebra" / "src" / "behavioral_algebra"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--atlas-trace", type=Path, help="Reuse a saved open timing trace"
    )
    args = parser.parse_args()
    data = {k: run(OPEN, k) for k in "AB"}
    data["C"] = (
        read(args.atlas_trace) if args.atlas_trace else benchmark(34017, OPEN_ROOT)
    )
    summary = summarize(data)
    (RESULT / "validation_paired_vectors.json").write_bytes(encode(data))
    (RESULT / "validation_summary.json").write_bytes(encode(summary))
    (RESULT / "validation_report.md").write_text(report(summary, "Open validation"))
    paths = [
        *ROOT.glob("*.py"),
        ROOT / "README.md",
        ROOT / "mypy.ini",
        RESULT / "durability.json",
        *RESULT.glob("validation_*"),
    ]
    arrays = {
        f + ".npy": sha(OPEN_ROOT / (f + ".npy"))
        for f in ("atlas", "queries", "lineage")
    }
    manifest = {
        "policy": POLICY,
        "open_seed": OPEN,
        "atlas_seed": 34017,
        "arrays": arrays,
        "library": sha(LIBRARY / "lcb_routing.py"),
        "selected": {k: data[k]["routes"] for k in "AB"},
        "files": {str(p.relative_to(ROOT)): sha(p) for p in paths},
    }
    MANIFEST.write_bytes(encode(manifest))
    (ROOT / "SHA256SUMS").write_text(sums(paths + [MANIFEST], ROOT))
    BINDING.write_bytes(encode(binding()))
    (STAGE / "SHA256SUMS_STAGE2").write_text(sums([BINDING, SCORER], STAGE))


if __name__ == "__main__":
    main()
