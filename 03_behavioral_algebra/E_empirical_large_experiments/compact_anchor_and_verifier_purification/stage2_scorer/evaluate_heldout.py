"""One authorized release per freeze. The claim persists on failure."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def authorize(approval: str | None, expected: str) -> None:
    if not approval or approval != expected:
        raise PermissionError(
            "Explicit release approval and exact manifest digest required"
        )


def main() -> None:
    import torch

    from analysis_run import scores, table
    from capture import stream
    from contrasts import bootstrap
    from problems import rows, verify
    from resources import CLAIM, STATE, digest, write
    from score_frozen import MANIFEST, preflight

    parser = argparse.ArgumentParser()
    parser.add_argument("--approved-manifest")
    args = parser.parse_args()
    preflight()
    if args.approved_manifest is None:
        print("Development freeze verified. Stage 2 remains sealed.")
        return
    authorize(args.approved_manifest, digest(MANIFEST))
    CLAIM.parent.mkdir(exist_ok=True, parents=True)
    with CLAIM.open("x") as f:
        f.write(args.approved_manifest + "\n")
        f.flush()
        os.fsync(f.fileno())
    torch.set_num_threads(4)
    items = rows("heldout")
    if len(items) != 256 or len({p.orbit for p in items}) != 64:
        raise ValueError("Unexpected test size")
    stream(items, final=True)
    out, native = scores(items, final=True)
    y = torch.tensor([verify(p) for p in items])
    result = {
        "metrics": table(out, y),
        "native": native,
        "contrasts": bootstrap(out, y),
        "manifest": args.approved_manifest,
    }
    write(STATE / "final/report.json", result)


if __name__ == "__main__":
    main()
