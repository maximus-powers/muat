"""One authorized release per freeze. The claim persists on failure."""

from __future__ import annotations

import argparse
import json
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
    from safetensors.torch import load_file, save_file

    from analysis_run import predictions, scores, table
    from capture import stream
    from contrasts import bootstrap
    from problems import rows
    from resources import CLAIM, STATE, digest, write
    from score_frozen import MANIFEST, check_integrity, preflight, require_controls

    parser = argparse.ArgumentParser()
    parser.add_argument("--approved-manifest")
    parser.add_argument("--reference-key", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    root = STATE / "final"
    saved = root / "predictions.safetensors"
    if args.approved_manifest is None:
        preflight()
        print("Development freeze verified. Stage 2 remains sealed.")
        return
    authorize(args.approved_manifest, digest(MANIFEST))
    if args.reference_key is None:
        preflight()
        CLAIM.parent.mkdir(exist_ok=True, parents=True)
        with CLAIM.open("x") as f:
            f.write(args.approved_manifest + "\n")
            f.flush()
            os.fsync(f.fileno())
        items = rows("heldout")
        if len(items) != 256 or len({p.orbit for p in items}) != 64:
            raise ValueError("Unexpected test size")
        stream(items, final=True)
        out, _ = scores(items, final=True)
        require_controls(set(out))
        save_file({k: v.contiguous().clone() for k, v in out.items()}, saved)
        write(
            root / "questions.json",
            {str(p.orbit): p.prompt for p in items if p.form == 0},
        )
        write(
            root / "receipt.json",
            {"manifest": args.approved_manifest, "predictions": digest(saved)},
        )
        return
    # The separate reference step can neither render prompts nor run inference.
    check_integrity()
    if CLAIM.read_text().strip() != args.approved_manifest or json.loads(
        (root / "receipt.json").read_text()
    ) != {"manifest": args.approved_manifest, "predictions": digest(saved)}:
        raise ValueError("Invalid prediction receipt")
    out = load_file(saved)
    require_controls(set(out))
    native = json.loads((STATE / "native.json").read_text())
    from references import release_labels

    y = release_labels(args.reference_key)
    result = {
        "reference_sha256": digest(args.reference_key),
        "predictions": {k: predictions(z) for k, z in out.items()},
        "metrics": table(out, y),
        "native": native,
        "contrasts": bootstrap(out, y),
        "manifest": args.approved_manifest,
    }
    with (root / "report.json").open("x") as report:
        json.dump(result, report, indent=2, sort_keys=True, allow_nan=False)


if __name__ == "__main__":
    main()
