"""Run a diagnostic from JSON or reproduce the sealed Wave-0 report."""

import argparse
import json
import shutil
import sys
from collections.abc import Sequence
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import torch

from .ball_bounds import ball_bounds
from .probe_separation import probe_subsets, separation
from .resource_extrapolator import Receipt, project
from .scorecard import REFERENCES, markdown, wave0
from .simplex_continuity import gauge_witness, sample_sizes
from .transfer_and_attribution import grouped_transfer, loeo, weight_bottleneck_gap

COMMANDS = {
    "separation": separation,
    "panels": probe_subsets,
    "ball": ball_bounds,
    "witness": gauge_witness,
    "samples": sample_sizes,
    "transfer": grouped_transfer,
    "gap": weight_bottleneck_gap,
    "loeo": loeo,
    "resources": project,
}


def _diagnostic(command: str, payload: dict[str, Any]) -> dict[str, Any]:
    if command == "resources":
        payload["receipts"] = [Receipt(**r) for r in payload["receipts"]]
    result = COMMANDS[command](**payload)
    data = asdict(result) if is_dataclass(result) else result
    if command == "separation" and data["l_min"] == float("inf"):
        data["l_min"] = "inf"
    if command in REFERENCES:
        data["reference"] = REFERENCES[command]
    return data


def main(argv: Sequence[str] | None = None) -> None:
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    report = sub.add_parser("scorecard", help="verify and read the Wave-0 summaries")
    report.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[2]
    )
    report.add_argument("--output-dir", type=Path)
    for name, function in COMMANDS.items():
        command = sub.add_parser(name, help=function.__doc__)
        command.add_argument(
            "request", nargs="?", default="{}", help="JSON or - for stdin"
        )
    args = parser.parse_args(argv)
    try:
        if args.command == "scorecard":
            data = wave0(args.root)
            if args.output_dir:
                folder = args.output_dir
                state = args.root / ".local_agent_state"
                existing = next(
                    path for path in (folder, *folder.parents) if path.exists()
                )
                volumes = [existing, state if state.exists() else args.root]
                if min(shutil.disk_usage(p).free for p in volumes) < 25 * 1024**3:
                    raise ValueError("less than 25 GiB of disk space available")
                folder.mkdir(parents=True, exist_ok=True)
                path = folder / "wave0_retrospective_scorecard"
                path.with_suffix(".json").write_text(
                    json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
                )
                path.with_suffix(".md").write_text(markdown(data), encoding="utf-8")
        else:
            payload = json.loads(
                sys.stdin.read() if args.request == "-" else args.request
            )
            data = _diagnostic(args.command, payload)
        print(json.dumps(data, indent=2, allow_nan=False))
    except (OSError, TypeError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
