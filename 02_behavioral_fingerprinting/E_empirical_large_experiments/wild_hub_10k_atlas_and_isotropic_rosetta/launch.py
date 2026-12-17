"""Preflight and export are read-only. Only score requests the one-shot claim."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

import runtime
from barrier import authorization, input_id
from score_frozen import EXPORT_FILES, replay, verify
from weight_decoding.detached_modal_runner import run_detached


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "score", "export"):
        command = commands.add_parser(name, allow_abbrev=False)
        command.add_argument("--binding", required=True)
        if name == "score":
            command.add_argument("--authorization", required=True, type=authorization)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, *, directory: Path | None = None) -> None:
    args = parse_args(argv)
    root = directory or Path(__file__).resolve().parent
    bound = verify(root)
    if args.binding != bound:
        raise ValueError("binding")
    app, preflight, score, download = runtime.build(root)
    handles = root.parents[2] / ".local_agent_state" / root.name / bound
    if args.command == "export":
        target = root / "heldout"
        if target.exists():
            raise FileExistsError(target)
        files: dict[str, bytes] = run_detached(
            app, download, handles / "export.json", bound
        )
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            folder = Path(tmp)
            for name in EXPORT_FILES:
                (folder / name).write_bytes(files[name])
            replay(root, folder, bound)
            folder.rename(target)
        print(target)
        return
    dry: dict[str, Any] = run_detached(
        app, preflight, handles / "preflight.json", bound
    )
    input_id(dry["input"])
    if (
        dry["binding"] != bound
        or dry["modal"] != "1.7.0"
        or any(dry[k] != 0 for k in ("claims", "locks", "outputs"))
    ):
        raise ValueError("preflight")
    print(json.dumps(dry, sort_keys=True))
    if args.command == "score":
        commitment = run_detached(
            app, score, handles / "score.json", args.authorization, bound
        )
        print("claim_commitment_sha256", commitment, flush=True)
        with (root / "heldout_commitment.sha256").open("x") as anchor:
            print(commitment, file=anchor)
