"""Preflight and export are read-only. Only score requests the one-shot claim."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import runtime
from barrier import authorization, input_id
from score_frozen import EXPORT_FILES, replay, verify


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "score", "export"):
        command = commands.add_parser(name, allow_abbrev=False)
        command.add_argument("--binding", required=True)
        if name == "score":
            command.add_argument("--authorization", required=True, type=authorization)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    root = Path(__file__).resolve().parent
    bound = verify(root)
    if args.binding != bound:
        raise ValueError("binding")
    app, preflight, score, download = runtime.build(root)
    with app.run():
        if args.command == "export":
            target = root / "heldout"
            if target.exists():
                raise FileExistsError(target)
            files = download.remote(bound)
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                folder = Path(tmp)
                for name in EXPORT_FILES:
                    (folder / name).write_bytes(files[name])
                replay(root, folder, bound)
                folder.rename(target)
            print(target)
            return
        dry = preflight.remote(bound)
        input_id(dry["input"])
        if (
            dry["binding"] != bound
            or dry["modal"] != "1.7.0"
            or any(dry[k] != 0 for k in ("claims", "locks", "outputs"))
        ):
            raise ValueError("preflight")
        print(json.dumps(dry, sort_keys=True))
        if args.command == "score":
            print("claim_commitment_sha256", score.remote(args.authorization, bound))


if __name__ == "__main__":
    main()
