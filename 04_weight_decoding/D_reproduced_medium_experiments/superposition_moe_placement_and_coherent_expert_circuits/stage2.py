"""Explicit registration, synthetic replay and independently approved execution."""

from __future__ import annotations

import argparse
import os
import sys

import modal

from integrity import workspace
from remote import preflight, register
from score_frozen import LOCK, ROOT, require, verify
from smoke import smoke
from stage1 import runtime


def sources(image: modal.Image) -> modal.Image:
    repo = ROOT.parents[2]
    require(workspace(repo) == LOCK, "Workspace drift")
    paths = sorted(repo.glob("0*/[a-z]*-*/src"))
    targets = [f"/packages/{p.parent.name}" for p in paths]
    image = image.env({"PYTHONPATH": ":".join(["/study", *targets])})
    for src, target in zip(paths, targets, strict=True):
        image = image.add_local_dir(src, target, ignore=["**/__pycache__/**"])
    return image.add_local_dir(
        ROOT,
        "/study",
        ignore=[
            "**/__pycache__/**",
            ".*/**",
            "heldout.*",
            "tests/**",
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("preflight")
    actions.add_parser("smoke")
    launch = actions.add_parser("launch")
    for flag in ("cache", "spool", "audit", "execution"):
        launch.add_argument("--" + flag, required=True)
    args = parser.parse_args()
    require(sys.version_info[:2] == (3, 12), "Use Python 3.12")
    if args.action == "smoke":
        cpu = modal.Image.debian_slim(python_version="3.12").pip_install(
            "numpy", "modal==1.7.0"
        )
        print(*smoke(sources(cpu)), sep="\n")
        return
    image = sources(runtime("3.12"))
    if args.action == "preflight":
        print(preflight(image))
        return
    dev, _, _ = verify(ROOT)
    require(dev["status"] == "frozen", "Incomplete freeze")
    require(len({args.cache, args.spool, args.audit}) == 3, "Use separate volumes")
    token = os.environ["MUAT_CIRCUIT_TOKEN"]
    app = modal.App("muat-circuit-confirmation", include_source=False)
    leader = register(
        app,
        image,
        modal.Volume.from_name(args.cache),
        modal.Volume.from_name(args.spool),
        modal.Volume.from_name(args.audit),
    )
    with app.run(detach=True):
        call = leader.spawn(token, args.execution)
        print(app.app_id, call.object_id, flush=True)
        print(call.get())


if __name__ == "__main__":
    main()
