"""Package only verified sources for CPU work. Never stage code on a study Volume."""

from __future__ import annotations

import json
from pathlib import Path

import modal

from freeze import sources
from score_frozen import require, verified
from stage2_recovery.records import BINDING, FOLDER, FROZEN, STUDY, SUMS, Plan

REMOTE = "/review"
MOUNTS = Path("/__modal/volumes")


def mount(path: Path, volume: modal.Volume) -> Path:
    root = path.resolve(strict=True)
    if path.is_symlink():
        expected = MOUNTS / volume.hydrate().object_id
        require(path.readlink() == expected == root, "Unexpected Volume target")
    else:
        require(root == path and root.is_mount(), "Expected a mounted Volume")
    require(root.is_dir(), "Invalid Volume")
    return root


def cpu_image(plan: Plan) -> modal.Image:
    repo = STUDY.parents[2]
    manifest = json.loads(verified(STUDY, "dev_freeze_manifest.json"))
    require(sources(repo) == manifest["packages"], "Workspace changed")
    bound = json.loads(verified(STUDY, FOLDER + "/" + BINDING))
    files = [
        *manifest["files"],
        *FROZEN,
        *(FOLDER + "/" + n for n in (*bound["files"], BINDING, SUMS)),
    ]
    packages = manifest["packages"]
    trees = sorted({n.split("/src/")[0] + "/src" for n in packages})
    roots = {tree: f"/locked/{i}" for i, tree in enumerate(trees)}
    image = modal.Image.debian_slim(python_version="3.13").env(
        {
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": ":".join([REMOTE, *roots.values()]),
        }
    )

    def include(folder: Path, target: str, names: list[str]) -> None:
        nonlocal image
        allow = {path for name in names for path in (Path(name), *Path(name).parents)}
        image = image.add_local_dir(
            folder, target, ignore=lambda path: path not in allow
        )

    include(plan.study, REMOTE, files)
    for tree, target in roots.items():
        include(
            repo / tree,
            target,
            [n.removeprefix(tree + "/") for n in packages if n.startswith(tree + "/")],
        )
    return image


def check(plan: Plan) -> None:
    """Metadata only. No referee mount, no worker definitions and no result access."""
    from stage2_recovery.records import VOLUME

    volume = modal.Volume.from_name(VOLUME)
    app = modal.App("muat-study45-recovery-preflight")

    @app.function(
        image=cpu_image(plan),
        gpu=None,
        volumes={"/cache": volume.read_only()},
        retries=0,
        serialized=True,
        include_source=False,
        timeout=900,
    )
    def read(pin: str) -> str:
        from pathlib import Path

        from stage2_recovery.history import preflight
        from stage2_recovery.records import STUDY, Plan

        return preflight(mount(Path("/cache"), volume), Plan.load(STUDY, pin))

    with app.run():
        print(read.remote(plan.pin))
