"""Record historical image inputs in a subprocess with no installed site packages."""

import json
import os
import runpy
import sys
from functools import partial
from importlib.machinery import ModuleSpec
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

# Counts include separate images that stage the same directory.
EXPECTED = {
    "yoneda_atlas": 3,
    "sane": 7,
    "alphaedit": 7,
    "llm_weight_decoding": 3,
    "yoneda_decode": 2,
    "yoneda_graft": 2,
}


def inspect_app(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    modal = MagicMock()
    modal.__spec__ = ModuleSpec("modal", loader=None)
    modal.is_local.return_value = True
    image: MagicMock = modal.Image.debian_slim.return_value
    for method in (
        "pip_install",
        "uv_pip_install",
        "apt_install",
        "run_commands",
        "env",
    ):
        getattr(image, method).return_value = image

    def record(
        kind: str, local: str | Path, remote_path: str, **kwargs: Any
    ) -> MagicMock:
        source = Path(os.path.abspath(local))
        root = Path.cwd()
        if not source.resolve().is_relative_to(root):
            raise ValueError(f"{path}: mount outside workspace: {source}")
        if kind == "file":
            valid = source.is_file() and source.stat().st_size > 0
        else:
            valid = source.is_dir() and any(
                f.is_file()
                and f.stat().st_size > 0
                and not any(
                    f.relative_to(source).match(pattern)
                    for pattern in kwargs.get("ignore", ())
                )
                for f in source.rglob("*")
            )
        if not valid:
            raise ValueError(f"{path}: missing or empty {kind}: {source}")
        rows.append(
            {
                "app": str(path),
                "kind": kind,
                "source": str(source.relative_to(root)),
                "remote_path": str(remote_path),
            }
        )
        return image

    image.add_local_dir.side_effect = partial(record, "directory")
    image.add_local_file.side_effect = partial(record, "file")
    with patch.dict(sys.modules, {"modal": modal}):
        runpy.run_path(str(path.resolve()))
    if not rows:
        raise ValueError(f"No local mounts recorded for {path}")
    return rows


def main() -> None:
    apps = sorted(Path(".").glob("0[2345]_*/**/modal_app.py"))
    mounts = []
    counts = {}
    for app in apps:
        rows = inspect_app(app)
        counts[app.parent.name] = len(rows)
        mounts.extend(rows)
    for name, count in EXPECTED.items():
        if counts.get(name, 0) < count:
            raise ValueError(
                f"Incomplete local mounts for {name}, expected at least {count}"
            )
    print(json.dumps(mounts))


if __name__ == "__main__":
    main()
