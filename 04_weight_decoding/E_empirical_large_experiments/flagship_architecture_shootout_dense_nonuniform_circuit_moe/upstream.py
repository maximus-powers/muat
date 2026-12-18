"""Launch native evaluators from the active interpreter's installation."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def bin_dir() -> Path:
    executable = Path(sys.executable)
    # uv symlinks python to the base interpreter, outside the virtual environment.
    if sys.prefix != sys.base_prefix:
        return executable.parent.resolve()
    return executable.resolve().parent


def environment() -> dict[str, str]:
    directory = str(bin_dir())
    return {
        **os.environ,
        "PATH": os.pathsep.join([directory, os.environ.get("PATH", "")]),
    }


def evaluator(name: str) -> str:
    path = bin_dir() / name
    if not path.is_file() or not os.access(path, os.X_OK):
        raise FileNotFoundError(path)
    return str(path)
