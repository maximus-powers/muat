"""Spawn detached Modal work and preserve the call ID before waiting."""

from __future__ import annotations

import json
import os
from contextlib import AbstractContextManager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Protocol, TypeVar

Result_co = TypeVar("Result_co", covariant=True)


class App(Protocol):
    def run(self, *, detach: bool) -> AbstractContextManager[object]: ...


class Call(Protocol[Result_co]):
    @property
    def object_id(self) -> str: ...
    def get(self) -> Result_co: ...


class Function(Protocol[Result_co]):
    def spawn(self, *args: Any, **kwargs: Any) -> Call[Result_co]: ...


def _persist(path: Path, call_id: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as file:
        tmp = Path(file.name)
        try:
            json.dump({"fc_id": call_id}, file)
            file.flush()
            os.fsync(file.fileno())
            file.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def run_detached(
    app: App, fn: Function[Result_co], handle_path: Path, *args: Any, **kwargs: Any
) -> Result_co:
    """Use a distinct persistent handle path for each concurrent job."""
    with app.run(detach=True):
        fc = fn.spawn(*args, **kwargs)
        _persist(handle_path, fc.object_id)
        return fc.get()


def reattach_function_call(fc_id: str) -> Any:
    import modal

    return modal.FunctionCall.from_id(fc_id).get()
