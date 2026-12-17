"""Write once on mounted Volumes. Leave any interrupted write for audit."""

from __future__ import annotations

import os
from hashlib import sha256
from pathlib import Path

from pilot.custody import sha


def write_new(path: Path, body: bytes) -> None:
    expected = sha256(body).hexdigest()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        pending = memoryview(body)
        while pending:
            written = os.write(fd, pending)
            if written <= 0:
                raise OSError("Incomplete exclusive write")
            pending = pending[written:]
        os.fsync(fd)
    finally:
        os.close(fd)
    if (
        path.is_symlink()
        or not path.is_file()
        or path.stat().st_size != len(body)
        or sha(path) != expected
    ):
        raise ValueError(f"Publication verification failed for {path}")
