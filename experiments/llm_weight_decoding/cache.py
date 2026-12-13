"""Input identities and completion records for expensive weight-space products."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def digest(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def cache_identity(revisions, train, probe, fit, taus) -> dict[str, str]:
    """Hash ordered model revisions (anchor first), splits and complete pairs."""
    return {
        "pool_sha256": digest([revisions, train]),
        "probe_sha256": digest(list(probe.items())),
        "fit_sha256": digest(list(fit.items())),
        "dictionary_sha256": digest(["sigma_pool_1", taus]),
    }


class WorkCache:
    """Trust only finished products for this exact input identity."""

    def __init__(self, root: Path, identity: dict[str, str], reuse: bool):
        self.root = root
        self.identity = identity
        self.reuse = reuse
        self.hits: list[str] = []

    def _record(self, name: str) -> Path:
        return self.root / f"{name}.manifest.json"

    def _manifest(self, paths: list[Path]) -> dict:
        sizes = {}
        for path in paths:
            if path.resolve() != self.root.resolve() / path.relative_to(self.root):
                raise ValueError(f"redirected cache path {path}")
            size = path.stat().st_size
            if not size:
                raise ValueError(f"empty cache file {path}")
            sizes[str(path.relative_to(self.root))] = size
        return {"inputs": self.identity, "bytes": sizes}

    def ready(self, name: str, paths: list[Path]) -> bool:
        record = self._record(name)
        if self.reuse and record.is_file():
            try:
                saved = json.loads(record.read_text())
                if saved == self._manifest(paths):
                    self.hits.append(name)
                    return True
            except (FileNotFoundError, json.JSONDecodeError):
                pass
        # Invalidate before writing any payload. A failed write cannot be reused.
        record.unlink(missing_ok=True)
        return False

    def finish(self, name: str, paths: list[Path]) -> None:
        record = self._record(name)
        tmp = record.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._manifest(paths), indent=2))
        tmp.replace(record)
