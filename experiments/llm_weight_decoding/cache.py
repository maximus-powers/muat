"""Input identities and completion records for expensive weight-space products."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

SOLVER_VERSION = "original_cholesky_then_symmetric_ridge_v1"


def digest(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def file_sha256(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def cache_identity(revisions, train, probe, fit, taus) -> dict[str, str]:
    """Hash ordered model revisions (anchor first), splits and complete pairs."""
    return {
        "pool_sha256": digest([revisions, train]),
        "probe_sha256": digest(list(probe.items())),
        "fit_sha256": digest(list(fit.items())),
        "dictionary_sha256": digest(["sigma_pool_1", taus]),
        "solver_version": SOLVER_VERSION,
    }


class WorkCache:
    """Trust only finished products for this exact input identity."""

    def __init__(self, root: Path, identity: dict[str, str], reuse: bool):
        self.root = root
        self.identity = identity
        self.reuse = reuse
        self.hits: list[str] = []
        self.fallbacks: dict[str, list[dict]] = {}

    def _record(self, name: str) -> Path:
        return self.root / f"{name}.manifest.json"

    def _manifest(self, paths: list[Path]) -> dict:
        sizes, hashes = {}, {}
        root = self.root.resolve()

        def check(path):
            if path.resolve() != root / path.relative_to(self.root):
                raise ValueError(f"redirected cache path {path}")

        for path in paths:
            check(path)
            files = path.rglob("*") if path.is_dir() else [path]
            for item in files:
                check(item)
                if item.is_dir():
                    continue
                key = item.relative_to(self.root).as_posix()
                sizes[key] = item.stat().st_size
                if not sizes[key]:
                    raise ValueError(f"empty cache file {item}")
                hashes[key] = file_sha256(item)
        if not hashes:
            raise ValueError("empty cache product")
        if len(paths) == 1 and paths[0].is_file():
            sha = next(iter(hashes.values()))
        else:
            sha = digest(sorted(hashes.items()))
        return {"inputs": self.identity, "bytes": sizes, "output_sha256": sha}

    def has(self, name: str, paths: list[Path]) -> bool:
        """Read-only verification. Legacy size-only manifests require a rebuild."""
        record = self._record(name)
        if record.is_symlink() or not record.is_file():
            return False
        try:
            saved = json.loads(record.read_text())
            if not isinstance(saved, dict) or saved.get("inputs") != self.identity:
                return False
            events = saved.pop("fallbacks", [])
            if saved == self._manifest(paths):
                self.fallbacks[name] = events
                return True
        except (FileNotFoundError, ValueError):
            pass
        return False

    def ready(self, name: str, paths: list[Path]) -> bool:
        if self.reuse and self.has(name, paths):
            self.hits.append(name)
            return True
        # Invalidate before writing any payload. A failed write cannot be reused.
        self._record(name).unlink(missing_ok=True)
        return False

    def finish(
        self, name: str, paths: list[Path], *, fallbacks: list[dict] | None = None
    ) -> None:
        record = self._record(name)
        tmp = record.with_suffix(".tmp")
        doc = self._manifest(paths)
        if fallbacks:
            doc["fallbacks"] = fallbacks
        tmp.write_text(json.dumps(doc, indent=2))
        tmp.replace(record)
