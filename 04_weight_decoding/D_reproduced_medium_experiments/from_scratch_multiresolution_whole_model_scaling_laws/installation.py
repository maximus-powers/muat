"""Check installed Python and task files against wheel installation records."""

from __future__ import annotations

import base64
import hashlib
import json
import sys
from importlib.metadata import distribution
from pathlib import Path

from metrics import IMAGES, PINS, canonical, sha


def verify_installation(package: str) -> dict[str, str | int]:
    dist = distribution(package)
    if dist.version != PINS[package] or not dist.files:
        raise ValueError("Unexpected installation")
    hashes = {}
    for f in dist.files:
        if str(f).endswith(".pyc") or f.name == "RECORD" or f.hash is None:
            continue
        raw = Path(str(f.locate())).read_bytes()
        digest = hashlib.new(f.hash.mode, raw).digest()
        if base64.urlsafe_b64encode(digest).rstrip(b"=").decode() != f.hash.value:
            raise ValueError(f"Wheel mismatch at {f}")
        hashes[str(f)] = sha(raw)
    module = Path(str(dist.locate_file(package)))
    missing = [
        str(f)
        for f in module.rglob("*")
        if f.suffix in {".py", ".yaml", ".yml"}
        and str(f.relative_to(module.parent)) not in hashes
    ]
    if missing or not hashes or not module.is_dir():
        raise ValueError(f"Unrecorded source or task files {missing[:3]}")
    result: dict[str, str | int] = dict(
        package=package,
        version=dist.version,
        image=IMAGES[package],
        verified_files=len(hashes),
        installed_sha256=sha(canonical(hashes)),
        packages=sha(Path("/opt/study/packages.txt").read_bytes()),
    )
    return result


if __name__ == "__main__":
    package = sys.argv[1]
    result = verify_installation(package)
    print(result)
    (Path("/out") / f"{package}.installation.json").write_text(
        json.dumps(result, sort_keys=True)
    )
