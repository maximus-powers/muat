"""Bind the study, public package sources and private volume identities."""

import hashlib
import json
from pathlib import Path

from score_frozen import BINDING, MANIFEST, SCORER, binding, encode, sha, verify

PACKAGES = (
    "03_behavioral_algebra/behavioral-algebra/src",
    "02_behavioral_fingerprinting/behavioral-fingerprinting/src",
)


def source_digest(root: Path) -> str:
    files = {str(p.relative_to(root)): sha(p) for p in sorted(root.rglob("*.py"))}
    if not files:
        raise ValueError("missing package")
    return hashlib.sha256(encode(files)).hexdigest()


def verify_packages(paths: list[Path]) -> None:
    if [source_digest(p) for p in paths] != json.loads(MANIFEST.read_bytes())[
        "packages"
    ]:
        raise ValueError("package drift")


def freeze() -> None:
    if any(Path("results").glob("heldout_*")):
        raise FileExistsError("unexpected output")
    inputs = [
        *Path(".").glob("*.py"),
        *Path(".").glob("*.json"),
        *Path(".").glob("*.md"),
        *Path("stage2_scorer").glob("*.py"),
        *Path("results").glob("*.json"),
    ]
    files = {str(p): sha(p) for p in inputs if p not in (MANIFEST, SCORER)}
    packages = [source_digest(Path("../../..") / p) for p in PACKAGES]
    MANIFEST.write_bytes(
        encode(
            {
                "files": files,
                "packages": packages,
                "state": "development frozen",
                "heldout_items": 576,
                "clusters": 48,
                "retries": 0,
            }
        )
    )
    BINDING.write_bytes(encode(binding()))
    verify()


if __name__ == "__main__":
    freeze()
