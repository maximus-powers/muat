import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TREE = "79db59a07beff276af8b1518980652489125d0e19e6c3aca7114282422823941"
COMMIT = "b84624f44dfe8fc6cd9e41df916c44124a0c46dc"


def verify(root=ROOT):
    raw = (root / "manifest.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != TREE:
        raise ValueError("Manifest mismatch")
    files = json.loads(raw)
    if len(files) != 141 or "LICENSE" not in files:
        raise ValueError("Incomplete source tree")
    for name, digest in files.items():
        path = root / name
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Modified upstream file {name}")
    origin = (root / "UPSTREAM_ORIGIN.md").read_text()
    for item in (TREE, COMMIT, "https://github.com/jianghoucheng/AlphaEdit", "MIT"):
        if item not in origin or (root / "muat.patch").read_bytes():
            raise ValueError("Invalid provenance")
    return TREE
