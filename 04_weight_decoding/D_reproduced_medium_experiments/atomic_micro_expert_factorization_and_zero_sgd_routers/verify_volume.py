"""Re-read checkpoint bytes independently of export. Use one CPU task per shard."""

from __future__ import annotations

import hashlib
import sys

from controls import ROOT, inventory, locate
from metadata import check
from score_frozen import canonical, digest, read, require


def rehash(shard: int, shards: int = 16) -> int:
    if not 0 <= shard < shards:
        raise ValueError("Unknown shard")
    audit = ROOT / "recheck"
    audit.mkdir(exist_ok=True)
    n = 0
    for f in sorted((ROOT / "inventory").glob("*.json")):
        if (
            f.name.endswith(".fit.json")
            or int(hashlib.sha256(f.stem.encode()).hexdigest(), 16) % shards != shard
        ):
            continue
        path = (
            locate(0) if f.stem in ("stock", "stock_32") else ROOT / "models" / f.stem
        )
        check(path, locate(0))
        expected = read(f)["files"]
        require(expected == inventory(path), "Corrupt checkpoint " + f.stem)
        size = sum((path / k).stat().st_size for k in expected)
        (audit / f.name).write_bytes(
            canonical(dict(bytes=size, files=len(expected), inventory_sha256=digest(f)))
        )
        n += 1
    return n


if __name__ == "__main__":
    print(rehash(int(sys.argv[1])))
