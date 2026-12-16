"""Cache raw Project Gutenberg texts before constructing any questions."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

STATE = Path("/vol/refinement_state/cross_architecture_manifold_transfer")
BOOKS = (
    11,
    84,
    1342,
    1661,
    2701,
    98,
    1400,
    1260,
    76,
    345,
    2600,
    174,
    120,
    161,
    158,
    768,
)


def cache() -> None:
    folder = STATE / "books"
    folder.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for n in BOOKS:
        path = folder / str(n)
        if not path.exists():
            with urlopen(
                f"https://www.gutenberg.org/cache/epub/{n}/pg{n}.txt", timeout=60
            ) as r:
                raw = r.read()
            if b"START OF THE PROJECT GUTENBERG" not in raw:
                raise ValueError(n)
            path.write_bytes(raw)
        hashes[n] = hashlib.sha256(path.read_bytes()).hexdigest()
    data = json.dumps(hashes, indent=2) + "\n"
    dest = Path("books.json")
    if dest.exists() and dest.read_text() != data:
        raise ValueError("Source drift")
    dest.write_text(data)


if __name__ == "__main__":
    cache()
