"""Generate open artifacts from saved vectors and the live volume audit."""

import hashlib
import json
from pathlib import Path

from score_frozen import (
    BINDING,
    MANIFEST,
    RESULTS,
    binding,
    derive,
    encode,
    hashes,
    sums,
    verify,
)


def packages(root: Path) -> dict[str, str]:
    from workers import PACKAGES

    result = {}
    for name in PACKAGES:
        tree = root / name
        files = sorted(
            p
            for p in tree.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
        )
        if tree / "__init__.py" not in files:
            raise ValueError(name)
        evidence = {
            str(p.relative_to(tree)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files
        }
        result[name] = hashlib.sha256(encode(evidence).encode()).hexdigest()
    return result


def freeze() -> None:
    if any(RESULTS.glob("heldout_*")):
        raise FileExistsError("scored")
    stats, files = derive("validation", None)
    for name, content in files.items():
        (RESULTS / name).write_text(content)
    pending = RESULTS / "checkpoints.json"
    if pending.exists():
        records = json.loads(pending.read_text())
        pending.unlink()
    else:
        records = json.loads(MANIFEST.read_text())["checkpoints"]
    checks = json.loads((RESULTS / "durability.json").read_text())
    manifest = {
        "stage": "development",
        "selected": stats["selected"],
        "checkpoints": records,
        "packages": checks["packages"],
        "sources": hashes(),
        "fit_sizes": [16, 64, 256, 512],
        "validation": 32,
        "confirmation": 64,
        "training_seeds": [90001, 90544],
        "draws": 10000,
        "one_sided_tail": 0.01,
        "rollout_bytes": 64,
        "worker_calls": {
            "teachers": "fc-01MA0K01JRRRQBK2RZ9D2ATP4V",
            "fit_and_validation": "fc-01MA0KDHXVN7128K66Q0K4T7PP",
        },
    }
    MANIFEST.write_text(encode(manifest))
    BINDING.write_text(encode(binding()))
    for path, text in sums().items():
        path.write_text(text)
    verify()


if __name__ == "__main__":
    freeze()
