"""Create a content-addressed development manifest in a complete checkout."""

import hashlib
import json
from pathlib import Path

from score_frozen import (
    BINDING,
    MANIFEST,
    RESULTS,
    ROOT,
    binding,
    development,
    digest,
    dump,
    require,
)

SOURCES = {
    "behavioral_fingerprinting": "02_behavioral_fingerprinting/behavioral-fingerprinting",
    "behavioral_algebra": "03_behavioral_algebra/behavioral-algebra",
    "weight_decoding": "04_weight_decoding/weight-decoding",
    "weight_editing": "04_weight_decoding/weight-decoding",
}


def packages() -> dict[str, Path]:
    return {k: ROOT.parents[2] / v / "src" / k for k, v in SOURCES.items()}


def library_hashes(paths: dict[str, Path]) -> dict[str, str]:
    result = {}
    for name, src in paths.items():
        hashes = {str(p.relative_to(src)): digest(p) for p in src.rglob("*.py")}
        require(bool(hashes), "missing library " + name)
        result[name] = hashlib.sha256(dump(hashes).encode()).hexdigest()
    return result


def freeze() -> None:
    data = json.loads((RESULTS / "measurements.json").read_text())
    proof = json.loads((RESULTS / "durability.json").read_text())
    events = proof["events"]
    require(
        len({ev["input_id"] for ev in events}) == 4
        and events[1]["sha256"] == hashlib.sha256(proof["nonce"].encode()).hexdigest()
        and events[3]["sha256"] == "absent",
        "CPU proof failed",
    )
    (RESULTS / "development.json").write_text(dump(development(data)))
    files = [
        *ROOT.glob("*.py"),
        *ROOT.glob("stage2_scorer/*.py"),
        ROOT / "checkpoints.json",
        ROOT / "README.md",
        *(
            RESULTS / k
            for k in ("measurements.json", "development.json", "durability.json")
        ),
    ]
    MANIFEST.write_text(
        dump(
            {
                "files": {str(p.relative_to(ROOT)): digest(p) for p in files},
                "prior": data["prior"],
                "packages": library_hashes(packages()),
                "fit": 40,
                "validation": 20,
                "heldout": 0,
                "runtime": {
                    "python": "3.12",
                    "torch": "2.8.0",
                    "transformers": "4.57.6",
                    "fingerprinting": "0.6.0",
                    "algebra": "0.4.0",
                    "decoding": "0.8.0",
                },
            }
        )
    )
    BINDING.write_text(dump(binding()))


if __name__ == "__main__":
    freeze()
