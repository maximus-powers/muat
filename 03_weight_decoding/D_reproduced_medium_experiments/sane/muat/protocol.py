"""Frozen full-weight comparisons and per-arm receipts."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

FUNCTIONAL_ARMS = (
    "SANE",
    "MUAT-Functional",
    "MUAT-RealProbes",
    "Functional-Only",
    "Task-Shuffled",
    "Constant-Code",
    "Train-Fold Mean",
)


def settings(name: str) -> dict:
    if name not in ("cnn", "resnet"):
        raise ValueError("Functional decoding requires a full seed zoo")
    relative = Path("03_weight_decoding/weight-decoding/configs")
    configs = next(
        root / relative
        for root in Path(__file__).resolve().parents
        if (root / relative).is_dir()
    )
    return json.loads((configs / f"sane_v02_functional_{name}.json").read_text())


def atomic_json(destination: Path, record: dict) -> None:
    """Replace a receipt only after serializing a complete finite record."""
    payload = json.dumps(record, indent=2, allow_nan=False, ensure_ascii=False)
    stream = NamedTemporaryFile(
        mode="w", dir=destination.parent, delete=False, encoding="utf-8"
    )
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(payload + "\n")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
