"""Screen, pilot, validate and freeze with no held-out scoring path."""

import json
import sys
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "schedule_and_chunking_matrix"

from .analysis import summarize
from .experiments import factorial
from .protocol import (
    BASIS,
    MANIFEST,
    RESULTS,
    STATE,
    hash_file,
    sealed,
    source_hashes,
    validation_text,
    write,
)
from .splits import CFG, Record, dictionary, digest, lineage, panels, subject


def main() -> None:
    sealed()
    if MANIFEST.exists():
        raise FileExistsError("Preserve the freeze")
    if (
        version("behavioral-refinement") != CFG["package"]
        or torch.cuda.get_device_name() != "NVIDIA L4"
    ):
        raise RuntimeError("Unexpected package or hardware")
    torch.set_num_threads(1)
    torch.manual_seed(CFG["seed"])
    torch.use_deterministic_algorithms(True)
    STATE.mkdir(exist_ok=True, parents=True)
    RESULTS.mkdir(exist_ok=True)
    p, split = panels()
    seeds = [
        lineage(key, r, i)
        for key, n in CFG["per_regime"].items()
        for r in "AB"
        for i in range(n)
    ]
    if (
        len(set(seeds)) != 128
        or min(
            b - a for a, b in zip(sorted(seeds)[:-1], sorted(seeds)[1:], strict=True)
        )
        < 1000
    ):
        raise ValueError("Lineage namespaces overlap")
    train = [
        subject("train", r, i, p["X_screen_and_pretrain"])
        for r in "AB"
        for i in range(32)
    ]
    basis = dictionary(train, p["X_fit"])
    BASIS.write_bytes(basis.contiguous().numpy().tobytes())
    stream = torch.cuda.Stream()  # type: ignore[no-untyped-call]
    costs: dict[tuple[str, str, str], Record] = {}
    pilot = []
    for i in (0, 16, 32):
        pilot.extend(factorial(train[i], p, basis, stream, costs, True))
    write(
        RESULTS / "pilot.json",
        [
            {
                k: r[k]
                for k in (
                    "subject",
                    "schedule",
                    "chunking",
                    "fit_mse",
                    "zero_delta",
                    "synthesis_ms",
                    "inference_us",
                )
            }
            for r in pilot
        ],
    )
    print("Pilot rows", len(pilot), flush=True)
    val = [
        subject("val", r, i, p["X_screen_and_pretrain"])
        for r in "AB"
        for i in range(16)
    ]
    screens = {s.key: s.screens for s in train + val}
    write(RESULTS / "screens.json", screens)
    rows = []
    with (RESULTS / "validation.jsonl").open("w") as file:
        for s in val:
            values = factorial(s, p, basis, stream, costs)
            rows.extend(values)
            for row in values:
                print(
                    json.dumps(
                        row, sort_keys=True, allow_nan=False, separators=(",", ":")
                    ),
                    file=file,
                )
            file.flush()
            print(s.key, len(rows), flush=True)
    report = summarize(rows)
    (RESULTS / "validation.md").write_text(validation_text(report))
    write(RESULTS / "compatibility_matrix.json", report.pop("cells"))
    sealed()
    write(
        MANIFEST,
        {
            "created": datetime.now(UTC).isoformat(),
            "protocol": CFG,
            "source": source_hashes(),
            "split": split,
            "lineage_sha256": sha256(json.dumps(sorted(seeds)).encode()).hexdigest(),
            "screen_failures": [],
            "constructed": {"train": len(train), "val": len(val), "test": 0},
            "test_panel_scores": {"target": 0, "collateral": 0},
            "scoring": "sealed",
            "basis_sha256": digest(basis),
            "basis_path": str(BASIS),
            "environment": {
                "torch": str(torch.__version__),
                "device": torch.cuda.get_device_name(),
                "cpu_threads": 1,
            },
            "command": "CUBLAS_WORKSPACE_CONFIG=:4096:8 python dev_freeze.py",
            "analysis": report,
            "results": {
                path.name: hash_file(path)
                for path in RESULTS.iterdir()
                if path.is_file() and not path.name.startswith("dev_freeze_manifest")
            },
        },
    )
    freeze = hash_file(MANIFEST)
    MANIFEST.with_suffix(".sha256").write_text(freeze + "\n")
    print(freeze, report["primary"], report["promotion"]["selected"])


if __name__ == "__main__":
    main()
