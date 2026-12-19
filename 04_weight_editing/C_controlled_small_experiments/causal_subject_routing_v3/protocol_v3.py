"""Fixed inputs and development search space for causal subject routing."""

import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = HERE / "results"
OLD = HERE.with_name("multiblock_editing_and_merging")
PRIOR = HERE.with_name("multiblock_collateral_hillclimb_v2")
sys.path[:0] = [str(PRIOR), str(OLD)]
study_version = "0.5.1"
CACHE = ROOT / ".local_agent_state/overnight/track4c_hf_cache"
for key in ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_XET_CACHE"):
    os.environ[key] = str(CACHE)
for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OMP_THREAD_LIMIT",
    "OPENBLAS_NUM_THREADS",
):
    os.environ[key] = "4"
os.environ.update(
    CUDA_VISIBLE_DEVICES="",
    TOKENIZERS_PARALLELISM="false",
    HF_HUB_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
)
sys.dont_write_bytecode = True

ROUTES = {
    6: [[0, 1], [1, 2], [2, 3], [3, 4], [0, 2], [1, 3], [2, 4]],
    30: [list(range(i, i + 8)) for i in (2, 5, 8, 11, 14, 17, 21)]
    + [list(range(4, 20, 2))],
}
RHOS = (0.5, 1.25)
DIRECT = "DirectSubjectTarget"
BOUNDED = "BoundedSubjectOptimization"
UNCAPPED = "UncappedSubjectOptimization"
ARMS = {
    "early_opt": ("EarlyMidRoute", BOUNDED),
    "late_opt": ("LateRoute", BOUNDED),
    "early_direct": ("EarlyMidRoute", DIRECT),
    "late_direct": ("LateRoute", DIRECT),
    "early_uncapped": ("EarlyMidRoute", UNCAPPED),
}
DEV_UNEDITED_CONTROLS = (
    "Lisbon",
    "Nairobi",
    "Kyoto",
    "Oslo",
    "Helsinki",
    "Warsaw",
    "Cairo",
    "Dublin",
    "Geneva",
    "Lima",
    "Vienna",
    "Madrid",
    "Jakarta",
    "Athens",
    "Bangkok",
    "Stockholm",
)


def control_prompts(names):
    return [f"{name} is a city in" for name in names]


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path: Path, data: dict):
    content = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if path.exists() and path.read_text() == content:
        return
    with path.open("x") as stream:
        stream.write(content)


def history() -> dict:
    pins = {}
    # The package metadata changed between releases. Each original checksum
    # list remains pinned, with 0.5.0 taking precedence for current metadata.
    for folder, digest in (
        (OLD, "7f70ef533b9c500520bb15d09211e4d24096dfc54c3159955e9bf9b1c6c6b290"),
        (PRIOR, "5e78225094a7cf835a94a79ba44ac659e4ecf26bdb9efa7c82588456c83b6839"),
    ):
        sums = folder / "SHA256SUMS"
        if sha(sums) != digest:
            raise ValueError("Historical checksums changed")
        pins[str(sums.relative_to(ROOT))] = digest
        for line in sums.read_text().splitlines():
            expected, name = line.split("  ")
            pins[name] = expected
    for path, expected in pins.items():
        if sha(ROOT / path) != expected:
            raise ValueError(f"Historical input changed: {path}")
    for path in (
        OLD / "frozen_track4_manifest.json",
        PRIOR / "frozen_track4b_manifest.json",
    ):
        for name, expected in json.loads(path.read_text())["sources"].items():
            if (
                pins.setdefault(name, expected) != expected
                or sha(ROOT / name) != expected
            ):
                raise ValueError(f"Inconsistent source: {name}")
    return pins


def previous():
    return json.loads((PRIOR / "frozen_track4b_manifest.json").read_text())


def select(grid: list[dict], base: float) -> dict:
    for row in grid:
        row["feasible"] = (
            row["loeo"] >= 0.50
            and row["anchor_ppl"] <= 1.20 * base
            and row["cross_rate"] <= 0.10
            and row["control_rate"] <= 0.10
            and row["preservation"] >= 0.85
        )
    valid = [r for r in grid if r["feasible"]]
    if valid:
        return max(
            valid,
            key=lambda r: (
                r["para_count"],
                r["para_count"] + r["direct_count"],
                r["loeo"],
                r["sensitivity"],
                -r["anchor_ppl"],
                -r["route"][0],
            ),
        )
    safe = [r for r in grid if r["anchor_ppl"] <= 1.20 * base]
    if not safe:
        raise RuntimeError("No route meets the fallback anchor bound")
    return max(safe, key=lambda r: (r["loeo"], r["para_count"]))
