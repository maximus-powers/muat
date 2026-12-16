"""Generate the development manifest and verify the sealed handoff without scoring."""

import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
from typing import Any

from corpus import BUDGETS, MODES, SCALES, V
from law import CLOSED, RANKS, develop

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "results/dev_freeze_manifest.json"
STAGE = ROOT / "stage2_scorer"
BINDING = STAGE / "scorer_binding.json"
BASE = "d8ecc72a00580078c34d4342dfab3d80cc17fa9f"
STATE = Path("/vol/refinement_state/zero_base_probe_scaling_law")


def digest(p: Path) -> str:
    if p.is_symlink():
        raise ValueError(str(p))
    return hashlib.sha256(p.read_bytes()).hexdigest()


def runtime() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        **{key: version(key) for key in ("numpy", "torch", "scipy", "safetensors")},
    }


def check_grid(n: int) -> None:
    report = json.loads((ROOT / f"results/val_{n}.json").read_text())
    t = report["teacher"]
    if (
        t["scale"] != n
        or tuple(t["shape"]) != SCALES[n]
        or not all(v["passed"] for v in t["history"][-1]["metrics"].values())
    ):
        raise ValueError("teacher gate")
    if (
        set(report["split"]) != {"train", "gate", "probe", "evaluation", "active"}
        or len(set(report["split"].values())) != 5
    ):
        raise ValueError("split commitment")
    arms = [(CLOSED, r) for r in RANKS] + [
        ("probe_only_functional_distillation", V),
        ("zero_output_uniform", 0),
        ("unigram_marginal_head", 1),
        ("shuffled_probe_responses", V),
    ]
    expected = {(m, p, a, r) for m in MODES for p in BUDGETS for a, r in arms}
    found = {(d["mode"], d["probes"], d["method"], d["rank"]) for d in report["rows"]}
    if found != expected or len(report["rows"]) != len(expected):
        raise ValueError("incomplete comparison")


def manifest() -> dict[str, Any]:
    if Path.cwd() != ROOT:
        raise ValueError("run from study directory")
    for n in SCALES:
        check_grid(n)
    return {
        "base": BASE,
        "stage": 1,
        "split": "val",
        "open_scales": list(SCALES),
        "sealed_scale": 72,
        "stage2_opened": False,
        "runtime": runtime(),
        "validation_digests": {
            str(n): digest(ROOT / f"results/val_{n}.json") for n in SCALES
        },
        "primary_method": CLOSED,
        "primary_rank": V,
        "primary_budget": 65536,
        "primary_contrast": "active_disagreement_prefix_tree minus four_choice_scalar forward KL",
        "prediction_test": "R2 over 60 equally weighted mode, rank and budget cells using frozen predictions without refit",
        "law": develop(),
    }


def checksums(folder: Path, paths: list[Path]) -> str:
    return "".join(f"{digest(p)}  {p.relative_to(folder)}\n" for p in sorted(paths))


def development_files() -> list[Path]:
    return [
        *ROOT.glob("*.py"),
        ROOT / "README.md",
        ROOT / "PROTOCOL.md",
        MANIFEST,
        *[ROOT / f"results/val_{n}.json" for n in SCALES],
    ]


def binding() -> dict[str, str]:
    return {
        "base": BASE,
        "manifest": digest(MANIFEST),
        "scorer": digest(STAGE / "evaluate_heldout.py"),
        "development_checksums": digest(ROOT / "SHA256SUMS"),
    }


def verify() -> None:
    if (ROOT / "SHA256SUMS").read_text() != checksums(ROOT, development_files()):
        raise ValueError("development checksum")
    if json.loads(MANIFEST.read_text()) != manifest():
        raise ValueError("manifest replay")
    if json.loads(BINDING.read_text()) != binding():
        raise ValueError("binding")
    if (STAGE / "SHA256SUMS_STAGE2").read_text() != checksums(
        STAGE, [*STAGE.glob("*.py"), STAGE / "README.md", BINDING]
    ):
        raise ValueError("scorer checksum")
    if (
        (STATE / "confirmation").exists()
        or (ROOT / "results/confirmation.json").exists()
        or (STATE / "stage2.claim").exists()
        or any((STATE.parent / "unseal_claims").glob(STATE.name + "*"))
        or (ROOT / "results/unseal_start_receipt.json").exists()
    ):
        raise ValueError("attempt consumed")


if __name__ == "__main__":
    verify()
    print("Development freeze verified. Stage 2 remains sealed.")
