"""Read-only integrity verification. Never construct reserved prompts or load models."""

from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path
from platform import python_version

from collect import HUB, NAMES, OPEN, PINS, ROOT, STATE, sealed
from panel import commitments

PACKAGE = ROOT.parents[1] / "behavioral-algebra"
MANIFEST = ROOT / "results/dev_freeze_manifest.json"
SCORER = ROOT / "stage2_scorer"
BINDING = SCORER / "scorer_binding.json"


def sha(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def hashes(paths: list[Path], base: Path) -> dict[str, str]:
    with ThreadPoolExecutor(max_workers=4) as executor:
        return {
            os.path.relpath(p, base): v
            for p, v in zip(paths, executor.map(sha, paths), strict=True)
        }


def development_files() -> list[Path]:
    files = [
        *ROOT.glob("*.py"),
        ROOT / "README.md",
        ROOT / "revisions.json",
        ROOT / "ruff.toml",
        ROOT / "results/development.json",
        *PACKAGE.glob("*.md"),
        PACKAGE / "pyproject.toml",
        *PACKAGE.glob("configs/*.json"),
        *PACKAGE.glob("src/behavioral_algebra/*.py"),
        PACKAGE / "src/behavioral_algebra/py.typed",
        *PACKAGE.glob("tests/*.py"),
    ]
    return sorted(files)


def snapshots() -> dict[str, str]:
    paths: list[Path] = []
    for name in OPEN:
        repo = NAMES[name]
        directory = (
            HUB / ("models--" + repo.replace("/", "--")) / "snapshots" / PINS[repo]
        )
        if not list(directory.glob("*.safetensors")):
            raise ValueError("Missing development weights")
        paths.extend(
            p
            for p in directory.iterdir()
            if p.suffix in {".safetensors", ".model", ".json", ".txt"}
        )
    return hashes(sorted(paths), HUB)


def manifest() -> dict[str, object]:
    sealed()
    return {
        "base": "d8ecc72a00580078c34d4342dfab3d80cc17fa9f",
        "python": python_version(),
        "versions": {
            k: version(k)
            for k in (
                "behavioral-algebra",
                "torch",
                "numpy",
                "transformers",
                "accelerate",
                "safetensors",
                "huggingface-hub",
                "tokenizers",
                "scipy",
                "pytest",
                "ruff",
                "mypy",
            )
        },
        "split_commitments": commitments(),
        "models": PINS,
        "inputs": hashes(development_files(), ROOT),
        "state": hashes(
            [STATE / (k + ".safetensors") for k in (*OPEN, "routing")], STATE
        ),
        "snapshots": snapshots(),
    }


def binding() -> dict[str, object]:
    return {
        "development_manifest": sha(MANIFEST),
        "development_sums": sha(ROOT / "SHA256SUMS"),
        "scorer": hashes(sorted(SCORER.glob("*.py")) + [SCORER / "README.md"], SCORER),
    }


def sums(files: list[Path]) -> str:
    return "".join(f"{sha(p)}  {os.path.relpath(p, ROOT)}\n" for p in sorted(files))


def stage_sums() -> str:
    return sums([*SCORER.glob("*.py"), SCORER / "README.md", BINDING])


def verify(*, expected_binding: str | None = None) -> None:
    sealed()
    if expected_binding is not None and sha(BINDING) != expected_binding:
        raise PermissionError("External binding mismatch")
    if (
        json.loads(BINDING.read_text()) != binding()
        or (SCORER / "SHA256SUMS_STAGE2").read_text() != stage_sums()
    ):
        raise ValueError("Scorer binding mismatch")
    if (ROOT / "SHA256SUMS").read_text() != sums(
        development_files() + [MANIFEST]
    ) or json.loads(MANIFEST.read_text()) != manifest():
        raise ValueError("Development freeze mismatch")
    sealed()


if __name__ == "__main__":
    verify()
    print("Development freeze verified. Stage 2 remains sealed.")
