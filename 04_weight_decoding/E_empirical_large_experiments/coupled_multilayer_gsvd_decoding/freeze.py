"""Bind the development study to sources, model snapshots and immutable factors."""

from __future__ import annotations

import platform
from importlib.metadata import version
from pathlib import Path

from analysis import selection, surface
from integrity import BINDING, HUB, MANIFEST, REPO, STAGE, binding, sha, write
from protocol import (
    ANCHORS,
    CLAIM,
    PINS,
    PRIOR,
    ROOT,
    STATE,
    bench,
    commitments,
    queries,
)


def digests(paths: list[Path], base: Path) -> dict[str, str]:
    return {str(path.relative_to(base)): sha(path) for path in sorted(paths)}


def sums(base: Path, files: list[Path], filename: str) -> None:
    (base / filename).write_text(
        "".join(f"{digest}  {key}\n" for key, digest in digests(files, base).items())
    )


def freeze() -> None:
    if CLAIM.exists() or MANIFEST.exists() or (STATE / "paired.safetensors").exists():
        raise PermissionError
    package = ROOT.parents[1] / "weight-decoding"
    snapshots: list[Path] = []
    for repo, rev in PINS.values():
        folder = HUB / ("models--" + repo.replace("/", "--")) / "snapshots" / rev
        if not list(folder.glob("*.safetensors")) or len(rev) != 40:
            raise ValueError(repo)
        snapshots.extend(
            p
            for p in folder.iterdir()
            if p.is_file() and p.suffix in (".json", ".txt", ".safetensors")
        )
    files = [
        *ROOT.glob("*.py"),
        *ROOT.glob("*.md"),
        ROOT / "lexicon.json",
        *MANIFEST.parent.glob("*.json"),
        MANIFEST.parent / "validation.md",
    ]
    files.extend(
        p for p in (MANIFEST.parent / "stride_diagnostic").iterdir() if p.is_file()
    )
    dependencies = [
        PRIOR / f"{key}.py"
        for key in ("benchmark", "models", "sensitivity", "subspace_decoder")
    ]
    dependencies.extend(
        package / "src/weight_decoding" / f"{key}.py"
        for key in (
            "__init__",
            "inducing_attention",
            "coupled_varpro",
            "gsvd_subspaces",
            "gated_routing",
        )
    )
    dependencies.append(package / "pyproject.toml")
    texts = [
        q.prompt for s in ("screen", "probe", "val", "fit") for q in queries(s)
    ] + ANCHORS
    if len(texts) != len(set(texts)):
        raise ValueError("Repeated development prompts")
    artifacts = list(STATE.glob("*.safetensors"))
    if len(artifacts) != 48:
        raise ValueError(len(artifacts))
    artifacts.extend((STATE / "stride_diagnostic").glob("*.safetensors"))
    manifest = {
        "parent": "d8ecc72a00580078c34d4342dfab3d80cc17fa9f",
        "package": "0.7.0",
        "models": PINS,
        "python": platform.python_version(),
        "versions": {
            pkg: version(pkg)
            for pkg in (
                "torch",
                "transformers",
                "safetensors",
                "scipy",
                "numpy",
                "accelerate",
            )
        },
        "splits": commitments(),
        "development_prompts": [bench.digest(text) for text in texts],
        "selected": selection(surface()),
        "sources": digests(files + dependencies, REPO),
        "artifacts": digests(artifacts, STATE),
        "snapshots": digests(snapshots, HUB),
    }
    write(MANIFEST, manifest)
    write(BINDING, binding())
    sums(ROOT, files + [MANIFEST], "SHA256SUMS")
    sums(STAGE, [*STAGE.glob("*.py"), BINDING], "SHA256SUMS_STAGE2")


if __name__ == "__main__":
    freeze()
