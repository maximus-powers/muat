"""Build a self-contained development manifest and a separate scorer binding."""

from importlib.metadata import version
from pathlib import Path
import json
import shutil
from score_frozen import BINDING, MANIFEST, sha, encoded, verify_files
from bank import BANK, ROOT, STAGES, SOURCE, REVISION, SEEDS, checkpoint


def sums(paths: list[Path]) -> dict[str, str]:
    return {str(p): sha(p) for p in sorted(paths)}


def checksums(target: Path, files: list[Path]) -> None:
    target.write_text("".join(f"{v}  {k}\n" for k, v in sums(files).items()))


def main() -> None:
    if (ROOT.parent / "unseal_claims" / (ROOT.name + ".lock")).exists():
        raise FileExistsError("already claimed")
    library = Path("../../behavioral-algebra/src/behavioral_algebra")
    installed = {p.name: sha(p) for p in library.glob("*.py")}
    checkpoints = {}
    for i in range(len(BANK)):
        receipt = json.loads((ROOT / f"donor-{i}.json").read_bytes())
        if set(receipt["files"]) != {checkpoint(i, k).name for k in STAGES}:
            raise ValueError(i)
        checkpoints.update(receipt["files"])
    verify_files(ROOT, checkpoints)
    names = [p for p in (ROOT / "base").iterdir() if p.is_file()] + [
        ROOT / n
        for n in ("verified_targets.json", "manifold.safetensors", "router.safetensors")
    ]
    state = {str(p.relative_to(ROOT)): sha(p) for p in names}
    dev = [
        *Path(".").glob("*.py"),
        Path("README.md"),
        *sorted(
            p
            for p in Path("results").iterdir()
            if p != MANIFEST and not p.name.startswith("heldout_")
        ),
    ]
    summary = json.loads(Path("results/validation.json").read_bytes())
    manifest = dict(
        source=SOURCE,
        revision=REVISION,
        seeds=SEEDS,
        steps=STAGES,
        stage2="sealed",
        choice=summary["choice"],
        files=sums(dev),
        checkpoints=checkpoints,
        state=state,
        library=installed,
        versions={
            k: version(k)
            for k in (
                "behavioral-algebra",
                "transformers",
                "torch",
                "safetensors",
                "numpy",
                "modal",
                "ruff",
                "mypy",
                "pytest",
                "tokenizers",
                "huggingface-hub",
            )
        },
        capture={
            p.name: sha(p)
            for p in [*ROOT.glob("capture-*.safetensors"), *ROOT.glob("donor-*.json")]
        },
    )
    MANIFEST.write_bytes(encoded(manifest))
    scorer = Path("stage2_scorer/evaluate_heldout.py")
    BINDING.write_bytes(
        encoded(
            dict(
                files=sums([MANIFEST, scorer]),
                key=ROOT.name + ":stage2_v1",
                heldout={
                    "single_families": 40,
                    "composite_families": 32,
                    "items_per_family": 12,
                },
            )
        )
    )
    checksums(Path("SHA256SUMS"), dev + [MANIFEST])
    checksums(
        BINDING.parent / "SHA256SUMS_STAGE2",
        [BINDING, scorer, MANIFEST, BINDING.parent / "__init__.py"],
    )
    for path in (MANIFEST, BINDING, scorer):
        print(sha(path), path)
        shutil.copyfile(path, ROOT / path.name)


if __name__ == "__main__":
    main()
