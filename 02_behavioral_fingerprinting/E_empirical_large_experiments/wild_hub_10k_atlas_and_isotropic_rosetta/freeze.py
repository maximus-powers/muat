"""Pin individual source dependencies, never sibling directories."""

from __future__ import annotations

from pathlib import Path

from custody import claim_key
from score_frozen import digest, emit, verify


def dependencies(root: Path) -> list[Path]:
    repo = root.parents[2]
    fp = root.parents[1] / "behavioral-fingerprinting"
    algebra = repo / "03_behavioral_algebra/behavioral-algebra/src/behavioral_algebra"
    decoder = repo / "04_weight_decoding/weight-decoding/src/weight_decoding"
    study = (
        repo
        / "03_behavioral_algebra/E_empirical_large_experiments/wild_hub_1k_stratified_ingestion_and_decontamination"
    )
    rosetta = (
        root.parents[1]
        / "D_reproduced_medium_experiments/multimodal_rosetta_stone_and_relational_atlas"
    )
    return [
        fp / "configs/wild_10k_atlas_cartographer.json",
        *[
            fp / "src/behavioral_fingerprinting" / (n + ".py")
            for n in (
                "wild_10k_atlas_cartographer",
                "isotropic_rosetta_whitening",
                "rosetta_probes",
                "decontamination",
                "tikhonov_rosetta",
            )
        ],
        *[
            algebra / (n + ".py")
            for n in (
                "wild_hub_ingestor",
                "vertex_champion_and_mink_gate",
                "frontier_scale_cones",
                "lcb_routing",
                "atlas",
            )
        ],
        *[
            decoder / (n + ".py")
            for n in (
                "detached_modal_runner",
                "gauss_seidel_multisweep_contract",
                "decoder_bakeoff_contract",
                "wire_equivariant_decoder",
            )
        ],
        study / "measure.py",
        study / "range_check.py",
        study / "probes.py",
        study / "blind.py",
        study / "eligibility.py",
        study / "receipt.py",
        study / "panel.py",
        rosetta.parent
        / "tikhonov_shrinkage_rosetta_and_per_benchmark_harvester/compare.py",
        rosetta / "scenes.py",
        rosetta / "results/panel.json",
    ]


def freeze(root: Path) -> None:
    def hashes(paths: list[Path]) -> dict[str, str]:
        return {str(p.relative_to(root.parents[2])): digest(p) for p in paths}

    dev = root / "dev_freeze_manifest.json"
    emit(
        dev,
        {
            "stage": 1,
            "open_seed": 771343,
            "reserved_seed": 928743,
            "reserved": "sealed",
            "base": "17a6179465d3b91e15715950adb2d8c3308815c8",
            "files": hashes(
                [
                    root / "manifest.json",
                    root / "controls.json",
                    root / "headers.json",
                    root / "README.md",
                    *sorted((root / "results").glob("*.json")),
                ]
            ),
        },
    )
    emit(
        root / "scorer_binding.json",
        {
            "development_sha256": digest(dev),
            "files": hashes([*dependencies(root), *sorted(root.glob("*.py"))]),
            "key": claim_key(root),
            "retries": 0,
        },
    )
    bound = verify(root)
    paths = [
        *root.glob("*.py"),
        *root.glob("*.json"),
        *root.glob("tests/*.py"),
        *(root / "results").glob("*.json"),
        root / "README.md",
        root / "mypy.ini",
        root / "ruff.toml",
    ]
    (root / "SHA256SUMS.txt").write_text(
        "".join(
            f"{digest(p)}  {p.relative_to(root)}\n"
            for p in sorted(paths)
            if not p.name.startswith("heldout_")
        )
    )
    print(bound)


if __name__ == "__main__":
    freeze(Path(__file__).resolve().parent)
