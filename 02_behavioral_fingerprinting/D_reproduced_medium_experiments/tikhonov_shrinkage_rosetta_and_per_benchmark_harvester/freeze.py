"""Bind individual source and open evidence files for portable replay."""

from __future__ import annotations

from pathlib import Path

from paths import ATLAS, DOMAIN, INGEST, ROOT, SCENES

from custody import digest, emit
from score_frozen import verify


def dependencies(root: Path) -> list[Path]:
    fp = DOMAIN / "behavioral-fingerprinting/src/behavioral_fingerprinting"
    wd = DOMAIN.parent / "04_weight_decoding/weight-decoding/src/weight_decoding"
    return [
        *[
            fp / (s + ".py")
            for s in (
                "decontamination",
                "rosetta_probes",
                "tikhonov_rosetta",
                "wild_10k_atlas_cartographer",
                "isotropic_rosetta_whitening",
            )
        ],
        *[
            wd / (s + ".py")
            for s in (
                "gauss_seidel_multisweep_contract",
                "wire_equivariant_decoder",
                "decoder_bakeoff_contract",
                "detached_modal_runner",
            )
        ],
        *[
            ATLAS / (s + ".py")
            for s in ("analyze", "barrier", "custody", "runtime", "launch", "charts")
        ],
        *[INGEST / (s + ".py") for s in ("eligibility", "blind", "probes", "panel")],
        SCENES / "scenes.py",
        SCENES / "results/panel.json",
    ]


def freeze(root: Path) -> None:
    def hashes(files: list[Path]) -> dict[str, str]:
        return {str(p.relative_to(root.parents[2])): digest(p) for p in files}

    dev = root / "dev_freeze_manifest.json"
    emit(
        dev,
        {
            "stage": 1,
            "reserved": "sealed",
            "base": "17a6179465d3b91e15715950adb2d8c3308815c8",
            "bridge": 128,
            "open": 64,
            "heldout": 96,
            "tau": 0.001,
            "rank": 16,
            "files": hashes(
                [
                    root / "README.md",
                    *sorted((root / "results").glob("*.json")),
                    ATLAS / "controls.json",
                    ATLAS / "results/charts.json",
                    ATLAS / "results/open.json",
                    ATLAS / "results/eligibility.json",
                ]
            ),
        },
    )
    emit(
        root / "scorer_binding.json",
        {
            "development_sha256": digest(dev),
            "key": root.name + ":template_aware_v1:stage2",
            "retries": 0,
            "files": hashes([*dependencies(root), *sorted(root.glob("*.py"))]),
        },
    )
    print(verify(root))


if __name__ == "__main__":
    freeze(ROOT)
