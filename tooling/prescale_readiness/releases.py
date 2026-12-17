"""Reconstruct the pre-promotion package roots without Git or installed wheels."""

import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from .replay import TOOL, check, digest

FINGERPRINT = Path("02_behavioral_fingerprinting/behavioral-fingerprinting")
ALGEBRA = Path("03_behavioral_algebra/behavioral-algebra")
WEIGHTS = Path("04_weight_decoding/weight-decoding")
# The older studies hash entire source trees. Remove only known later additions.
# Studies that bind individual modules and configs verify those bytes in place.
RELEASES = {
    FINGERPRINT: (
        "0.6.0",
        "64da3308d068d588bacc43e4301d9616fb9e6945d749e7f10c6e5381502550ea",
        (
            "precision",
            "decontamination",
            "multimodal_rosetta_atlas",
            "chart_calibration",
            "isotropic_rosetta_whitening",
            "wild_10k_atlas_cartographer",
        ),
    ),
    ALGEBRA: (
        "0.4.0",
        "6126905d89e837b5f3100f2cc33ff2dd013d8f5806bbfddae04d27c237fef485",
        (
            "pareto",
            "atlas",
            "frontier_scale_cones",
            "wild_hub_ingestor",
            "exposure",
            "vertex_champion_and_mink_gate",
        ),
    ),
    WEIGHTS: (
        "0.8.0",
        "9bc7f49c434edb6a5af015a120bc6ee07bcc9fa616e02dc94f8dbc9e670ed9d8",
        (
            "observability",
            "procrustes",
            "shape_decoder",
            "repacking",
            "behavioral_flow_transport",
            "decoder_bakeoff_contract",
            "functional_meta_kl_compiler",
            "second_order_block_compiler",
            "wire_equivariant_decoder",
            "guarded_decoder",
            "gauss_seidel_multisweep_contract",
            "fused_gauss_seidel_obs_compiler",
            "superposition_custom_blueprint_compiler",
            "unmodified_harness_track_a_compiler",
        ),
    ),
}
LIBRARIES = {
    "behavioral_fingerprinting": FINGERPRINT,
    "behavioral_algebra": ALGEBRA,
    "weight_decoding": WEIGHTS,
    "weight_editing": WEIGHTS,
}


@contextmanager
def release_tree(root: Path) -> Iterator[Path]:
    with TemporaryDirectory() as tmp:
        dest = Path(tmp)
        for package, (version, pin, additions) in RELEASES.items():
            meta = (
                root
                / TOOL
                / "fixtures"
                / f"{package.name}-{version}"
                / "pyproject.toml"
            )
            check(digest(meta), pin, str(meta))
            source = root / package / "src"
            output = dest / package / "src"
            shutil.copytree(
                source,
                output,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info"),
            )
            for name in additions:
                (output / package.name.replace("-", "_") / f"{name}.py").unlink(
                    missing_ok=True
                )
            shutil.copyfile(meta, dest / package / meta.name)
        yield dest
