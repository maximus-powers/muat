"""Narrow source mounts. No scoring invocation on import or during preflight."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import modal
from custody import VERSION, claim_key
from freeze import dependencies
from score_frozen import read


def mounts(root: Path) -> dict[Path, str]:
    repo = root.parents[2]
    paths = [
        *dependencies(root),
        *sorted(root.glob("*.py")),
        root / "dev_freeze_manifest.json",
        root / "scorer_binding.json",
    ]
    paths.extend(
        repo / name for name in read(root / "dev_freeze_manifest.json")["files"]
    )
    result = {p: "/opt/repo/" + str(p.relative_to(repo)) for p in paths}
    return result


def mounted(root: Path) -> modal.Image:
    source = "/opt/repo/"
    study = source + str(root.relative_to(root.parents[2]))
    search = [
        study,
        source
        + "02_behavioral_fingerprinting/E_empirical_large_experiments/wild_hub_10k_atlas_and_isotropic_rosetta",
        source + "02_behavioral_fingerprinting/behavioral-fingerprinting/src",
        source + "03_behavioral_algebra/behavioral-algebra/src",
        source + "04_weight_decoding/weight-decoding/src",
        source
        + "03_behavioral_algebra/E_empirical_large_experiments/wild_hub_1k_stratified_ingestion_and_decontamination",
        source
        + "02_behavioral_fingerprinting/D_reproduced_medium_experiments/multimodal_rosetta_stone_and_relational_atlas",
    ]
    image = (
        # Modal requires serialized functions to use the driver Python series.
        modal.Image.debian_slim()
        .pip_install(
            "torch==2.8.0",
            "transformers==4.57.3",
            "safetensors==0.8.0",
            "numpy==2.3.5",
            "scipy==1.16.3",
            "requests==2.32.5",
            "pillow==11.3.0",
            "modal==1.7.0",
        )
        .env(
            {
                "HF_HUB_OFFLINE": "1",
                "OMP_NUM_THREADS": "2",
                "OPENBLAS_NUM_THREADS": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONPATH": ":".join(search),
            }
        )
    )
    for path, destination in mounts(root).items():
        image = image.add_local_file(path, destination)
    return image


def build(root: Path) -> tuple[modal.App, Any, Any, Any]:
    location = "/opt/repo/" + str(root.relative_to(root.parents[2]))
    app = modal.App("muat-" + root.name[:46].replace("_", "-"))
    image = mounted(root)
    volume = modal.Volume.from_name("muat-refinement-vol", create_if_missing=False)

    @app.function(
        image=image,
        volumes={"/vol": volume.read_only()},
        serialized=True,
        include_source=False,
        retries=0,
        max_containers=1,
        single_use_containers=True,
    )
    def preflight(bound: str) -> dict[str, Any]:
        from pathlib import Path

        from score_frozen import verify

        directory = Path(location)
        claims = modal.Dict.from_name(
            "muat-refinement-unseal-claims", create_if_missing=False
        )
        state = Path("/vol/refinement_state") / directory.name / VERSION
        if (
            verify(directory) != bound
            or claim_key(directory) in claims
            or state.exists()
        ):
            raise ValueError("preflight")
        return {
            "claims": 0,
            "locks": 0,
            "outputs": 0,
            "input": modal.current_input_id(),
            "modal": modal.__version__,
            "binding": bound,
        }

    @app.function(
        image=image,
        volumes={"/vol": volume},
        gpu="L4",
        secrets=[modal.Secret.from_name("zeno-hf-token")],
        memory=16384,
        timeout=7200,
        max_containers=1,
        retries=0,
        serialized=True,
        include_source=False,
        single_use_containers=True,
    )
    def score(auth: str, bound: str) -> str:
        from pathlib import Path

        from barrier import input_id
        from hub_transport import hub_requests
        from reserved import evaluate_after_authorization

        directory = Path(location)
        claims = modal.Dict.from_name(
            "muat-refinement-unseal-claims", create_if_missing=False
        )
        call_id = modal.current_function_call_id()
        if call_id is None:
            raise ValueError("call ID")
        with hub_requests():
            return evaluate_after_authorization(
                directory,
                Path("/vol/refinement_state") / directory.name / VERSION,
                claims,
                volume,
                input_id(modal.current_input_id()),
                auth,
                bound,
                call_id,
            )

    @app.function(
        image=image,
        volumes={"/vol": volume.read_only()},
        serialized=True,
        include_source=False,
        retries=0,
        max_containers=1,
        single_use_containers=True,
    )
    def download(bound: str) -> dict[str, bytes]:
        from pathlib import Path

        from score_frozen import EXPORT_FILES, read, replay, verify

        directory = Path(location)
        state = Path("/vol/refinement_state") / directory.name / VERSION
        outputs = state / "outputs"
        claims = modal.Dict.from_name(
            "muat-refinement-unseal-claims", create_if_missing=False
        )
        lock = state / "lock.json"
        if (
            verify(directory) != bound
            or claims[claim_key(directory)] != read(lock)
            or lock.read_bytes() != (outputs / "heldout_lock.json").read_bytes()
        ):
            raise ValueError("persisted custody")
        replay(directory, outputs, bound)
        return {name: (outputs / name).read_bytes() for name in EXPORT_FILES}

    return app, preflight, score, download
