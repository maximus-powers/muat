"""Construct the single-use, audited evaluation app. No approval is issued here."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import modal
from weight_decoding import resilient_stage2_custody as resilient

from modal_open import image_spec
from score_frozen import verify

ROOT = Path(__file__).resolve().parent
VOLUME = "muat-study43-atomic-routers-vol"
AUDIT = "muat-study43-independent-audit"


def _build_app() -> tuple[modal.App, modal.Function[[str], str, str]]:
    app = modal.App("study43-custody")
    cache = modal.Volume.from_name(VOLUME, create_if_missing=False)
    spool = modal.Volume.from_name(AUDIT, create_if_missing=False)
    source = (
        modal.Image.debian_slim(python_version="3.13")
        .apt_install("libgomp1", "git")
        .uv_pip_install(
            "torch==2.9.0",
            "scipy==1.16.3",
            "numpy==2.2.6",
            "uv",
            "transformers==4.57.6",
        )
    )

    def install(image: Any) -> Any:
        for n, dist in enumerate(
            (
                "02_behavioral_fingerprinting/behavioral-fingerprinting",
                "03_behavioral_algebra/behavioral-algebra",
                "04_weight_decoding/weight-decoding",
            )
        ):
            image = image.add_local_dir(
                ROOT.parents[2] / dist,
                f"/src/{n}",
                copy=True,
                ignore=["**/__pycache__/**", "**/*.egg-info/**"],
            )
        return image.run_commands(
            "uv pip install --system --no-deps /src/0 /src/1 /src/2"
        )

    source = install(source)
    full = install(image_spec())

    def bundle(image: Any) -> Any:
        return image.env(
            {"PYTHONPATH": "/study", "TOKENIZERS_PARALLELISM": "false"}
        ).add_local_dir(ROOT, "/study", ignore=["**/__pycache__/**", ".*"])

    @app.function(
        image=bundle(full),
        block_network=True,
        timeout=3600,
        cpu=4,
        memory=8192,
        serialized=True,
        single_use_containers=True,
        **resilient.worker_options(),
    )
    def judge(
        suite: str, rows: list[dict[str, Any]], batch: dict[str, Any]
    ) -> dict[str, Any]:
        from code_scores import score

        return score(suite, rows, batch)

    def isolated_worker(job: str, claim: str) -> dict[str, Any]:
        from custody import evaluation_worker

        return evaluation_worker(Path("/study"), job, claim, judge)

    def build_worker(image: Any, name: str) -> Any:
        # Modal supports nonpreemptible execution only on CPU.
        options = resilient.worker_options()
        options["nonpreemptible"] = False
        return app.function(
            image=bundle(image),
            name=name,
            gpu="L40S",
            volumes={"/cache": cache.with_mount_options(read_only=True)},
            cpu=6,
            memory=49152,
            serialized=True,
            single_use_containers=True,
            timeout=3600,
            **options,
        )(isolated_worker)

    small = build_worker(full, "evaluate_checkpoint")
    large = build_worker(install(image_spec(wide=True)), "evaluate_large_dictionary")

    class Dispatch:
        @staticmethod
        def spawn(job: str, claim: str) -> Any:
            worker = large if "_1024_" in job else small
            return worker.spawn(job, claim)

    @app.function(
        image=bundle(source),
        volumes={"/cache": cache, "/spool": spool.with_mount_options(read_only=True)},
        cpu=2,
        memory=8192,
        serialized=True,
        timeout=7200,
        single_use_containers=True,
        max_containers=1,
        **resilient.worker_options(),
    )
    def coordinator(proof: str) -> str:
        from custody import coordinate

        return coordinate(Path("/study"), cache, Dispatch, proof)

    return app, coordinator


app, _coordinator = _build_app()


def stage2(token: str) -> str:
    # The referee provisions the audit volume separately, after inspection.
    from score_frozen import digest, read, require

    verify(ROOT)
    for relative, expected in read(ROOT / "packages.json").items():
        require(
            digest(ROOT.parents[2] / relative) == expected,
            "Workspace Python file changed",
        )
    with app.run(detach=True):
        call = _coordinator.spawn(token)
        print(call.object_id, flush=True)
        return str(call.get())
