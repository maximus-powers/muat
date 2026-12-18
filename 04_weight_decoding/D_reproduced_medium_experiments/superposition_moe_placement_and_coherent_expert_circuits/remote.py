"""Modal worker registration. Production submission has no automatic entry point."""

from __future__ import annotations

import gzip
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import modal


def grade(name: str, problems: bytes, samples: bytes) -> bytes:
    """Run generated code in a network-disabled container without volume mounts."""
    if name not in ("humaneval", "mbpp"):
        raise ValueError("Unknown code benchmark")
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        problems_file = root / "problems.jsonl"
        problems_file.write_bytes(gzip.decompress(problems))
        samples_file = root / "samples.jsonl"
        samples_file.write_bytes(samples)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "evalplus.evaluate",
                "--dataset",
                name,
                "--samples",
                str(samples_file),
                "--parallel",
                "4",
            ],
            check=True,
            env={**os.environ, name.upper() + "_OVERRIDE_PATH": str(problems_file)},
        )
        return gzip.compress((root / "samples_eval_results.json").read_bytes())


def register(
    app: modal.App,
    image: modal.Image,
    cache: modal.Volume,
    spool: modal.Volume,
    audits: modal.Volume,
) -> Any:
    """The independent audit is mounted read-only and outside the study checkout."""
    from weight_decoding import resilient_stage2_custody as ledger

    from custody import coordinate, reattach_modal
    from score_frozen import canonical, sha

    cpu_options = ledger.worker_options()
    isolated = app.function(
        image=image,
        block_network=True,
        single_use_containers=True,
        cpu=4,
        memory=12288,
        timeout=3600,
        **cpu_options,
    )(grade)

    @app.function(
        serialized=True,
        image=image,
        gpu="L40S",
        cpu=6,
        memory=49152,
        single_use_containers=True,
        volumes={"/cache": cache.with_mount_options(read_only=True), "/spool": spool},
        timeout=7200,
        nonpreemptible=False,
        retries=0,
    )
    def evaluate(key: str, execution: str) -> str:
        from sealed import active, run

        active(Path("/study"), key, execution)
        path = Path("dispatch") / sha(key.encode())
        ledger.publish_exclusive(
            Path("/spool"), path, canonical({"worker": key, "execution": execution})
        )
        spool.commit()
        result = run(Path("/study"), key, execution, isolated)
        receipt = ledger.publish_exclusive(
            Path("/spool"), Path("outputs") / sha(key.encode()), canonical(result)
        )
        spool.commit()
        return receipt

    @app.function(
        serialized=True,
        image=image,
        volumes={
            "/cache": cache,
            "/spool": spool,
            "/audit": audits.with_mount_options(read_only=True),
        },
        timeout=86400,
        single_use_containers=True,
        max_containers=1,
        **cpu_options,
    )
    def leader(token: str, execution: str) -> str:
        evaluate.hydrate()
        isolated.hydrate()
        body = coordinate(
            Path("/study"),
            Path("/cache"),
            Path("/spool"),
            cache,
            spool,
            Path("/audit"),
            token,
            execution,
            lambda key: evaluate.spawn(key, execution),
            reattach_modal,
        )
        return sha(body)

    return leader


def preflight(image: modal.Image) -> str:
    """Register the real app on disposable volumes. Never invoke a worker."""
    app = modal.App("muat-circuit-registration", include_source=False)
    with (
        modal.Volume.ephemeral(version=2) as cache,
        modal.Volume.ephemeral(version=2) as spool,
        modal.Volume.ephemeral(version=2) as audits,
    ):
        register(app, image, cache, spool, audits)
        with app.run():
            if not app.app_id:
                raise RuntimeError("Missing app registration")
            return app.app_id
