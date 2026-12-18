"""Run only the synthetic custody fixture on separate temporary FUSE volumes."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import modal
from weight_decoding import resilient_stage2_custody as ledger

from custody import TEST_TOKEN, coordinate, fixture, reattach_modal, synthetic_worker
from score_frozen import require, sha


def smoke(image: modal.Image) -> tuple[str, str]:
    """The image must contain the installed workspace and this source directory."""
    app = modal.App("muat-synthetic-circuit-replay")
    with (
        modal.Volume.ephemeral(version=2) as cache,
        modal.Volume.ephemeral(version=2) as spool,
    ):
        mounts: dict[str | PurePosixPath, modal.Volume | modal.CloudBucketMount] = {
            "/cache": cache,
            "/spool": spool,
        }
        options = ledger.worker_options()

        @app.function(
            image=image,
            volumes=mounts,
            single_use_containers=True,
            serialized=True,
            timeout=600,
            **options,
        )
        def synthetic(key: str, execution: str) -> str:
            return synthetic_worker(Path("/spool"), key, execution, spool)

        @app.function(
            image=image,
            volumes=mounts,
            single_use_containers=True,
            serialized=True,
            timeout=1200,
            **options,
        )
        def leader() -> tuple[str, str]:
            with TemporaryDirectory() as tmp:
                root = Path(tmp)
                shutil.copyfile(
                    Path("/study/score_frozen.py"),
                    root / "score_frozen.py",
                )
                fixture(root)

                def replay() -> subprocess.CompletedProcess[str]:
                    return subprocess.run(
                        [sys.executable, "-S", "score_frozen.py"],
                        cwd=root,
                        check=False,
                        capture_output=True,
                        text=True,
                    )

                initial = replay()
                require(initial.returncode == 0, initial.stderr)

                def dispatch(key: str) -> modal.FunctionCall[str]:
                    return synthetic.spawn(key, "synthetic-44")

                def refuse(key: str) -> None:
                    raise RuntimeError("Duplicate worker")

                from collections.abc import Callable
                from typing import Any

                def run(start: Callable[[str], Any]) -> bytes:
                    return coordinate(
                        root,
                        Path("/cache"),
                        Path("/spool"),
                        cache,
                        spool,
                        root,
                        TEST_TOKEN,
                        "synthetic-44",
                        start,
                        reattach_modal,
                    )

                inputs = root / "inputs.json"
                original = inputs.read_bytes()
                inputs.unlink()
                try:
                    run(refuse)
                except ValueError as exc:
                    require(str(exc) == "Missing or linked artifact", str(exc))
                else:
                    raise AssertionError("Missing input accepted")
                cache.reload()
                spool.reload()
                require(
                    not any(Path("/cache").iterdir())
                    and not any(Path("/spool").iterdir()),
                    "Pre-spawn fault left custody records",
                )
                inputs.write_bytes(original)
                print("Pre-spawn fault: 0 custody records", flush=True)
                result = run(dispatch)
                require(run(refuse) == result, "Reattachment drift")
                (root / "heldout.json").write_bytes(result)
                (root / "heldout.sha256").write_text(sha(result))
                final = replay()
                require(final.returncode == 0, final.stderr)
                (root / "heldout.json").write_bytes(result.replace(b"0,1", b"1,1", 1))
                require(replay().returncode != 0, "Tamper accepted")
                return initial.stdout.strip(), final.stdout.strip()

        with app.run(detach=True):
            handle = leader.spawn()
            print(app.app_id, handle.object_id, flush=True)
            return handle.get()
