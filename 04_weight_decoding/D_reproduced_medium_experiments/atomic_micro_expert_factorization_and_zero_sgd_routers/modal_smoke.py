from pathlib import Path
from typing import Any

import modal


def mount_code() -> Path:
    import shutil
    import subprocess
    import sys

    root = Path("/tmp/test_study")
    shutil.copytree("/inputs/stage1/smoke", root)
    shutil.copytree("/inputs/stage1/packages", "/tmp/packages")
    subprocess.run(
        "uv pip install --quiet --system --no-deps /tmp/packages/02*/beh* /tmp/packages/03*/beh* /tmp/packages/04*/weight-*",
        shell=True,
        check=True,
    )
    sys.path.insert(0, str(root))
    return root


def test_worker(job: str, key: str) -> dict[str, Any]:
    root = mount_code()
    from custody import synthetic_worker
    from smoke import fixture_files

    fixture_files(root)
    return synthetic_worker(root, job, key)


def test_coordinator(volume: Any, spool: Any, worker: Any) -> dict[str, Any]:
    root = mount_code()
    from smoke import exercise

    return exercise(root, volume, spool, worker)


def smoke_test(gpu_image: Any, vol: Any) -> None:
    app = modal.App("study43-ephemeral-test")
    with modal.Volume.ephemeral() as cache, modal.Volume.ephemeral() as spool:
        inputs = vol.with_mount_options(read_only=True)
        opts = dict(
            image=gpu_image,
            serialized=True,
            single_use_containers=True,
            nonpreemptible=True,
            retries=0,
            timeout=1800,
        )
        worker = app.function(
            **opts, volumes={"/inputs": inputs}, cpu=1, memory=4096, max_containers=8
        )(test_worker)
        supervisor = app.function(
            **opts,
            volumes={"/inputs": inputs, "/cache": cache, "/spool": spool},
            cpu=2,
            memory=8192,
            max_containers=1,
        )(test_coordinator)
        with modal.enable_output(), app.run(detach=True):
            handle = supervisor.spawn(cache, spool, worker)
            print(handle.object_id, flush=True)
            print(handle.get(), flush=True)


if __name__ == "__main__":
    image = modal.Image.debian_slim(python_version="3.13").uv_pip_install(
        "torch==2.9.0", "scipy==1.16.3", "numpy==2.2.6", "uv"
    )
    smoke_test(image, modal.Volume.from_name("muat-study43-atomic-routers-vol"))
