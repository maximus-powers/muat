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
    # Exercise this checkout, even when the historical volume contains an
    # older copy of the scorer. No production mount is needed.
    root = Path(__file__).resolve().parent
    with modal.Volume.ephemeral() as inputs:
        with inputs.batch_upload() as batch:
            for module in ("smoke.py", "score_frozen.py", "custody.py"):
                batch.put_file(root / module, f"/stage1/smoke/{module}")
            for dist in (
                "02_behavioral_fingerprinting/behavioral-fingerprinting",
                "03_behavioral_algebra/behavioral-algebra",
                "04_weight_decoding/weight-decoding",
            ):
                target = f"/stage1/packages/{dist}"
                for name in ("pyproject.toml", "README.md"):
                    batch.put_file(root.parents[2] / dist / name, f"{target}/{name}")
                for folder in ("configs", "src"):
                    batch.put_directory(
                        root.parents[2] / dist / folder, f"{target}/{folder}"
                    )
        smoke_test(image, inputs)
