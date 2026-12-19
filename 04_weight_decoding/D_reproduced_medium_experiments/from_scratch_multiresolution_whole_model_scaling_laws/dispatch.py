"""Send a pinned checkout's sources to ephemeral, offline GPU processes."""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import modal

TRANSPORT_ROOT = "/transport"
TRANSPORT = "muat-study51-confirmation-transport"
VOLUME = "muat-study51-from-scratch-truth-test-vol"
IMAGES = {
    "lm": "im-fQI58kak3cVLYMdxRjll02",
    "light": "im-islwb6nRREovzjrKoq9ha8",
    "code": "im-89rmc2z7trTzf4dV9Z9B30",
}


def payload(sandbox: str) -> bytes:
    sb = modal.Sandbox.from_id(sandbox)
    command = """set -e
cd /workspace/repo
python3 -B -S -c 'import sys,pathlib;sys.path.insert(0,"04_weight_decoding/D_reproduced_medium_experiments/from_scratch_multiresolution_whole_model_scaling_laws");import score_frozen;score_frozen.packages(score_frozen.ROOT,pathlib.Path.cwd())'
tar czf - 0*/[a-z]*-*/src/ 04_weight_decoding/D_reproduced_medium_experiments/from_scratch_multiresolution_whole_model_scaling_laws/*.py 04_weight_decoding/D_reproduced_medium_experiments/from_scratch_multiresolution_whole_model_scaling_laws/inventory.json
"""
    p = sb.exec("bash", "-c", command, text=False)
    data: bytes = p.stdout.read()
    if p.wait():
        raise RuntimeError(p.stderr.read())
    return data


def register(
    app: Any, image: str, mounts: dict[str, Any], *, sealed: bool = False
) -> Any:
    """Mount handles belong to the function specification, never the serialized job."""

    @app.function(  # type: ignore[untyped-decorator]
        name="measure_" + image,
        serialized=True,
        include_source=False,
        image=modal.Image.from_id(IMAGES["lm" if image == "audit" else image]),
        gpu=None if image == "audit" else ["L40S", "L4"],
        cpu=4,
        memory=32768,
        volumes=mounts,
        timeout=5400,
        block_network=True,
        max_containers=6,
        buffer_containers=0,
        retries=0,
        scaledown_window=30,
    )
    def job(
        bundle: bytes, task: str, name: str, expected_panel: str = ""
    ) -> dict[str, Any] | str:
        import hashlib
        import io
        import os
        import subprocess
        import tarfile
        import time
        from pathlib import Path

        import modal

        input_id = modal.current_input_id()
        if not input_id:
            raise RuntimeError("Missing worker input identity")
        root = Path("/tmp") / input_id.replace(":", "-")
        root.mkdir()
        with tarfile.open(fileobj=io.BytesIO(bundle)) as archive:
            archive.extractall(root, filter="data")
        (study,) = root.glob("04*/D*/from_scratch_multiresolution_*")
        paths = [str(x) for x in root.glob("0*/*/src")]
        meta = root / "weight_decoding-1.1.0.dist-info"
        meta.mkdir()
        (meta / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: weight-decoding\nVersion: 1.1.0\n"
        )
        (meta / "entry_points.txt").write_text(
            "[vllm.general_plugins]\nweight_decoding_ultra_circuit = weight_decoding.vllm_ultra_circuit_plugin:register\n"
        )
        env = dict(
            os.environ,
            PATH="/opt/upstream/bin:" + os.environ["PATH"],
            PYTHONPATH=":".join([str(root), *paths, "/opt/study"]),
            PYTHONDONTWRITEBYTECODE="1",
            HF_HUB_OFFLINE="1",
            HF_DATASETS_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            HF_HUB_DISABLE_XET="1",
            VLLM_NO_USAGE_STATS="1",
            VLLM_USE_V1="1",
            NLTK_DATA="/opt/upstream/nltk_data",
            TIKTOKEN_CACHE_DIR="/opt/upstream/tiktoken",
            OMP_NUM_THREADS="2",
            TOKENIZERS_PARALLELISM="false",
            PYTHONHASHSEED="0",
        )
        work = root / "results" if sealed else Path("/out/logs") / name / task
        work.mkdir(parents=True, exist_ok=True)
        logfile = work / (input_id + ".log")
        start = time.time()
        script = {
            "print": "synthesis.py",
            "corpus": "corpus.py",
            "train": "train.py",
            "generate": "generate.py",
            "audit": "audit.py",
        }.get(task, "evaluate.py")
        if sealed:
            if not expected_panel or name != "closed":
                raise ValueError("Missing sealed binding")
            env["PANEL_COMMITMENT"] = expected_panel
            script = "sealed.py"
        with logfile.open("w") as f:
            f.write(
                f"{env['MODAL_IMAGE_ID']} {hashlib.sha256(bundle).hexdigest()} {start}\n"
            )
            f.flush()
            if image != "audit":
                subprocess.run(
                    ["nvidia-smi", "--query-gpu=name,uuid", "--format=csv"], stdout=f
                )
            rc = subprocess.run(
                ["/opt/upstream/bin/python", "-u", str(study / script), name, task],
                cwd=work,
                env=env,
                stdout=f,
                stderr=subprocess.STDOUT,
            ).returncode
            f.write(f"\nexit={rc} finish={time.time()}\n")
        if sealed:
            if rc:
                raise RuntimeError("Confirmation worker failed")
            # This worker cannot use object storage. Only a digest crosses the RPC.
            raw = (work / "receipt.json").read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            with (Path(TRANSPORT_ROOT) / (digest + ".json")).open("xb") as stream:
                stream.write(raw)
            modal.Volume.from_name(TRANSPORT).commit()
            return digest
        modal.Volume.from_name(VOLUME).commit()
        return dict(
            task=task,
            arm=name,
            rc=rc,
            log=str(logfile),
            tail=logfile.read_text(errors="replace")[-1200:],
        )

    return job


def main(sandbox: str, jobs: list[str], window: int = 6) -> None:
    if not 1 <= window <= 6:
        raise ValueError("Worker window")
    app = modal.App("muat-s51-development")
    mounts = {
        "/out": modal.Volume.from_name(VOLUME),
        "/atlas": modal.Volume.from_name(
            "muat-study46-omnimodal-160k-atlas-vol"
        ).with_mount_options(read_only=True),
        "/hyper": modal.Volume.from_name(
            "muat-study49-omnimodal-160k-hypernet-vol"
        ).with_mount_options(read_only=True),
    }
    bundle = payload(sandbox)
    if not 1 <= len(jobs) or len(set(jobs)) != len(jobs):
        raise ValueError("Use unique jobs")
    requests = []
    for key in jobs:
        task, name = key.split(":")
        if (
            not name
            or not name.replace("-", "").replace(".", "").isalnum()
            or task
            not in {
                "print",
                "corpus",
                "train",
                "generate",
                "audit",
                "retention",
                "induction",
                "mmlu_pro",
                "leaderboard_bbh",
                "minerva_math",
                "gsm8k",
                "ifeval",
                "math_500",
                "humaneval",
                "mbpp",
            }
        ):
            raise ValueError("Invalid development job")
        engine = (
            "audit"
            if task == "audit"
            else "code"
            if task in ("mbpp", "humaneval")
            else "light"
            if task == "math_500"
            else "lm"
        )
        requests.append((engine, task, name))
    functions = {
        key: register(app, key, mounts) for key in sorted({r[0] for r in requests})
    }
    with app.run(detach=True):
        print(app.app_id, [f.object_id for f in functions.values()], flush=True)

        def execute(request: tuple[str, str, str]) -> int:
            engine, task, name = request
            try:
                report = functions[engine].spawn(bundle, task, name).get()
                print(report if report["rc"] else (name, task, "OK"), flush=True)
                return int(report["rc"] != 0)
            except Exception as exc:
                print(name, task, str(exc)[-1000:], flush=True)
                return 1

        with ThreadPoolExecutor(window) as pool:
            failed = sum(pool.map(execute, requests))
        if failed:
            raise RuntimeError(f"{failed} jobs failed")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
