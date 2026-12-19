"""Send a pinned checkout's sources to ephemeral, offline GPU processes."""

from __future__ import annotations

import sys
from typing import Any

import modal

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
tar czf - 0*/[a-z]*-*/src/ 04_weight_decoding/D_reproduced_medium_experiments/from_scratch_multiresolution_whole_model_scaling_laws/*.py
"""
    p = sb.exec("bash", "-c", command, text=False)
    data: bytes = p.stdout.read()
    if p.wait():
        raise RuntimeError(p.stderr.read())
    return data


def register(app: Any, image: str, volume: Any) -> Any:
    @app.function(  # type: ignore[untyped-decorator]
        name="measure_" + image,
        serialized=True,
        include_source=False,
        image=modal.Image.from_id(IMAGES[image]),
        gpu=["L40S", "L4"],
        cpu=4,
        memory=32768,
        volumes={"/out": volume},
        timeout=1800,
        block_network=True,
        max_containers=20,
        buffer_containers=0,
        retries=0,
        scaledown_window=30,
    )
    def job(bundle: bytes, task: str, name: str) -> dict[str, Any]:
        import hashlib
        import io
        import os
        import subprocess
        import tarfile
        import time
        from pathlib import Path

        import modal

        root = Path("/tmp") / modal.current_input_id().replace(":", "-")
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
        work = Path("/out/logs") / name / task
        work.mkdir(parents=True, exist_ok=True)
        logfile = work / (modal.current_input_id() + ".log")
        start = time.time()
        script = "synthesis.py" if task == "print" else "evaluate.py"
        with logfile.open("w") as f:
            f.write(
                f"{env['MODAL_IMAGE_ID']} {hashlib.sha256(bundle).hexdigest()} {start}\n"
            )
            f.flush()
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
        volume.commit()
        return dict(
            task=task,
            arm=name,
            rc=rc,
            log=str(logfile),
            tail=logfile.read_text(errors="replace")[-1200:],
        )

    return job


def main(sandbox: str, jobs: list[str]) -> None:
    app = modal.App("muat-s51-development")
    volume = modal.Volume.from_name(VOLUME)
    bundle = payload(sandbox)
    if not 1 <= len(jobs) <= 24 or len(set(jobs)) != len(jobs):
        raise ValueError("Use unique jobs, up to 24 per batch")
    requests = []
    for key in jobs:
        task, name = key.split(":")
        if (
            not name
            or not name.replace("-", "").replace(".", "").isalnum()
            or task
            not in {
                "print",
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
            "code"
            if task in ("mbpp", "humaneval")
            else "light"
            if task == "math_500"
            else "lm"
        )
        requests.append((engine, task, name))
    functions = {
        key: register(app, key, volume) for key in sorted({r[0] for r in requests})
    }
    with app.run(detach=True):
        print(app.app_id, [f.object_id for f in functions.values()], flush=True)
        calls = [functions[e].spawn(bundle, t, n) for e, t, n in requests]
        failed = 0
        for call in calls:
            try:
                report = call.get()
                failed += int(report["rc"] != 0)
                print(report, flush=True)
            except Exception as exc:
                print(str(exc)[-1000:], flush=True)
                failed += 1
        if failed:
            raise RuntimeError(f"{failed} jobs failed")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
