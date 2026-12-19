"""Modal dispatch shared by the two-row selection check and confirmation."""

from __future__ import annotations

import hashlib
import json
import zlib
from typing import Any

import modal

PRE = "muat-study47-clean-flagship-vol"
MU = "muat-study47-stage1-muat-vol"
ATLAS = "muat-study46-omnimodal-160k-atlas-vol"
PROD = "muat-study47-stage2-prod-vol"
AUDIT = "muat-study47-independent-audit"
TEMPLATE = "83f3da3c9191f9468042762515a1d2454717fa5b20593fbaa8d0fcfc921dc6d5"
GROUPS = {
    "lm": "lm",
    "light": "light",
    "live": "live",
    "bigcodebench": "code",
    "mbpp": "code",
    "humaneval": "code",
    "retention": "lm",
}


def engine(template: str) -> str:
    """Keep upstream inference, stops, CLI settings and judges byte-for-byte."""
    if hashlib.sha256(template.encode()).hexdigest() != TEMPLATE:
        raise ValueError("Evaluator drift")
    start = template.index("assert digest(base/'offline/sha256.json')")
    template = template[:start] + template[template.index("model='/model'", start) :]
    edits = {
        "assert part in ('smoke','selection','calibration')": "assert part in ('selection','heldout') and __debug__",
        "data=base/'offline'/part": "data=Path('/tmp/panel')",
        "assert {hashlib.sha256(s.encode()).hexdigest() for s in problems}==set(lookup)": "problems=[s for s in problems if hashlib.sha256(s.encode()).hexdigest() in lookup]\n        assert len(problems)==len(lookup)",
        "vals[sorted(lookup.values())[idx]]=float(val)": "assert 0<=idx<len(lookup) and sorted(lookup.values())[idx] not in vals\n            vals[sorted(lookup.values())[idx]]=float(val)",
        "rows=pq.read_table(path).to_pylist()": "rows=pq.read_table(path).to_pylist()\n        assert len(rows)==len(lookup)",
    }
    for old, new in edits.items():
        if template.count(old) != 1:
            raise ValueError(old)
        template = template.replace(old, new)
    return template


def topology(arm: str) -> tuple[str, str, str, int]:
    base, kind, method = arm.partition("-")
    if not kind:
        volume, path = PRE, "/prestage_v1/weights/"
    elif method in ("ties", "moe"):
        volume, path = PRE, "/prestage_v1/compiled/"
    else:
        volume, path = MU, "/muat_v1/compiled/"
    if base == "32B" and method in ("moe", "ties"):
        raise ValueError("Ineligible reference")
    tp = 2 if base == "32B" else 1
    gpu = (
        "A100-80GB:2"
        if tp == 2
        else "A100-80GB"
        if arm.startswith(("7B-C", "7B-moe"))
        else "L40S"
    )
    return volume, path + arm, gpu, tp


def register(app: modal.App, arm: str, key: str, image: str) -> Any:
    volume, sub, gpu, tp = topology(arm)
    model = modal.Volume.from_name(volume).with_mount_options(
        read_only=True, sub_path=sub
    )

    @app.function(
        name="panel_" + arm.replace("-", "_") + "_" + key,
        image=modal.Image.from_id(image),
        volumes={"/model": model},
        serialized=True,
        include_source=False,
        block_network=True,
        gpu=gpu,
        cpu=5,
        memory=98304 if tp == 2 else 32768,
        single_use_containers=True,
        retries=0,
        timeout=14400,
        scaledown_window=2,
    )
    def worker(
        group: str,
        split: str,
        script: str,
        bundle: bytes,
        binding: str,
        channel: Any,
        ticket: Any,
    ) -> tuple[int, str]:
        import hashlib
        import json
        import modal
        import os
        import subprocess
        import zlib
        import io
        import zipfile
        from pathlib import Path

        if os.environ["MODAL_IMAGE_ID"] != image or any(
            os.getenv(k) for k in ("GITHUB_TOKEN", "HF_TOKEN")
        ):
            raise RuntimeError("Worker identity")
        if hashlib.sha256(bundle).hexdigest() != binding:
            raise ValueError("Panel commitment")
        if not ticket.put("started", modal.current_input_id(), skip_if_exists=True):
            raise RuntimeError("Worker redelivery")
        directory = Path("/tmp/panel")
        directory.mkdir()
        with zipfile.ZipFile(io.BytesIO(bundle)) as z:
            z.extractall(directory)
        Path("/tmp/eval47.py").write_text(script)
        env = dict(
            PATH="/opt/upstream/bin:" + os.environ["PATH"],
            PYTHONPATH="/opt/study:/opt/lcb",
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
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONHASHSEED="0",
        )
        if arm.startswith("32B-C"):
            env["USE_HUB_KERNELS"] = "NO"
        for name in (
            "LD_LIBRARY_PATH",
            "CUDA_VISIBLE_DEVICES",
            "HOME",
            "LANG",
            "NVIDIA_VISIBLE_DEVICES",
            "CUDA_HOME",
        ):
            if name in os.environ:
                env[name] = os.environ[name]
        log = Path("/tmp/worker.log")
        with log.open("wb") as stream:
            rc = subprocess.run(
                [
                    "/opt/upstream/bin/python",
                    "/tmp/eval47.py",
                    arm,
                    split,
                    group,
                    str(tp),
                    "1",
                ],
                env=env,
                cwd="/tmp",
                stdout=stream,
                stderr=subprocess.STDOUT,
                timeout=13900,
            ).returncode
        if rc:
            detail = (
                log.read_text(errors="replace")[-2000:]
                if split == "selection"
                else "sealed"
            )
            raise RuntimeError((arm, group, rc, detail))
        record = json.loads(Path("/tmp/record.json").read_bytes())
        record["execution"] = dict(
            image_id=image,
            gpu=gpu,
            block_network=True,
            checkpoint_mount=sub,
            task=modal.current_input_id(),
            runner_sha256=hashlib.sha256(script.encode()).hexdigest(),
            panel_sha256=binding,
        )
        if (directory / "code_ids.json").exists():
            native = json.loads((directory / "code_ids.json").read_bytes())
            (task,) = record["scores"]
            record["native_ids"] = native[task]
        payload = zlib.compress(
            json.dumps(
                record, sort_keys=True, allow_nan=False, separators=(",", ":")
            ).encode(),
            9,
        )
        chunks = [payload[i : i + 8192] for i in range(0, len(payload), 8192)]
        channel.put_many(chunks, partition=arm + "." + group)
        return len(chunks), hashlib.sha256(payload).hexdigest()

    return worker


def collect(
    fn: Any, channel: Any, arm: str, group: str, split: str, script: str, bundle: bytes
) -> bytes:
    binding = hashlib.sha256(bundle).hexdigest()
    with modal.Dict.ephemeral() as ticket:
        fc = fn.spawn(group, split, script, bundle, binding, channel, ticket)
        count, digest = fc.get()
        started = ticket.get("started")
    if not 0 < count < 512:
        raise ValueError("Invalid packet count")
    chunks: list[bytes] = []
    while len(chunks) < count:
        batch = channel.get_many(
            count - len(chunks), partition=arm + "." + group, timeout=120
        )
        if not batch:
            raise ValueError("Short read")
        chunks.extend(batch)
    raw = b"".join(chunks)
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Output transfer")
    record = json.loads(zlib.decompress(raw))
    if (
        record["arm"],
        record["group"],
        record["split"],
        record["execution"]["panel_sha256"],
    ) != (arm, group, split, binding):
        raise ValueError("Worker identity")
    if not started or record["execution"]["task"] != started:
        raise ValueError("Execution ticket")
    record["execution"]["call"] = fc.object_id
    return (
        json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode()


def smoke(driver: str, folder: str, groups: list[str]) -> None:
    """Only orchestrate. The CPU sandbox owns all files including results."""
    import concurrent.futures

    sb = modal.Sandbox.from_id(driver)

    def fetch(name: str) -> bytes:
        return bytes(sb.filesystem.read_bytes(folder + "/" + name))

    images = json.loads(fetch("images.json"))
    app = modal.App("muat47-selection")
    script = engine(sb.filesystem.read_text("/mu/muat_v1/tools/retention_v1.py"))
    workers = {
        k: register(app, "3B", k, images[k]) for k in {GROUPS[g] for g in groups}
    }

    def run(g: str) -> None:
        data = collect(
            workers[GROUPS[g]], queue, "3B", g, "selection", script, fetch(g + ".zip")
        )
        sb.filesystem.write_bytes(data, folder + "/" + g + ".json")
        print(g, len(data), hashlib.sha256(data).hexdigest(), flush=True)

    with (
        app.run(),
        modal.Queue.ephemeral() as queue,
        concurrent.futures.ThreadPoolExecutor(max_workers=7) as pool,
    ):
        futures = [pool.submit(run, g) for g in groups]
        for future in concurrent.futures.as_completed(futures):
            if future.exception():
                print(str(future.exception())[-2400:], flush=True)
        for future in futures:
            future.result()
