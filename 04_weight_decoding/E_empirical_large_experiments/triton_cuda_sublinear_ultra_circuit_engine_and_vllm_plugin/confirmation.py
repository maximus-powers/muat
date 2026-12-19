"""Single-use held-out confirmation coordinator for Study 48."""

from __future__ import annotations

import concurrent.futures
import gzip
import hmac
import json
import os
import threading
from pathlib import Path
from typing import Any

import modal

import custody
from freeze import distributions
import score_frozen as score
from grid import PARTITIONS, PRICE
from metrics import JOBS, Row, canonical, integer, need, parse, sha

INPUTS = Path("/inputs")
LEDGER = Path("/production")
AUDIT = Path("/audit")
TRANSPORT = Path("/transport")
TRANSPORT_VOL = "muat-study48-stage2-transport-v2"
REGISTRY_NAME = "muat-study48-stage2-once-v2"


def register(
    app: modal.App, chip: str, kind: str, runtime: Row, transport: modal.Volume
) -> Any:
    gpu = f"{chip}:{PARTITIONS[chip]}" if kind == "layout" else chip
    source = modal.Volume.from_name(score.VOLUME).with_mount_options(read_only=True)
    image = runtime["serving" if kind == "serving" else "cuda"]["image"]
    files = runtime["dist"]

    @app.function(
        image=modal.Image.from_id(image),
        gpu=gpu,
        name=f"{chip}-{kind}",
        serialized=True,
        include_source=False,
        volumes={"/inputs": source, "/transport": transport},
        cpu=4,
        memory=16384,
        timeout=2400,
        retries=0,
        max_containers=4 if kind == "kernels" else 1,
        single_use_containers=True,
        block_network=True,
    )
    def run(execution: str, job: str, code: dict[str, str]) -> dict[str, str | int]:
        import hashlib
        import os
        import subprocess
        import sys
        import tempfile
        from pathlib import Path

        if (
            not execution.startswith("in-")
            or "/" in execution
            or ".." in execution
            or "/" in job
            or ".." in job
        ):
            raise ValueError("transport path")
        os.environ.update(
            TORCHINDUCTOR_COMPILE_THREADS="2",
            OMP_NUM_THREADS="2",
            VLLM_WORKER_MULTIPROC_METHOD="spawn",
            VLLM_USE_V1="1",
            VLLM_ENABLE_V1_MULTIPROCESSING="0",
            PIP_NO_INDEX="1",
        )
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            for filename, digest in files.items():
                raw = (Path("/inputs") / filename).read_bytes()
                if hashlib.sha256(raw).hexdigest() != digest:
                    raise ValueError("distribution identity")
                (base / Path(filename).name).write_bytes(raw)
            for filename, script in code.items():
                (base / filename).write_text(script)
            install = [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-deps",
                "--no-build-isolation",
            ]
            if kind == "serving":
                subprocess.run(
                    [*install, *base.glob("behavioral*.whl"), *base.glob("*.tar.gz")],
                    check=True,
                )
                subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        "import weight_decoding; assert weight_decoding.__version__=='1.1.0'",
                    ],
                    check=True,
                )
            subprocess.run(
                [*install, "--force-reinstall", *base.glob("*.whl")], check=True
            )
            output = base / "record.json"
            subprocess.run(
                [
                    sys.executable,
                    str(base / "worker.py"),
                    "heldout",
                    chip,
                    job,
                    str(output),
                ],
                check=True,
            )
            payload = output.read_bytes()
            digest = hashlib.sha256(payload).hexdigest()
            slot = Path("/transport") / execution
            slot.mkdir(parents=True, exist_ok=True)
            dest = slot / f"{chip}-{job}.json"
            fd = os.open(
                dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600
            )
            with os.fdopen(fd, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            if dest.read_bytes() != payload:
                raise ValueError("transport write")
            transport.commit()
            return {"sha256": digest, "size": len(payload)}

    return run


def dispatch(
    root: Path,
    study: Path,
    workers: dict[tuple[str, str], Any],
    execution: str,
    transport: custody.Volume,
    transport_root: Path = TRANSPORT,
) -> Row:
    need(
        execution.startswith("in-") and "/" not in execution and ".." not in execution,
        "execution identity",
    )
    jobs = [(chip, job) for job in JOBS for chip in PRICE]
    (root / "records").mkdir()
    lock = threading.Lock()

    def evaluate(item: tuple[str, str]) -> tuple[str, Row]:
        chip, job = item
        kind = "kernels" if job.isdecimal() else job
        name = f"{chip}-{job}"
        code = score.confirmation_code(kind, study)
        receipt = workers[chip, kind].spawn(execution, job, code).get()
        need(
            isinstance(receipt, dict)
            and set(receipt) == {"sha256", "size"}
            and isinstance(receipt["sha256"], str)
            and len(receipt["sha256"]) == 64
            and integer(receipt["size"])
            and receipt["size"] > 0,
            "transport receipt",
        )
        with lock:
            transport.reload()
            slot = transport_root / execution
            source = slot / f"{name}.json"
            need(
                slot.is_dir()
                and not slot.is_symlink()
                and source.is_file()
                and not source.is_symlink(),
                "transport file",
            )
            raw = source.read_bytes()
        need(
            len(raw) == receipt["size"] and sha(raw) == receipt["sha256"],
            "transport digest",
        )
        row = parse(raw)
        need(
            row["chip"] == chip and row["job"] == job and row["panel"] == "heldout",
            "worker identity",
        )
        custody.write_once(root, f"records/{name}.json", raw)
        return name, row

    with concurrent.futures.ThreadPoolExecutor(max_workers=15) as executor:
        return dict(executor.map(evaluate, jobs))


def finish(root: Path, volume: custody.Volume, report: Row, runtime: Row) -> str:
    payload = gzip.compress(canonical(report), mtime=0)
    pin = report["binding"]
    hashes = {
        name + ".json": sha(canonical(row)) for name, row in report["records"].items()
    }

    def readback() -> None:
        files = root / "records"
        need(
            not files.is_symlink() and {p.name for p in files.iterdir()} == set(hashes),
            "output inventory",
        )
        for name, digest in hashes.items():
            p = files / name
            need(not p.is_symlink() and sha(p.read_bytes()) == digest, "output hash")

    readback()
    custody.advance(root, volume, 3, dict(binding=pin, records=hashes))
    readback()
    blob, manifest = score.EXPORT
    custody.write_once(root, blob, payload)
    digest = sha(payload)
    checksum = score.sums({blob: digest})
    custody.write_once(root, manifest, checksum)
    volume.commit()
    volume.reload()
    need(
        (root / blob).read_bytes() == payload
        and (root / manifest).read_bytes() == checksum,
        "export readback",
    )
    score.check_export((root / blob).read_bytes(), pin, runtime)
    custody.advance(
        root, volume, 4, dict(binding=pin, kind=report["kind"], sha256=digest)
    )
    need(custody.state(root) == "1/1/1/1/1", "commitment")
    return digest


def coordinate(
    token: str,
    pin: Row,
    workers: dict[tuple[str, str], Any],
    volume: Any,
    transport: Any | None = None,
) -> str:
    study = score.ROOT
    need(score.verify(study)["binding"] == pin, "freeze mismatch")
    runtime = parse((study / "runtime.json").read_bytes())
    custody.authenticate(token, pin, AUDIT)
    distributions(INPUTS, runtime["dist"])
    registry = modal.Dict.from_name(REGISTRY_NAME, create_if_missing=True)
    rec = custody.acquire(
        LEDGER, volume, registry, token, pin, AUDIT, modal.current_input_id() or ""
    )
    custody.advance(LEDGER, volume, 2, dict(**rec, split=score.split()))
    active_transport = (
        transport if transport is not None else modal.Volume.from_name(TRANSPORT_VOL)
    )
    records = dispatch(
        LEDGER, study, workers, str(rec["execution"]), active_transport, TRANSPORT
    )
    board = score.validate(records, "heldout", runtime)
    report = dict(
        **rec, scope=score.SCOPE, kind="production", records=records, scoreboard=board
    )
    return finish(LEDGER, volume, report, runtime)


def launch(token: str) -> str:
    need(
        hmac.compare_digest(token.encode(), custody.TOKEN.encode()),
        "human authorization",
    )
    pin = score.verify()["binding"]
    score.packages(score.ROOT, score.ROOT.parents[2])
    runtime = parse((score.ROOT / "runtime.json").read_bytes())
    app = modal.App("muat48-confirmation", include_source=False)
    volume = modal.Volume.from_name(score.PROD)
    audit = modal.Volume.from_name(score.AUDIT).with_mount_options(read_only=True)
    transport = modal.Volume.from_name(TRANSPORT_VOL, create_if_missing=True)
    workers = {
        (c, k): register(app, c, k, runtime, transport)
        for c in PRICE
        for k in ("kernels", "layout", "serving")
    }
    image = (
        modal.Image.debian_slim(python_version="3.13")
        .env({"PYTHONPATH": "/study", "PYTHONDONTWRITEBYTECODE": "1"})
        .add_local_dir(
            score.ROOT, "/study", ignore=lambda p: bool(set(p.parts) & score.IGNORED)
        )
    )

    @app.function(
        image=image,
        serialized=True,
        include_source=False,
        volumes={
            "/audit": audit,
            "/production": volume,
            "/transport": transport.with_mount_options(read_only=True),
            str(INPUTS): modal.Volume.from_name(score.VOLUME).with_mount_options(
                read_only=True
            ),
        },
        max_containers=1,
        timeout=86400,
        cpu=4,
        memory=8192,
        retries=0,
        single_use_containers=True,
    )
    def coordinator(authorization: str, binding: Row) -> str:
        from confirmation import TRANSPORT_VOL, coordinate

        remote_volume = modal.Volume.from_name(score.PROD)
        remote_transport = modal.Volume.from_name(TRANSPORT_VOL)
        return coordinate(
            authorization, binding, workers, remote_volume, remote_transport
        )

    with app.run(detach=True):
        return str(
            json.dumps(
                {
                    "fc_id": str(coordinator.spawn(token, pin).object_id),
                    "app_id": str(app.app_id),
                }
            )
        )


if __name__ == "__main__":
    print(launch(os.environ.get("MUAT_CONFIRMATION", "")))
