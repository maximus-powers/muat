"""Single-use confirmation. Only the coordinator can write the production ledger."""

from __future__ import annotations
import concurrent.futures
import gzip
import hmac
import os
from pathlib import Path
from typing import Any
import modal
import custody
import score_frozen as score
from grid import PARTITIONS, PRICE
from metrics import JOBS, Row, canonical, need, parse, sha

LEDGER = Path("/production")
AUDIT = Path("/audit")


def register(app: modal.App, chip: str, kind: str, runtime: Row) -> Any:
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
        volumes={"/inputs": source},
        cpu=4,
        memory=16384,
        timeout=2400,
        retries=0,
        max_containers=4 if kind == "kernels" else 1,
        single_use_containers=True,
        block_network=True,
    )
    def run(job: str, code: dict[str, str]) -> bytes:
        import hashlib
        import os
        import subprocess
        import sys
        import tempfile
        from pathlib import Path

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
            return output.read_bytes()

    return run


def dispatch(root: Path, study: Path, workers: dict[tuple[str, str], Any]) -> Row:
    bundle = score.unpack((study / "development.json.gz").read_bytes())
    jobs = [(chip, job) for job in JOBS for chip in PRICE]
    (root / "records").mkdir()

    def evaluate(item: tuple[str, str]) -> tuple[str, Row]:
        chip, job = item
        kind = "kernels" if job.isdecimal() else job
        name = f"{chip}-{job}"
        prefix = next(
            Path(path).parent / "code"
            for path in bundle["records"]
            if Path(path).stem == name
        )
        code = {
            Path(p).name: v
            for p, v in bundle["sources"].items()
            if Path(p).parent == prefix
        }
        raw = workers[chip, kind].spawn(job, code).get()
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
    token: str, pin: Row, workers: dict[tuple[str, str], Any], volume: Any
) -> str:
    study = Path("/study")
    need(score.verify(study)["binding"] == pin, "freeze mismatch")
    runtime = parse((study / "runtime.json").read_bytes())
    custody.authenticate(token, pin, AUDIT)
    registry = modal.Dict.from_name("muat-study48-stage2-once", create_if_missing=True)
    rec = custody.acquire(
        LEDGER, volume, registry, token, pin, AUDIT, modal.current_input_id() or ""
    )
    custody.advance(LEDGER, volume, 2, dict(**rec, split=score.split()))
    records = dispatch(LEDGER, study, workers)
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
    workers = {
        (c, k): register(app, c, k, runtime)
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
        volumes={"/audit": audit, "/production": volume},
        max_containers=1,
        timeout=86400,
        cpu=4,
        memory=8192,
        retries=0,
        single_use_containers=True,
    )
    def coordinator(authorization: str, binding: Row) -> str:
        from confirmation import coordinate

        return coordinate(authorization, binding, workers, volume)

    with app.run(detach=True):
        return str(coordinator.spawn(token, pin).object_id)


if __name__ == "__main__":
    print(launch(os.environ.get("MUAT_CONFIRMATION", "")))
