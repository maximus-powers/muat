"""Detached, single-use execution. The only supported launch entry point."""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import gzip
import hashlib
import tempfile
from pathlib import Path
from typing import Any

import modal

import custody
import development
import gpu
import prepare
import score_frozen as score
from metrics import ROSTER, Row, canonical, load, need, parse, sha
from panels import PANELS

PRE = Path("/pre/prestage_v1")
MU = Path("/mu/muat_v1")
LEDGER = Path("/production")
AUDIT = Path("/audit")
ROOT = Path("/study")


def source_check(study: Path, dev: Row) -> str:
    pre = development.inventory(PRE / "SHA256SUMS", development.PRE, 852)
    development.inventory(MU / "SHA256SUMS", development.MU, 659)
    need(
        sha(Path("/atlas/bundle/manifest.json").read_bytes())
        == load(study / "donor_provenance.json")["atlas_bundle_sha256"],
        "atlas",
    )
    for name, h in pre.items():
        if name.startswith("reference/") or name == "tools/project.py":
            need(sha((PRE / name).read_bytes()) == h, name)
    script = gpu.engine((MU / "tools/retention_v1.py").read_text())
    need(sha(script.encode()) == score.RUNNER, "unexercised engine")
    files: list[tuple[Path, str]] = []
    for arm in ROSTER:
        volume, sub, _, _ = gpu.topology(arm)
        base = PRE if volume == gpu.PRE else MU
        inv = (base / "inventories" / (arm + ".json")).read_bytes()
        need(sha(inv) == dev["inventory"][arm]["inventory_sha256"], arm)
        directory = base.parent / sub.lstrip("/")
        checks = parse(inv)["sha256"]
        need(
            {f.name for f in directory.iterdir() if f.is_file()} == set(checks),
            "checkpoint files",
        )
        files.extend((directory / k, v) for k, v in checks.items())

    def check(item: tuple[Path, str]) -> None:
        path, h = item
        with path.open("rb") as stream:
            need(hashlib.file_digest(stream, "sha256").hexdigest() == h, path.name)

    with futures.ThreadPoolExecutor(8) as pool:
        list(pool.map(check, files))
    return script


def schedule(
    workers: dict[tuple[str, str], Any],
    directory: Path,
    script: str,
    queue: Any,
    dev: Row,
    volume: Any,
) -> Row:
    pending = [
        (a, g)
        for a in sorted(ROSTER, key=lambda a: -gpu.topology(a)[3])
        for g in PANELS
    ]
    payload = {g: (directory / (g + ".zip")).read_bytes() for g in PANELS}
    running: dict[futures.Future[bytes], tuple[str, str, int]] = {}
    hashes = {}
    remaining = 10
    (LEDGER / "records").mkdir()
    with futures.ThreadPoolExecutor(10) as pool:
        while pending or running:
            for a, g in pending.copy():
                cost = gpu.topology(a)[3]
                if cost > remaining:
                    continue
                remaining -= cost
                pending.remove((a, g))
                fn = workers[a, gpu.GROUPS[g]]
                job = pool.submit(
                    gpu.collect, fn, queue, a, g, "heldout", script, payload[g]
                )
                running[job] = (a, g, cost)
            done, _ = futures.wait(running, return_when=futures.FIRST_COMPLETED)
            for job in done:
                arm, group, cost = running.pop(job)
                remaining += cost
                r = parse(job.result())
                r["execution"]["inventory_sha256"] = dev["inventory"][arm][
                    "inventory_sha256"
                ]
                filename = f"records/{arm}.{group}.json"
                raw = canonical(r)
                custody.write_once(LEDGER, filename, raw)
                hashes[filename] = sha(raw)
            volume.commit()
    return hashes


def assemble(root: Path, rec: Row, prepared: Row, hashes: Row) -> Row:
    arms: Row = {a: {} for a in ROSTER}
    need(
        set(hashes) == {"records/" + p.name for p in (root / "records").iterdir()}
        and len(hashes) == len(ROSTER) * len(PANELS),
        "record inventory",
    )
    for a in ROSTER:
        for g in PANELS:
            name = f"records/{a}.{g}.json"
            raw = (root / name).read_bytes()
            need(sha(raw) == hashes[name], "worker digest")
            arms[a][g] = parse(raw)
    return dict(**rec, **prepared, arms=arms, kind="production")


def coordinate(
    token: str,
    pin: Row,
    workers: dict[tuple[str, str], Any],
    volume: Any,
    readback: Any,
) -> str:
    dev, current = score.inspect(ROOT)
    need(
        pin == current and not any((ROOT / k).exists() for k in score.EXTRA),
        "sealed freeze",
    )
    custody.authenticate(token, pin, AUDIT)
    volume.reload()
    need(custody.state(LEDGER) == "0/0/0/0/0", "spent")
    script = source_check(ROOT, dev)
    registry = modal.Dict.from_name("muat-study47-stage2-once", create_if_missing=True)
    rec = custody.acquire(
        LEDGER, volume, registry, token, pin, AUDIT, modal.current_input_id() or ""
    )
    custody.advance(
        LEDGER, volume, 2, dict(**rec, roster=list(ROSTER), groups=list(PANELS))
    )
    with tempfile.TemporaryDirectory() as tmp, modal.Queue.ephemeral() as channel:
        base = Path(tmp)
        prepared = prepare.inputs(ROOT, PRE, base, dev)
        hashes = schedule(workers, base, script, channel, dev, volume)
    custody.advance(LEDGER, volume, 3, dict(**rec, records=hashes, inputs=prepared))
    receipt = assemble(LEDGER, rec, prepared, hashes)
    score.heldout(ROOT, receipt, dev, pin)
    blob = gzip.compress(canonical(receipt), mtime=0)
    need(len(blob) < score.LIMIT, "export size")
    digest = sha(blob)
    custody.write_once(LEDGER, score.EXPORT, blob)
    custody.write_once(LEDGER, score.SUM, score.lines({score.EXPORT: digest}))
    volume.commit()
    need(readback.remote(pin) == digest, "independent mount readback")
    custody.advance(LEDGER, volume, 4, dict(**rec, sha256=digest))
    need(custody.state(LEDGER) == "1/1/1/1/1", "final state")
    return digest


def audit_output(root: Path, study: Path, pin: Row) -> str:
    dev, current = score.inspect(study)
    need(
        pin == current and custody.state(root) in ("1/1/1/1/0", "1/1/1/1/1"),
        "readback identity",
    )
    rec = load(root / custody.STEPS[0])
    output = load(root / custody.STEPS[3])
    need(
        load(root / custody.STEPS[1])
        == dict(**rec, authorization_sha256=sha(custody.TOKEN.encode()))
        and load(root / custody.STEPS[2])
        == dict(**rec, roster=list(ROSTER), groups=list(PANELS))
        and all(output[k] == v for k, v in rec.items()),
        "custody chain",
    )
    receipt = assemble(root, rec, output["inputs"], output["records"])
    blob = (root / score.EXPORT).read_bytes()
    need(
        (root / score.SUM).read_bytes() == score.lines({score.EXPORT: sha(blob)})
        and gzip.decompress(blob) == canonical(receipt),
        "readback bytes",
    )
    score.heldout(study, receipt, dev, pin)
    return sha(blob)


def launch(token: str) -> str:
    _, pin = score.inspect(score.ROOT)
    need(not any((score.ROOT / k).exists() for k in score.EXTRA), "already exported")
    development.packages(score.ROOT, score.ROOT.parents[2])
    app = modal.App("muat47-confirmation")
    images = load(score.ROOT / "images.json")
    workers = {
        (a, k): gpu.register(app, a, k, images[k]) for a in ROSTER for k in images
    }
    volume = modal.Volume.from_name(gpu.PROD)
    mounts: dict[Any, Any] = {
        k: modal.Volume.from_name(name).with_mount_options(read_only=True)
        for k, name in {
            "/audit": gpu.AUDIT,
            "/pre": gpu.PRE,
            "/mu": gpu.MU,
            "/atlas": gpu.ATLAS,
        }.items()
    }
    image = (
        modal.Image.debian_slim(python_version="3.13")
        .pip_install(
            "datasets==4.8.5",
            "xxhash==3.5.0",
            "pyarrow==26.0.1",
            "numpy==2.5.5",
            "huggingface-hub==1.33.0",
        )
        .env(
            {
                "PYTHONPATH": "/study",
                "PYTHONDONTWRITEBYTECODE": "1",
                "HF_HUB_DISABLE_XET": "1",
                "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            }
        )
        .add_local_dir(
            score.ROOT, "/study", ignore=lambda p: bool(set(p.parts) & score.CACHES)
        )
    )

    @app.function(
        serialized=True,
        include_source=False,
        image=image,
        volumes={"/production": volume.with_mount_options(read_only=True)},
        block_network=True,
        timeout=7200,
        retries=0,
        single_use_containers=True,
    )
    def readback(binding: dict[str, Any]) -> str:
        from confirmation import audit_output, LEDGER, ROOT

        return audit_output(LEDGER, ROOT, binding)

    @app.function(
        serialized=True,
        include_source=False,
        image=image,
        volumes={**mounts, "/production": volume},
        secrets=[modal.Secret.from_name("zeno-hf-token")],
        cpu=8,
        memory=32768,
        max_containers=1,
        single_use_containers=True,
        timeout=86400,
        retries=0,
    )
    def coordinator(authorization: str, binding: dict[str, Any]) -> str:
        from confirmation import coordinate

        return coordinate(authorization, binding, workers, volume, readback)

    with app.run(detach=True):
        fc = coordinator.spawn(token, pin)
        return str(fc.object_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--token", required=True)
    print(launch(parser.parse_args().token))
