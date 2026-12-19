"""Recover once under independent approval, or copy the committed export."""

from __future__ import annotations

import argparse
import getpass
import gzip
from collections.abc import Callable
from pathlib import Path
from typing import Any

import modal
from modal_proto.api_pb2 import VOLUME_FS_VERSION_V2

import confirmation
import custody
import development
import gpu
import score_frozen as score
from metrics import Row, canonical, load, need, parse, sha
from stage2_recovery import records

PROD = Path("/prod")
LEDGER = Path("/recovery")
READ_ONLY = {
    str(PROD): records.PROD,
    "/pre": gpu.PRE,
    "/mu": gpu.MU,
    "/audit": records.AUDIT,
    "/review": records.REFEREE,
}
ANCHOR = records.SCOPE + "/commitment"
Read = Callable[[str], bytes]


def regular(path: Path) -> bytes:
    need(path.is_file() and not path.is_symlink(), "missing or linked file")
    return path.read_bytes()


def source(root: Path, pin: Row) -> Row:
    """Read custody metadata and hash all workers before opening any result."""
    prior = pin["production"]
    need(
        custody.state(root) == records.PARTIAL
        and {p.name for p in root.iterdir()} == {*records.CUSTODY, "records"},
        "production state",
    )
    raw = {k: regular(root / k) for k in records.CUSTODY}
    need({k: sha(v) for k, v in raw.items()} == prior["custody"], "production digest")
    output = parse(raw["outputs.json"])
    original = parse(raw["claim.json"])
    hashes = output["records"]
    need(
        raw == records.history(prior, original, output["inputs"], hashes),
        "production history",
    )
    need(
        {f"records/{p.name}" for p in (root / "records").iterdir()} == records.NAMES,
        "record inventory",
    )
    for name in records.NAMES:
        need(sha(regular(root / name)) == hashes[name], "worker digest")
    return output


def prepare_mounts(study: Path, repo: Path, audit: Path, pre: Path, mu: Path) -> None:
    development.packages(study, repo)
    need(sha(regular(audit / "referee.json")) == records.OLD_REFEREE, "original audit")
    development.inventory(pre / "SHA256SUMS", development.PRE, 852)
    development.inventory(mu / "SHA256SUMS", development.MU, 659)
    need(
        sha(gpu.engine(regular(mu / "tools/retention_v1.py").decode()).encode())
        == score.RUNNER,
        "original evaluator",
    )


def assemble(prod: Path, output: Row, rec: Row) -> Row:
    """Only after the recovery run is durable. No inference or input generation."""
    original = {k: output[k] for k in ("binding", "referee", "execution")}
    receipt = confirmation.assemble(prod, original, output["inputs"], output["records"])
    return envelope(receipt, rec)


def envelope(original: Row, rec: Row) -> Row:
    """Keep the entire production receipt under its historical identity."""
    need(original["kind"] == "production", "production evidence required")
    return dict(**original, recovery=rec)


def chain(rec: Row, digest: str) -> list[Row]:
    claim_hash = sha(canonical(rec))
    return [
        rec,
        dict(claim_sha256=claim_hash, authorization_sha256=records.AUTHORIZATION),
        dict(
            claim_sha256=claim_hash,
            source_sha256=records.CUSTODY["outputs.json"],
            gpu_workers=0,
            retries=0,
        ),
        dict(claim_sha256=claim_hash, sha256=digest),
        dict(claim_sha256=claim_hash, sha256=digest, state=records.FINAL),
    ]


def validate(study: Path, read: Read, pin: Row, committed: bool) -> tuple[bytes, bytes]:
    """Check the chain and score exactly the bytes being copied or committed."""
    dev, current = score.inspect(study)
    need(current == pin, "study binding")
    rec = parse(read("claim.json"))
    expected = records.claim(pin, rec["execution"], rec["referee"])
    blob = read(score.EXPORT)
    digest = sha(blob)
    steps = chain(expected, digest)
    for i in range(5 if committed else 4):
        need(read(custody.STEPS[i]) == canonical(steps[i]), "recovery chain")
    checksum = read(score.SUM)
    need(
        len(blob) < score.LIMIT and checksum == score.lines({score.EXPORT: digest}),
        "export bytes",
    )
    raw = gzip.decompress(blob)
    receipt = parse(raw)
    original = {k: v for k, v in receipt.items() if k != "recovery"}
    need(raw == canonical(envelope(original, expected)), "export origin")
    score.heldout(study, receipt, dev, pin)
    return blob, checksum


def coordinate(
    study: Path,
    prod: Path,
    review: Path,
    root: Path,
    volume: custody.Volume,
    registry: Any,
    token: str,
    pin: Row,
    execution: str,
    readback: Callable[[Row], str],
) -> str:
    need(sha(token.encode()) == records.AUTHORIZATION, "human authorization")
    volume.reload()
    need(custody.state(root) == "0/0/0/0/0", "spent recovery")
    dev, current = score.inspect(study)
    need(
        pin == current and not any((study / k).exists() for k in score.EXTRA),
        "sealed study",
    )
    need(
        {p.name for p in review.iterdir()} == {records.REVIEW},
        "independent review required",
    )
    raw = regular(review / records.REVIEW)
    records.check_review(raw, pin)
    rec = records.claim(pin, execution, parse(raw))
    output = source(prod, pin)
    reserved = sha(canonical(rec))
    need(
        registry.get(ANCHOR) is None
        and registry.put(records.SCOPE, reserved, skip_if_exists=True),
        "already reserved",
    )
    volume.reload()
    need(not any(root.iterdir()), "recovery changed")
    for step, body in enumerate(chain(rec, "")[:3]):
        custody.advance(root, volume, step, body)
    receipt = assemble(prod, output, rec)
    score.heldout(study, receipt, dev, pin)
    blob = gzip.compress(canonical(receipt), mtime=0)
    need(len(blob) < score.LIMIT, "export size")
    digest = sha(blob)
    steps = chain(rec, digest)
    custody.advance(root, volume, 3, steps[3])
    custody.write_once(root, score.EXPORT, blob)
    custody.write_once(root, score.SUM, score.lines({score.EXPORT: digest}))
    volume.commit()
    need(
        readback(pin) == digest and registry.get(records.SCOPE) == reserved,
        "independent readback",
    )
    volume.reload()
    source(prod, pin)
    custody.advance(root, volume, 4, steps[4])
    need(
        custody.state(root) == records.FINAL
        and {p.name for p in root.iterdir()} == {*custody.STEPS, *score.EXTRA},
        "final state",
    )
    anchor = sha(canonical(steps[4]))
    need(
        registry.put(ANCHOR, anchor, skip_if_exists=True)
        and registry.get(ANCHOR) == anchor,
        "commitment receipt",
    )
    return digest


def export(study: Path, read: Read, registry: Any, pin: Row) -> str:
    need(
        not any((study / k).exists() or (study / k).is_symlink() for k in score.EXTRA),
        "existing export",
    )
    # Use a single snapshot for the external anchors and the offline replay.
    snapshot = {k: read(k) for k in custody.STEPS}
    need(
        registry.get(ANCHOR) == sha(snapshot["commitment.json"])
        and registry.get(records.SCOPE) == sha(snapshot["claim.json"]),
        "uncommitted recovery",
    )
    snapshot.update({k: read(k) for k in score.EXTRA})
    blob, checksum = validate(study, snapshot.__getitem__, pin, True)
    custody.write_once(study, score.EXPORT, blob)
    custody.write_once(study, score.SUM, checksum)
    return sha(blob)


def launch(token: str, pin: Row) -> None:
    need(sha(token.encode()) == records.AUTHORIZATION, "human authorization")
    study = score.ROOT
    repo = study.parents[2]
    development.packages(study, repo)
    need(not any((study / k).exists() for k in score.EXTRA), "existing export")
    referee = modal.Volume.from_name(records.REFEREE)
    records.check_review(b"".join(referee.read_file(records.REVIEW)), pin)
    mounts: dict[Any, Any] = {
        path: modal.Volume.from_name(name).with_mount_options(read_only=True)
        for path, name in READ_ONLY.items()
    }
    volume = modal.Volume.from_name(
        records.VOLUME, version=VOLUME_FS_VERSION_V2, create_if_missing=True
    )
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .env({"PYTHONPATH": "/study", "PYTHONDONTWRITEBYTECODE": "1"})
        .add_local_dir(
            study, "/study", ignore=lambda p: bool(set(p.parts) & score.CACHES)
        )
    )
    packages = {
        name.split("/src/")[0] + "/src"
        for name in load(study / "packages.json")["files"]
    }
    for folder in sorted(packages):
        image = image.add_local_dir(
            repo / folder, "/workspace/" + folder, ignore=["**/__pycache__/**"]
        )
    app = modal.App("muat-study47-stage2-recovery")

    @app.function(
        serialized=True,
        include_source=False,
        image=image,
        volumes={"/recovery": volume.with_mount_options(read_only=True)},
        block_network=True,
        cpu=2,
        memory=8192,
        retries=0,
        timeout=1800,
        single_use_containers=True,
    )
    def readback(binding: dict[str, Any]) -> str:
        from pathlib import Path
        from custody import state
        from metrics import need, sha
        from stage2_recovery.run_recovery import LEDGER, regular, validate
        from stage2_recovery.records import PARTIAL

        need(state(LEDGER) == PARTIAL, "readback state")
        blob, _ = validate(
            Path("/study"), lambda k: regular(LEDGER / k), binding, False
        )
        return sha(blob)

    @app.function(
        serialized=True,
        include_source=False,
        image=image,
        volumes={**mounts, "/recovery": volume},
        block_network=True,
        cpu=2,
        memory=8192,
        retries=0,
        timeout=3600,
        max_containers=1,
        single_use_containers=True,
    )
    def coordinator(authorization: str, binding: dict[str, Any]) -> str:
        from pathlib import Path
        import modal
        from stage2_recovery.records import REGISTRY
        from stage2_recovery.run_recovery import (
            LEDGER,
            PROD,
            coordinate,
            prepare_mounts,
        )

        root = Path("/study")
        prepare_mounts(
            root,
            Path("/workspace"),
            Path("/audit"),
            Path("/pre/prestage_v1"),
            Path("/mu/muat_v1"),
        )
        return coordinate(
            root,
            PROD,
            Path("/review"),
            LEDGER,
            volume,
            modal.Dict.from_name(REGISTRY, create_if_missing=True),
            authorization,
            binding,
            modal.current_input_id() or "",
            readback.remote,
        )

    with app.run(detach=True):
        call = coordinator.spawn(token, pin)
        print(app.app_id, call.object_id, flush=True)
        print("Export SHA-256", call.get())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--recover", action="store_true")
    mode.add_argument(
        "--export", nargs="?", type=Path, const=score.ROOT, metavar="STUDY"
    )
    parser.add_argument("--binding", required=True)
    args = parser.parse_args()
    study = args.export or score.ROOT
    _, pin = score.inspect(study)
    need(pin["recovery_binding_sha256"] == args.binding, "unreviewed binding")
    if args.recover:
        launch(getpass.getpass("Human recovery token: "), pin)
    else:
        referee = modal.Volume.from_name(records.REFEREE)
        records.check_review(b"".join(referee.read_file(records.REVIEW)), pin)
        volume = modal.Volume.from_name(records.VOLUME)
        need(
            {f.path.lstrip("/") for f in volume.listdir("/")}
            == {*custody.STEPS, *score.EXTRA},
            "incomplete recovery",
        )
        registry = modal.Dict.from_name(records.REGISTRY)
        print(
            export(study, lambda name: b"".join(volume.read_file(name)), registry, pin)
        )


if __name__ == "__main__":
    main()
