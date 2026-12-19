"""Single-use coordinator. No launch occurs on import or during verification."""

from __future__ import annotations
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
from typing import Any
from cohort import WORKERS, VOLUME
from outcomes import aggregate as aggregate
from metrics import LOCKED, Row, need, pack, sha
from score_frozen import ROOT, SCOPE, EXPORT, SUM, referee, verify, hexid

AUDIT = "muat-study49-independent-audit"
PRODUCTION = "muat-study49-stage2-prod-vol"
SOURCE = "muat-study49-omnimodal-160k-hypernet-vol"
EXPECTED_AUTH_SHA256 = (
    "ba6dd7e819dc8f3ef594b485b33ba4b09feb353bdb6e1ffaeeae65390d646b90"
)
STEPS = (
    "claim.json",
    "reservation.json",
    "run.json",
    "outputs.json",
    "commitment.json",
)


def state(base: Path) -> str:
    names = {p.name for p in base.iterdir()}
    if names & {EXPORT, SUM}:
        need({EXPORT, SUM, STEPS[3]} <= names, "incomplete export")
        names -= {EXPORT, SUM}
    need(
        names == set(STEPS[: len(names)])
        and len(names) <= 5
        and all(p.is_file() and not p.is_symlink() for p in base.iterdir()),
        "invalid custody state",
    )
    return "/".join(str(int(s in names)) for s in STEPS)


def grant(authorization: str) -> str:
    need(
        isinstance(authorization, str)
        and hashlib.sha256(authorization.encode()).hexdigest() == EXPECTED_AUTH_SHA256,
        "human authorization",
    )
    return EXPECTED_AUTH_SHA256


def authorize(authorization: str, binding: Row, decision: Row) -> None:
    grant(authorization)
    need(
        set(binding)
        == {
            "scope",
            "inventory",
            "scorer",
            "development",
            "volume",
            "protocol",
            "split",
            "confirmation",
            "packages",
            "packages_file",
        }
        and binding.get("scope") == SCOPE
        and binding["packages"] == LOCKED
        and binding["volume"] == VOLUME
        and all(
            isinstance(v, str) and hexid(v) for k, v in binding.items() if k != "scope"
        )
        and pack(decision) == pack(referee(binding)),
        "independent review",
    )


def review(authorization: str, binding: Row, audit: Path) -> Row:
    grant(authorization)
    file = audit / "referee.json"
    need(
        file.is_file() and not file.is_symlink() and set(audit.iterdir()) == {file},
        "missing referee",
    )
    raw = file.read_bytes()
    decision: Row = json.loads(raw)
    authorize(authorization, binding, decision)
    need(raw == pack(decision) + b"\n", "referee encoding")
    return decision


def advance(base: Path, vol: Any, index: int, body: Row) -> None:
    vol.reload()
    need(state(base).split("/") == ["1"] * index + ["0"] * (5 - index), "out of order")
    p = base / STEPS[index]
    raw = pack(body)
    with p.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    vol.commit()
    vol.reload()
    need(p.read_bytes() == raw, "custody readback")


def coordinate(
    authorization: str,
    pin: Row,
    study: Path,
    audit: Path,
    base: Path,
    output: Any,
    registry: Any,
    worker: Any,
    execution: str,
) -> Row:
    from reserved import prepare

    grant(authorization)
    need(pin == verify(study, sealed=True), "frozen inputs")
    decision = review(authorization, pin, audit)
    output.reload()
    need(state(base) == "0/0/0/0/0" and execution.startswith("in-"), "prior custody")
    roster, shards = prepare(study)
    split = json.loads((study / "splits_manifest.json").read_bytes())
    data = json.loads(gzip.decompress((study / "development.json.gz").read_bytes()))
    rec = dict(binding=pin, execution=execution, referee=decision)
    need(registry.put(SCOPE, sha(pack(rec)), skip_if_exists=True), "spent")
    advance(base, output, 0, rec)
    advance(base, output, 1, dict(**rec, authorization_sha256=grant(authorization)))
    advance(base, output, 2, dict(**rec, workers=WORKERS))
    rows = list(worker.starmap(list(enumerate(shards))))
    need(len(rows) == WORKERS, "missing workers")
    for row, shard in zip(rows, shards, strict=True):
        need(
            isinstance(row, dict)
            and isinstance(row.get("panels"), dict)
            and set(row["panels"]) == set(shard),
            "worker inventory",
        )
        for k, p in shard.items():
            panel = row["panels"][k]
            need(
                isinstance(panel, dict)
                and pack(panel.get("target")) == pack(p["y"].tolist()),
                "worker targets",
            )
    report = aggregate(rows, roster, split["confirmation"], data["behavior"])
    result = dict(**rec, roster=roster, rows=rows, report=report)
    advance(base, output, 3, result)
    blob = gzip.compress(pack(result), mtime=0)
    checksum = f"{sha(blob)}  {EXPORT}\n".encode()
    for name, raw in ((EXPORT, blob), (SUM, checksum)):
        with (base / name).open("xb") as f:
            f.write(raw)
    output.commit()
    output.reload()
    need(
        (base / EXPORT).read_bytes() == blob and (base / SUM).read_bytes() == checksum,
        "export readback",
    )
    commitment = dict(**rec, results=sha(blob))
    advance(base, output, 4, commitment)
    return commitment


def launch(authorization: str) -> None:
    grant(authorization)
    binding = verify(sealed=True)
    import modal
    from dispatch import image as base_image, atlas

    files = {
        line.split("  ")[1] for line in (ROOT / "SHA256SUMS").read_text().splitlines()
    } | {"SHA256SUMS"}
    image = (
        base_image.pip_install("pyarrow==21.0.0")
        .env({"PYTHONPATH": "/study:/out/runtime/packages"})
        .add_local_dir(
            ROOT,
            remote_path="/study",
            ignore=lambda path: path.as_posix() not in files | {"tests"},
        )
    )
    app = modal.App("muat-study49-confirmation", include_source=False)
    output = modal.Volume.from_name(PRODUCTION)
    audit = modal.Volume.from_name(AUDIT).with_mount_options(read_only=True)
    trained = modal.Volume.from_name(SOURCE).with_mount_options(read_only=True)

    @app.function(
        image=image,
        gpu=["L40S", "L4"],
        max_containers=WORKERS,
        retries=0,
        timeout=1800,
        volumes={"/out": trained},
        serialized=True,
        block_network=True,
        single_use_containers=True,
    )
    def score(index: int, shard: Row) -> Row:
        import torch
        from reserved import evaluate, inventory

        inventory(Path("/out"))
        with torch.no_grad():
            return evaluate(index, shard)

    @app.function(
        image=image,
        volumes={
            "/out": trained,
            "/atlas": atlas.with_mount_options(read_only=True),
            "/audit": audit,
            "/production": output,
        },
        memory=16384,
        max_containers=1,
        retries=0,
        timeout=2700,
        serialized=True,
        nonpreemptible=True,
        single_use_containers=True,
    )
    def coordinator(token: str, pin: Row) -> Row:
        remote_output = modal.Volume.from_name(PRODUCTION)
        remote_registry = modal.Dict.from_name(
            "muat-study49-single-use", create_if_missing=True
        )
        return coordinate(
            token,
            pin,
            Path("/study"),
            Path("/audit"),
            Path("/production"),
            remote_output,
            remote_registry,
            score,
            modal.current_input_id() or "",
        )

    with app.run(detach=True):
        print(coordinator.spawn(authorization, binding).object_id)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--authorization", required=True)
    launch(parser.parse_args().authorization)


if __name__ == "__main__":
    main()
