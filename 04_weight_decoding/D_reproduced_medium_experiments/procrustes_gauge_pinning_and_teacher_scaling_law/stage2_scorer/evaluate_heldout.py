"""Independent read-only preflight, scratch persistence test and single-use scoring."""

import hashlib
import json
import os
import re
import sys
import uuid
from pathlib import Path
from typing import Any

import modal

from corpus import ROOT
from score_frozen import CLAIM, RESULTS, digest, encode, verify
from workers import APP, IMAGE, VOLUME

BASE = Path(ROOT)
LOCK = BASE.parent / "unseal_claims" / (BASE.name + ".lock")
EXPORT = BASE / "results"


def claims() -> modal.Dict:
    return modal.Dict.from_name(
        "muat-refinement-unseal-claims", create_if_missing=False
    )


Record = dict[str, Any]


def mounted() -> dict[str, str]:
    import importlib

    from freeze import packages

    hashes = packages(Path("/packages"))
    for name in hashes:
        mod = importlib.import_module(name)
        if Path(str(mod.__file__)).parent != Path("/packages") / name:
            raise ValueError(name)
    return hashes


def scratch(tag: str) -> Path:
    if not re.fullmatch("[0-9a-f]{32}", tag):
        raise ValueError("scratch id")
    return BASE / "scratch" / tag


@APP.function(
    image=IMAGE,
    volumes={"/vol": VOLUME},
    serialized=True,
    retries=0,
    single_use_containers=True,
)
def scratch_writer(tag: str, remove: bool) -> str:
    VOLUME.reload()
    path = scratch(tag)
    if remove:
        path.unlink()
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("x") as f:
            f.write(tag)
    VOLUME.commit()
    return os.environ["MODAL_TASK_ID"]


@APP.function(
    image=IMAGE,
    volumes={"/vol": VOLUME},
    serialized=True,
    retries=0,
    single_use_containers=True,
)
def fresh_reader(tag: str) -> Record:
    VOLUME.reload()
    path = scratch(tag)
    return {
        "container": os.environ["MODAL_TASK_ID"],
        "digest": digest(path) if path.is_file() else None,
        "packages": mounted(),
    }


@APP.function(
    image=IMAGE,
    volumes={"/vol": VOLUME},
    serialized=True,
    retries=0,
    single_use_containers=True,
)
def export_reader() -> dict[str, str]:
    VOLUME.reload()
    output = {p.name: p.read_text() for p in EXPORT.glob("heldout_*")}
    if len(output) != 4:
        raise ValueError("incomplete export")
    return output


def inspect_seal() -> Record:
    from score_frozen import BINDING, RESULTS
    from study import checkpoint_hashes

    VOLUME.reload()
    manifest = verify()
    hashes = mounted()
    if hashes != manifest["packages"] or checkpoint_hashes() != manifest["checkpoints"]:
        raise ValueError("mount or checkpoint drift")
    counts = {
        "claims": int(claims().contains(CLAIM)),
        "locks": int(LOCK.exists()),
        "heldout_outputs": sum(
            1 for root in (RESULTS, EXPORT) for _ in root.glob("heldout_*")
        ),
    }
    if any(counts.values()):
        raise PermissionError("consumed")
    return {
        **counts,
        "packages": hashes,
        "checkpoints": 556,
        "heldout_teachers_instantiated": 0,
        "binding": digest(BINDING),
    }


@APP.function(
    image=IMAGE,
    volumes={"/vol": VOLUME},
    serialized=True,
    retries=0,
    single_use_containers=True,
    timeout=1200,
    memory=8192,
)
def preflight() -> Record:
    return inspect_seal()


def authorize(human: str, approved: str) -> None:
    from score_frozen import BINDING

    if not re.fullmatch(
        r"human:[A-Za-z0-9][A-Za-z0-9._:/-]{2,127}", human
    ) or approved != digest(BINDING):
        raise PermissionError(
            "explicit human authorization and exact scorer binding required"
        )


@APP.function(
    image=IMAGE,
    volumes={"/vol": VOLUME},
    serialized=True,
    retries=0,
    single_use_containers=True,
    gpu="L40S",
    timeout=7200,
    memory=32768,
)
def evaluate_heldout(human: str, approved: str) -> dict[str, str]:
    import torch

    from score_frozen import RESULTS, replay
    from study import evaluate
    from teachers import train

    authorize(human, approved)
    inspect_seal()
    manifest = verify()
    record = {
        "human": human,
        "approved": approved,
        "attempt": uuid.uuid4().hex,
        "container": os.environ["MODAL_TASK_ID"],
    }
    if not claims().put(CLAIM, record, skip_if_exists=True):
        raise FileExistsError("consumed")
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with LOCK.open("x") as f:
        f.write(encode(record))
        f.flush()
        os.fsync(f.fileno())
    VOLUME.commit()
    VOLUME.reload()
    if claims().get(CLAIM) != record or json.loads(LOCK.read_text()) != record:
        raise RuntimeError("durability")
    torch.set_float32_matmul_precision("high")
    w = torch.cat(
        [train(list(range(i, i + 32)), attempt=record["attempt"]) for i in (544, 576)]
    )
    vectors = evaluate(w, 6, manifest["selected"])
    with (RESULTS / "heldout_paired_vectors.json").open("x") as f:
        f.write(encode(vectors))
    replay(manifest, write=True)
    replay(manifest)
    output = {p.name: p.read_text() for p in RESULTS.glob("heldout_*")}
    EXPORT.mkdir(exist_ok=True)
    for name, content in output.items():
        with (EXPORT / name).open("x") as f:
            f.write(content)
    VOLUME.commit()
    return output


def durability() -> None:
    tag = uuid.uuid4().hex
    writer = scratch_writer.remote(tag, False)
    read = fresh_reader.remote(tag)
    cleaner = scratch_writer.remote(tag, True)
    deleted = fresh_reader.remote(tag)
    if (
        read["digest"] != hashlib.sha256(tag.encode()).hexdigest()
        or deleted["digest"] is not None
        or len({writer, cleaner, read["container"], deleted["container"]}) != 4
        or read["packages"] != deleted["packages"]
    ):
        raise ValueError("scratch persistence")
    (RESULTS / "durability.json").write_text(
        encode(
            {
                "writer": writer,
                "reader": read["container"],
                "tag": tag,
                "sha256": read["digest"],
                "cleaner": cleaner,
                "absence_verified_by": deleted["container"],
                "packages": read["packages"],
            }
        )
    )


if __name__ == "__main__":
    with modal.enable_output(), APP.run():
        if sys.argv[1:] == ["preflight"]:
            call = preflight.spawn()
            print(call.object_id, encode(call.get()))
        elif sys.argv[1:] == ["scratch"]:
            durability()
        elif sys.argv[1:2] == ["confirm"] and len(sys.argv) == 4:
            authorize(sys.argv[2], sys.argv[3])
            expected = evaluate_heldout.remote(sys.argv[2], sys.argv[3])
            if export_reader.remote() != expected:
                raise ValueError("export mismatch")
            for name, content in expected.items():
                with (RESULTS / name).open("x") as f:
                    f.write(content)
        else:
            raise SystemExit("choose preflight or scratch")
