"""Read-only CPU preflight and one authorized confirmation attempt."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

if __package__ in ("", None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import modal
from replay import require
from runtime import mounted_image
from score_frozen import (
    FILES,
    KEY,
    artifacts,
    authorize,
    dump,
    input_id,
    replay,
)

from stage2_scorer.durability import BASE, VOL, app

IMAGE = mounted_image()
CLAIMS = "muat-refinement-unseal-claims"
LOCK = Path(BASE) / "stage2.lock"
OUT = Path(BASE) / "results"


def inspect_mount(expected: str) -> dict[str, list[int]]:
    # Serialized functions must resolve the frozen files on the worker.
    from score_frozen import RESULTS, digest, verify

    require(RESULTS.is_dir(), "missing results directory")
    require(verify() == expected, "unexpected binding")
    manifest = json.loads((RESULTS.parent / "dev_freeze_manifest.json").read_bytes())
    raw = (RESULTS / "panel.json").read_bytes()
    require(digest(raw) == manifest["panel_sha256"], "panel digest mismatch")
    panel: dict[str, list[int]] = json.loads(raw)
    VOL.reload()
    require(
        not os.path.lexists(LOCK)
        and not any(OUT.glob("heldout_*"))
        and not any(RESULTS.glob("heldout_*")),
        "prior artifacts",
    )
    require(
        not modal.Dict.from_name(CLAIMS, create_if_missing=False).contains(KEY),
        "already claimed",
    )
    from models import verify_snapshots

    verify_snapshots()
    return panel


@app.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    cpu=2,
    memory=12288,
    timeout=1200,
    retries=0,
    serialized=True,
    include_source=False,
    single_use_containers=True,
)
def preflight(expected: str) -> dict[str, Any]:
    start = time.monotonic()
    inspect_mount(expected)
    import gc

    from models import CONFIG, load

    loaded = []
    for row in CONFIG["roster"]:
        if row["split"] in ("fit", "validation"):
            processor, model = load(row, "cpu")
            loaded.append([row["repo"], type(processor).__name__, type(model).__name__])
            del processor, model
            gc.collect()
    inspect_mount(expected)
    return {
        "device": "cpu",
        "claims": 0,
        "locks": 0,
        "outputs": 0,
        "loaded": loaded,
        "binding": expected,
        "seconds": time.monotonic() - start,
        "input_id": modal.current_input_id(),
    }


@app.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    retries=0,
    serialized=True,
    include_source=False,
    single_use_containers=True,
)
def export_reader() -> dict[str, bytes]:
    VOL.reload()
    return {path.name: path.read_bytes() for path in OUT.glob("heldout_*")}


def reserve(expected: str, ref: str, run: str) -> dict[str, list[int]]:
    authorize(ref)
    input_id(run)
    panel = inspect_mount(expected)
    record = {
        "binding": expected,
        "human_authorization": ref,
        "input_id": run,
        "retries": 0,
    }
    claims = modal.Dict.from_name(CLAIMS, create_if_missing=False)
    require(claims.put(KEY, record, skip_if_exists=True), "prior claim")
    with LOCK.open("xb") as f:
        f.write(dump(record))
        f.flush()
        os.fsync(f.fileno())
    VOL.commit()
    VOL.reload()
    require(
        LOCK.read_bytes() == dump(record) and claims.get(KEY) == record,
        "reservation not durable",
    )
    return panel


@app.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    gpu="L4",
    cpu=2,
    memory=12288,
    timeout=2400,
    retries=0,
    serialized=True,
    include_source=False,
    single_use_containers=True,
)
def evaluate_heldout(expected: str, ref: str) -> str:
    run = modal.current_input_id() or ""
    panel = reserve(expected, ref, run)
    import torch
    from behavioral_fingerprinting.multimodal_rosetta_atlas import (
        exact_integer_paired_family_lower_bound,
    )
    from collect import collect
    from metrics import measure
    from models import CONFIG
    from scenes import pairs

    torch.backends.cudnn.allow_tf32 = False
    bank = pairs(sum(CONFIG["pairs"].values()), CONFIG["seed"], reserved=True)
    queries = bank[-96:]
    data = collect("heldout", [bank[i] for i in panel["union"]] + queries)
    raw = measure(data, panel, [x[5] for x, _ in queries])
    files = artifacts(raw, ref, run, exact_integer_paired_family_lower_bound)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        with (OUT / name).open("xb") as stream:
            stream.write(files[name])
    VOL.commit()
    return run


def main() -> None:
    from score_frozen import verify

    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["preflight", "confirm", "export"])
    parser.add_argument("--claim-binding-sha256", default="")
    parser.add_argument("--human-authorization", default="")
    parser.add_argument("--export-dir", type=Path)
    args = parser.parse_args()
    expected = verify()
    ref = args.human_authorization
    if args.command != "preflight":
        authorize(ref)
        require(
            args.claim_binding_sha256 == expected
            and args.export_dir is not None
            and not args.export_dir.exists(),
            "binding and fresh export directory required",
        )
    with modal.enable_output(), app.run():
        if args.command == "preflight":
            result = preflight.remote(expected)
            input_id(result["input_id"])
            print(json.dumps(result, sort_keys=True))
            return
        if args.command == "confirm":
            evaluate_heldout.remote(expected, ref)
        files = export_reader.remote()
        replay(files, ref)
        args.export_dir.mkdir(parents=True)
        for name, content in files.items():
            (args.export_dir / name).write_bytes(content)


if __name__ == "__main__":
    main()
