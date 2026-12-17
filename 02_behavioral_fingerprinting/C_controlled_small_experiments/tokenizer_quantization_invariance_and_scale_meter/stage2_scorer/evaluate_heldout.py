"""Single-use confirmation. The mounted CPU check never selects reserved data."""

import argparse
import json
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import modal

if __package__ in ("", None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runtime import SOURCES, image, library_hashes
from score_frozen import (
    FILES,
    KEY,
    artifacts,
    authorize,
    dump,
    replay,
    require,
    verify,
)
from snapshots import files, roster, snapshot
from stage2_scorer.durability import BASE, VOL, app

CLAIMS = "muat-refinement-unseal-claims"
LOCK = Path(BASE).parent / "unseal_claims" / (Path(BASE).name + ".lock")
OUT = Path(BASE, "results")
IMAGE = image()


def mounted() -> None:
    meta = verify()
    packages = {name: Path("/libraries", name) for name in SOURCES}
    require(library_hashes(packages) == meta["packages"], "library drift")
    for name, path in packages.items():
        require(
            Path(str(import_module(name).__file__)).parent == path, "shadowed package"
        )
    VOL.reload()
    require(not LOCK.exists() and not any(OUT.glob("heldout_*")), "prior attempt")
    require(
        not modal.Dict.from_name(CLAIMS, create_if_missing=False).contains(KEY),
        "already claimed",
    )


@app.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    cpu=4,
    memory=8192,
    timeout=1800,
    retries=0,
    serialized=True,
    include_source=False,
    single_use_containers=True,
)
def preflight() -> dict[str, Any]:
    from transformers import AutoConfig

    from probes import plan, tokenizer
    from score_frozen import RESULTS

    mounted()
    records = json.loads((RESULTS / "snapshots.json").read_bytes())
    sizes = []
    for (repo, _, sha), record in zip(roster("development"), records, strict=True):
        path = snapshot(sha)
        require(
            (record["repo"], record["revision"]) == (repo, sha), "snapshot mismatch"
        )
        require(files(path) == record["files"], "snapshot drift " + repo)
        tok = tokenizer(repo, sha)
        config = AutoConfig.from_pretrained(
            str(path), local_files_only=True, trust_remote_code=False
        )
        paths, tasks = plan(tok, False)
        require(
            tok.name_or_path == repo
            and len(tasks) == 48
            and max(max(p) for p in paths) < config.vocab_size,
            "invalid tokenizer",
        )
        sizes.append(len(tok))
    return {
        "device": "cpu",
        "packages": len(SOURCES),
        "snapshots": len(records),
        "tokenizers": sizes,
        "claims": 0,
        "locks": 0,
        "outputs": 0,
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
    return {name: (OUT / name).read_bytes() for name in FILES}


@app.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    secrets=[modal.Secret.from_name("zeno-hf-token")],
    gpu="L40S",
    cpu=4,
    memory=49152,
    timeout=5400,
    retries=0,
    serialized=True,
    include_source=False,
    single_use_containers=True,
)
def evaluate_heldout(expected: str, ref: str) -> str:
    authorize(expected, ref)
    mounted()
    claims = modal.Dict.from_name(CLAIMS, create_if_missing=False)
    record = {"binding": expected, "human_authorization": ref, "retries": 0}
    require(claims.put(KEY, record, skip_if_exists=True), "prior claim")
    LOCK.parent.mkdir(exist_ok=True, parents=True)
    with LOCK.open("x") as stream:
        stream.write(dump(record))
    VOL.commit()

    from ladder import cohort
    from measure import evaluate
    from snapshots import download

    models = []
    for entry in roster("reserved"):
        receipt = download(entry[0], entry[2])
        row = evaluate(entry, True)
        row["files"] = receipt["files"]
        models.append(row)
    data = artifacts({"models": models, "teachers": cohort(256, 88000, 8)}, ref)
    OUT.mkdir(exist_ok=True, parents=True)
    for name, text in data.items():
        with (OUT / name).open("x") as stream:
            stream.write(text)
    VOL.commit()
    return str(OUT)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["preflight", "confirm"])
    parser.add_argument("--claim-binding-sha256", default="")
    parser.add_argument("--human-authorization", default="")
    args = parser.parse_args()
    verify()
    with modal.enable_output(), app.run():
        if args.command == "preflight":
            call = preflight.spawn()
            print(call.object_id, flush=True)
            print(dump(call.get()))
            return
        authorize(args.claim_binding_sha256, args.human_authorization)
        path = evaluate_heldout.remote(
            args.claim_binding_sha256, args.human_authorization
        )
        replay(export_reader.remote())
        print(path)


if __name__ == "__main__":
    main()
