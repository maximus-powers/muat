"""Single-use scorer. The mounted worker owns the only reservation path."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import modal
from score_frozen import (
    BINDING,
    KEY,
    ROOT,
    canonical,
    commit,
    read,
    replay,
    require,
    sha,
    verify,
)
from weight_decoding.detached_modal_runner import run_detached

Row = dict[str, Any]
STATE = Path("/vol/refinement_state") / ROOT.name / "upstream_v1"
LOCK = STATE / "lock.json"
OUT = STATE / "outputs"
VOL = modal.Volume.from_name("muat-refinement-vol", create_if_missing=False)


def authorize(value: str) -> str:
    uid = UUID(value.removeprefix("human:"))
    require(
        uid.version == 4 and value == "human:" + str(uid),
        "Expected a human approval UUID",
    )
    return value


def ledger() -> Any:
    return modal.Dict.from_name(
        "muat-refinement-unseal-claims", create_if_missing=False
    )


def preflight() -> dict[str, int]:
    counts = {
        "claims": int(ledger().contains(KEY)),
        "locks": int(LOCK.exists()),
        "outputs": int(ledger().contains(KEY + ":commitment"))
        + int(OUT.exists())
        + len(list((ROOT / "results").glob("heldout*"))),
    }
    require(not any(counts.values()), "Already reserved or scored")
    return counts


def reload_checkpoints(m: Row) -> Path:
    from worker import inventory

    models = STATE / "development" / str(m["model_call"]) / "models"
    require(inventory(models) == m["checkpoints"], "Mounted checkpoint inventory")
    return models


def runtime_hashes(shared: Path, sources: dict[str, Path]) -> dict[str, str]:
    return {
        name + "/" + str(path.relative_to(directory)): sha(path)
        for name, directory in {"upstream": shared, **sources}.items()
        for path in sorted(directory.rglob("*.py"))
    }


def score(binding: str, approval: str) -> str:
    require(sha(BINDING) == binding, "Wrong binding")
    m = verify()
    authorize(approval)
    preflight()
    reload_checkpoints(m)
    claim = {
        "key": KEY,
        "binding": binding,
        "approval": approval,
        "call": modal.current_function_call_id(),
        "input": modal.current_input_id(),
    }
    claims = ledger()
    require(claims.put(KEY, claim, skip_if_exists=True), "Already claimed")
    with LOCK.open("xb") as f:
        f.write(canonical(claim))
    VOL.commit()
    VOL.reload()
    require(
        LOCK.read_bytes() == canonical(claim)
        and claims.get(KEY) == claim
        and not OUT.exists(),
        "Lock readback",
    )
    models = reload_checkpoints(m)
    local = Path("/tmp/exports")
    shutil.copytree(models, local)
    from worker import evaluate, inventory

    require(inventory(local) == m["checkpoints"], "Staged weights")
    OUT.mkdir(exist_ok=False)
    arms = evaluate(local, read(ROOT / "splits.json"), "reserved", OUT / "logs")
    row = {"claim": claim, "arms": arms}
    target = OUT / "receipt.json"
    target.write_bytes(canonical(row))
    VOL.commit()
    VOL.reload()
    expected = commit(row)
    replay(target, expected)
    require(
        claims.put(KEY + ":commitment", expected, skip_if_exists=True),
        "Duplicate result",
    )
    return expected


def remote(action: str, binding: str, approval: str) -> Any:
    require(sha(BINDING) == binding, "Wrong mounted binding")
    m = verify()
    sources = {name: Path("/packages") / name for name in packages(ROOT.parents[2])}
    require(runtime_hashes(Path("/common"), sources) == m["runtime"], "Runtime drift")
    if action == "open":
        from worker import evaluate, inventory

        preflight()
        models = reload_checkpoints(m)
        local = Path("/tmp/exports")
        shutil.copytree(models, local)
        require(inventory(local) == m["checkpoints"], "Staged weights")
        output = Path("/tmp/open")
        return evaluate(local, read(ROOT / "splits.json"), "open", output)
    if action == "score":
        return score(binding, approval)
    if action == "preflight":
        counts = preflight()
        reload_checkpoints(m)
        return counts
    require(action == "export", "Unknown action")
    path = OUT / "receipt.json"
    expected = ledger().get(KEY + ":commitment")
    replay(path, expected)
    require(read(path)["claim"] == ledger().get(KEY) == read(LOCK), "Claim readback")
    return path.read_bytes(), expected


def launch(action: str, binding: str, approval: str) -> Any:
    app = modal.App("muat-upstream-" + action)
    image = (
        modal.Image.debian_slim(python_version="3.13")
        .apt_install("git", "libnuma1", "libgl1", "libglib2.0-0", "build-essential")
        .pip_install(
            "vllm==0.11.2",
            "transformers==4.57.6",
            "datasets==4.4.2",
            "lm_eval[hf]==0.4.13",
            "evalplus==0.3.1",
            "scipy",
            "sentencepiece",
            "numpy<2.4",
        )
        .env(
            {
                "TOKENIZERS_PARALLELISM": "false",
                "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                "HF_HUB_DISABLE_XET": "1",
                "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            }
        )
    )
    repo = ROOT.parents[2]
    shared = Path(__file__).parent
    image = image.env(
        {"PYTHONPATH": "/study/" + str(ROOT.relative_to(repo)) + ":/common:/packages"}
    )
    image = image.add_local_dir(
        ROOT,
        remote_path="/study/" + str(ROOT.relative_to(repo)),
        ignore=["**/__pycache__/**", "**/.mypy_cache/**", "**/.pytest_cache/**"],
    )
    image = image.add_local_dir(shared, remote_path="/common")
    for name, src in packages(repo).items():
        image = image.add_local_dir(src, remote_path="/packages/" + name)
    scoring = action == "score"
    mount = VOL if scoring else VOL.with_mount_options(read_only=True)
    fn = app.function(
        image=image,
        gpu="L4" if action in ("score", "open") else None,
        cpu=4.0,
        memory=18000,
        volumes={"/vol": mount},
        timeout=10800,
        retries=0,
        max_containers=1,
        single_use_containers=True,
        serialized=True,
    )(remote)
    handle = (
        Path.home()
        / ".local_agent_state"
        / ROOT.name
        / (action + "-" + str(uuid4()) + ".json")
    )
    print("Detached handle", handle, flush=True)
    return run_detached(app, fn, handle, action, binding, approval)


def packages(repo: Path) -> dict[str, Path]:
    decoding = repo / "04_weight_decoding/weight-decoding/src"
    return {
        "weight_decoding": decoding / "weight_decoding",
        "weight_editing": decoding / "weight_editing",
        "behavioral_algebra": repo
        / "03_behavioral_algebra/behavioral-algebra/src/behavioral_algebra",
        "behavioral_fingerprinting": repo
        / "02_behavioral_fingerprinting/behavioral-fingerprinting/src/behavioral_fingerprinting",
    }


def main() -> None:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("action", choices=("preflight", "score", "export"))
    parser.add_argument("--binding", required=True)
    parser.add_argument("--authorization", default="")
    args = parser.parse_args()
    require(sha(BINDING) == args.binding, "Wrong approved binding")
    manifest = verify()
    require(
        runtime_hashes(Path(__file__).parent, packages(ROOT.parents[2]))
        == manifest["runtime"],
        "Local runtime drift",
    )
    if args.action == "score":
        authorize(args.authorization)
        print(launch("preflight", args.binding, ""))
    result = launch(args.action, args.binding, args.authorization)
    if args.action == "export":
        data, expected = result
        path = ROOT / "results/heldout_receipt.json"
        with path.open("xb") as f:
            f.write(data)
        replay(path, expected)
        print(expected)
    else:
        print(json.dumps(result, sort_keys=True))
