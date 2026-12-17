"""Execute whole-checkpoint merges separately from generation and scoring."""

from __future__ import annotations

import hashlib
from dataclasses import asdict
from pathlib import Path
from typing import Any

import modal
from weight_decoding.realistic_harness_contract import MERGE_METHODS

from .custody import RESOURCES, VERSION, A, canonical, entries, preflight, sha
from .harness import PINS, merge
from .replay import read, screen_complete


def merge_worker(
    study: str, size: str, method: str, report: dict[str, Any]
) -> dict[str, Any]:
    from .custody import verify_checkpoint
    from .policy import eligibility, gap_table, inputs

    roster = inputs(size, method)
    gaps = gap_table()
    status = eligibility(roster, gaps)

    screen_complete(report)
    if any(preflight(study).values()):
        raise PermissionError("Nonempty custody namespace")
    volume = modal.Volume.from_name(RESOURCES[study][0], create_if_missing=False)
    volume.reload()
    root = Path("/cache") / VERSION
    specs = read(Path(__file__).with_name("models.json"))
    for name in (size, *roster):
        capture = read(root / "captures" / (name + ".json"))
        if (
            capture["screen"] != hashlib.sha256(canonical(report)).hexdigest()
            or capture["revision"] != specs[name]["revision"]
        ):
            raise ValueError("Unbound model")
        if name != size and capture["mink"] != gaps[name]:
            raise ValueError("Mismatch with screening evidence")
        if {
            k: v for k, v in capture["files"].items() if k.endswith(".safetensors")
        } != specs[name]["weights"]:
            raise ValueError("Checkpoint changed")
        verify_checkpoint(root / "sources" / name, capture["files"])
    call = modal.current_function_call_id()
    if not call:
        raise RuntimeError("Expected a detached merge worker")
    work = root / "merges" / size / method / call
    work.mkdir(parents=True)
    receipt = merge(Path("/opt/study"), root, size, method, work)
    target = root / "candidates" / size / method
    copy_receiver_metadata(root / "sources" / size, target)
    files = {p.name: sha(p) for p in target.iterdir() if p.is_file()}
    if "config.json" not in files or not any(k.endswith(".safetensors") for k in files):
        raise ValueError("Missing full-model merge")
    result = {
        "upstream": asdict(receipt),
        "roster": roster,
        "eligibility": status,
        "files": files,
        "call_id": modal.current_function_call_id(),
    }
    (work / "receipt.json").write_bytes(canonical(result))
    volume.commit()
    return result


def copy_receiver_metadata(stock: Path, target: Path) -> None:
    import shutil

    from transformers import AutoTokenizer

    names = {
        "tokenizer_config.json",
        "tokenizer.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "chat_template.jinja",
        "vocab.json",
        "merges.txt",
        "generation_config.json",
    }
    for name in names:
        source = stock / name
        path = target / name
        if path.is_symlink():
            raise ValueError("Linked tokenizer")
        if source.exists():
            shutil.copyfile(source, path)
            if sha(source) != sha(path):
                raise ValueError("Tokenizer copy drift")
        else:
            path.unlink(missing_ok=True)
    original = AutoTokenizer.from_pretrained(
        stock, local_files_only=True, trust_remote_code=False
    )
    saved = AutoTokenizer.from_pretrained(
        target, local_files_only=True, trust_remote_code=False
    )
    if (
        not original.chat_template
        or saved.chat_template != original.chat_template
        or saved.get_vocab() != original.get_vocab()
    ):
        raise ValueError("Receiver tokenizer mismatch")


def merge_image(study: Path) -> modal.Image:
    root = study.parents[2]
    im = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            "mergekit==" + PINS["mergekit"], "torch==2.8.0", "transformers==5.4.0"
        )
        .env({"PYTHONPATH": "/opt/packages", "HF_HUB_OFFLINE": "1"})
    )
    for name, folder in {
        "behavioral_fingerprinting": root
        / "02_behavioral_fingerprinting/behavioral-fingerprinting/src/behavioral_fingerprinting",
        "behavioral_algebra": root
        / "03_behavioral_algebra/behavioral-algebra/src/behavioral_algebra",
        "weight_decoding": root
        / "04_weight_decoding/weight-decoding/src/weight_decoding",
        "weight_editing": root
        / "04_weight_decoding/weight-decoding/src/weight_editing",
        "pilot": Path(__file__).parent,
    }.items():
        im = im.add_local_dir(
            folder, "/opt/packages/" + name, ignore=["**/__pycache__/**"]
        )
    im = im.add_local_dir(study / "mergekit", "/opt/study/mergekit")
    return im


def launch_merges(study: Path) -> None:
    report = read(study / "results" / "prompt_screen.json")
    screen_complete(report)
    if any(preflight(study.name).values()):
        raise PermissionError("Nonempty custody namespace")
    from .policy import MERGES, SIZES
    from .schedule import dispatch

    if study.name != A or set(MERGES) != set(MERGE_METHODS):
        raise ValueError("Unregistered merge")
    app = modal.App("pareto-comparisons")
    volume = modal.Volume.from_name(RESOURCES[study.name][0], create_if_missing=False)
    im = merge_image(study)
    fn = app.function(
        image=im,
        cpu=4,
        memory=65536,
        gpu="L40S",
        volumes={"/cache": volume},
        timeout=7200,
        retries=0,
        max_containers=1,
        single_use_containers=True,
        serialized=True,
        include_source=False,
    )(merge_worker)
    try:
        complete = {
            Path(e.path).parts[-4:-2]
            for e in entries(volume, VERSION + "/merges", recursive=True)
            if e.path.endswith("/receipt.json")
        }
    except FileNotFoundError:
        complete = set()
    jobs = {
        "merge-" + size + "-" + method: (A, size, method, report)
        for method in MERGES
        for size in SIZES
        if (size, method) not in complete
    }
    if jobs:
        dispatch(study, app, fn, jobs)
