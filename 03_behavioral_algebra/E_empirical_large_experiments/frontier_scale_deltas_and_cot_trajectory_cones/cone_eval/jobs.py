"""Remote entry points. Only the sealed worker may reserve an evaluation."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

import modal

from .contract import (
    assert_published_stock_sanity_floor,
)
from .custody import (
    PACKAGES,
    SEALED,
    Row,
    commitment,
    counts,
    digest,
    encode,
    floors,
    key,
    layout,
    manifest,
    read,
    require,
    reserve,
    state,
    verify,
)
from .dispatch import run_detached
from .harness import evaluate, inventory

VOLUME = "muat-refinement-vol"
REGISTRY = "muat-refinement-unseal-claims"


def verify_checkpoints(study: Path, m: Row) -> None:
    for i in range(2, 14):
        name = f"{i}.pt"
        path = state(study) / "captures" / name
        require(
            path.is_file()
            and not path.is_symlink()
            and digest(path) == m["captures"][name],
            "Missing or changed capture " + name,
        )
    for label in layout(study):
        path = state(study) / "exports" / label
        require(inventory(path) == m["files"][label], "Changed checkpoint " + label)


def eligible_scores(
    study: Path, root: Path, out: Path, indices: dict[str, list[int]], decisions: Row
) -> Row:
    results = {}
    for label, chat in sorted(
        layout(study).items(), key=lambda item: item[0].endswith("/cone")
    ):
        results[label] = {
            task: evaluate(
                root / "exports" / label, task, {task: indices[task]}, chat, out / label
            )
            for task in indices
            if decisions[label][task] == "eligible"
        }
    return results


def reserved(study: Path, registry: Any, vol: Any, binding: str, human: str) -> Row:
    m = verify(study)
    require(digest(study / "scorer_binding.json") == binding, "Wrong mounted code")
    require(m["stage2_eligible"], "Screening failed")
    verify_checkpoints(study, m)
    claim = {
        "key": key(study),
        "binding": binding,
        "authorization": human,
        "call": modal.current_function_call_id(),
        "input": modal.current_input_id(),
        "task": os.environ["MODAL_TASK_ID"],
    }
    reserve(study, registry, vol, claim, binding)
    require(verify(study) == m, "Reload changed freeze")
    verify_checkpoints(study, m)
    root = state(study)
    out = root / "heldout"
    out.mkdir(exist_ok=False)
    indices = read(study / "splits.json")["reserved"]["indices"]
    results = eligible_scores(study, root, out, indices, m["decisions"])
    result = {"claim": claim, "scores": results, "decisions": m["decisions"]}
    (out / "heldout.json").write_bytes(encode(result))
    vol.commit()
    vol.reload()
    require(
        (out / "heldout.json").read_bytes() == encode(result)
        and registry.get(key(study)) == claim,
        "Output changed",
    )
    require(
        registry.put(
            key(study) + ":commitment", commitment(result), skip_if_exists=True
        ),
        "Duplicate commitment",
    )
    return result


def develop(study: Path, label: str, vol: Any) -> Row:
    clock = time.monotonic()
    index, arm = label.split("/")
    root = state(study)
    folder = root / "exports" / index
    path = folder / arm
    previous = root / "open" / label / "export.json"
    if path.exists():
        require(previous.is_file(), "Unverified checkpoint already exists")
        files = read(previous)
        require(inventory(path) == files, "Changed partial export")
    else:
        from analysis import checkpoint

        files = checkpoint(int(index), arm, folder)
    if not previous.exists():
        previous.parent.mkdir(parents=True, exist_ok=True)
        with previous.open("xb") as f:
            f.write(encode(files))
    vol.commit()
    vol.reload()
    require(inventory(path) == files, "Reload changed export")
    indices = read(study / "splits.json")["open"]["indices"]
    scores: Row = {}
    log = root / "open" / label / uuid4().hex
    for task in (
        "gsm8k_cot",
        "math_500",
        *sorted(set(indices) - {"gsm8k_cot", "math_500"}),
    ):
        record = previous.parent / (task + ".json")
        if record.exists():
            saved = read(record)
            require(
                saved["files"] == files and saved["indices"] == indices[task],
                "Incompatible open result",
            )
            scores[task] = saved["result"]
        else:
            scores[task] = evaluate(path, task, indices, layout(study)[label], log)
            with record.open("xb") as f:
                f.write(
                    encode(
                        {
                            "files": files,
                            "indices": indices[task],
                            "result": scores[task],
                        }
                    )
                )
            vol.commit()
        if arm == "base":
            assert_published_stock_sanity_floor(
                {task: scores[task]["score"]},
                floors([task]),
            )
    row: Row = {"scores": scores, "files": files}
    row.update(seconds=time.monotonic() - clock, call=modal.current_function_call_id())
    vol.commit()
    return row


def remote(relative: str, action: str, value: str, binding: str) -> Row:
    study = Path("/muat") / relative
    vol = modal.Volume.from_name(VOLUME, create_if_missing=False)
    registry = modal.Dict.from_name(REGISTRY, create_if_missing=False)
    vol.reload()
    sealed = counts(study, registry)
    require(sealed == SEALED, "Evaluation already spent")
    if action == "screen":
        from .screen import screen

        return screen(study, sealed["claims"])
    if action == "freeze":
        verify_checkpoints(study, manifest(study))
        return sealed
    if action == "preflight":
        if (study / "scorer_binding.json").exists():
            verify_checkpoints(study, verify(study))
        elif all(
            (study / "results" / (label.replace("/", "_") + ".json")).is_file()
            for label in layout(study)
        ):
            verify_checkpoints(study, manifest(study))
        return sealed
    if action == "score":
        return reserved(study, registry, vol, binding, value)
    if action == "capture":
        from capture import collect

        receipt = collect(int(value))
        vol.commit()
        return receipt
    if action == "develop":
        return develop(study, value, vol)
    raise ValueError("Unknown action")


def dispatch(study: Path, action: str, value: str = "") -> Row:
    root = study.parents[2]
    rel = str(study.relative_to(root))
    binding = ""
    if action in {"develop", "score"}:
        for path in sorted((study / "results").glob("stock_*.json")):
            scores = read(path)["scores"]
            assert_published_stock_sanity_floor(
                {t: v["score"] for t, v in scores.items()}, floors(sorted(scores))
            )
    if action == "score":
        require(verify(study)["stage2_eligible"], "Screening failed")
        binding = digest(study / "scorer_binding.json")
    app = modal.App("muat-upstream-cones")
    vol = modal.Volume.from_name(VOLUME, create_if_missing=False)
    paths = [rel, *PACKAGES]
    image = (
        modal.Image.debian_slim(python_version="3.13")
        .apt_install("git")
        .pip_install(
            "torch==2.8.0",
            "transformers==4.57.3",
            "huggingface-hub==0.36.0",
            "numpy==2.2.6",
            "scipy==1.15.3",
            "pyarrow==21.0.0",
        )
        .pip_install(
            "lm-eval[hf,ifeval,math]==0.4.13",
            "datasets==4.4.1",
            "transformers==4.57.3",
            "peft==0.17.1",
            "accelerate==1.12.0",
        )
        .pip_install(
            "lighteval==0.13.0",
            "transformers==4.57.3",
            "typer==0.21.0",
            "huggingface-hub==0.36.0",
            "numpy==2.2.6",
        )
        .pip_install("xxhash==3.5.0")
        .env(
            {
                "PYTHONPATH": ":".join("/muat/" + p for p in paths),
                "HF_HUB_DISABLE_XET": "1",
                "OMP_NUM_THREADS": "2",
            }
        )
    )
    for directory in sorted(set(paths)):
        image = image.add_local_dir(
            root / directory,
            "/muat/" + directory,
            ignore=["**/__pycache__/**", "**/.*", "**/.*/**"],
        )
    preflight = action in {"preflight", "screen", "freeze"}
    fn = app.function(
        image=image,
        gpu=None if preflight else "L4",
        volumes={"/vol": vol.with_mount_options(read_only=True) if preflight else vol},
        cpu=4,
        memory=32768,
        timeout=86400,
        retries=0,
        max_containers=1,
        single_use_containers=True,
        serialized=True,
    )(remote)
    handle = (
        study
        / ".local_agent_state"
        / study.name
        / (action + "-" + uuid4().hex + ".json")
    )
    response: Row = run_detached(app, fn, handle, rel, action, value, binding)
    return response


def freeze(study: Path) -> None:
    m = manifest(study)
    require(dispatch(study, "freeze") == SEALED, "Not sealed")
    write_freeze(study, m)


def write_freeze(study: Path, m: Row) -> None:
    (study / "dev_freeze_manifest.json").write_bytes(encode(m))
    (study / "scorer_binding.json").write_bytes(
        encode(
            {
                "key": key(study),
                "manifest_sha256": commitment(m),
                "claim_registry": REGISTRY,
            }
        )
    )
    verify(study)
