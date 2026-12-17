"""Remote entry points. Only the sealed worker may reserve an evaluation."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

import modal

from .custody import (
    PACKAGES,
    SEALED,
    Row,
    archive,
    commitment,
    counts,
    digest,
    encode,
    key,
    layout,
    manifest,
    read,
    require,
    reserve,
    screening,
    state,
    verify,
    verify_screen,
)
from .dispatch import run_detached
from .harness import evaluate, inventory, verify_output

VOLUME = "muat-refinement-vol"
REGISTRY = "muat-refinement-unseal-claims"


def artifacts(study: Path) -> Path:
    return state(study).parent / "upstream_v1"


def verify_checkpoints(study: Path, m: Row) -> None:
    for i in range(2, 14):
        name = f"{i}.pt"
        path = artifacts(study) / "captures" / name
        require(
            path.is_file()
            and not path.is_symlink()
            and digest(path) == m["captures"][name],
            "Missing or changed capture " + name,
        )
    for label in layout(study):
        path = artifacts(study) / "exports" / label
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
    results = eligible_scores(study, artifacts(study), out, indices, m["decisions"])
    flags = {
        label: [
            task for task, floor in row.items() if results[label][task]["score"] < floor
        ]
        for label, row in m["stock_diagnostic_floors"].items()
    }
    result = {
        "claim": claim,
        "scores": results,
        "decisions": m["decisions"],
        "below_floor": flags,
    }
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


def develop(
    study: Path,
    label: str,
    vol: Any,
    tasks: tuple[str, ...] = ("math_500", "gsm8k_cot"),
) -> Row:
    clock = time.monotonic()
    verify_screen(study)
    passed, decisions = screening(study)
    require(passed and label in decisions, "Ineligible development run")
    path = artifacts(study) / "exports" / label
    files = archive(study)["files"][label]
    require(inventory(path) == files, "Changed checkpoint " + label)
    indices = read(study / "splits.json")["open"]["indices"]
    require(not state(study).is_symlink(), "Invalid state directory")
    log = state(study) / "open" / label / uuid4().hex
    scores: Row = {}
    for task in tasks:
        if decisions[label][task] != "eligible":
            continue
        scores[task] = evaluate(
            path, task, {task: indices[task]}, layout(study)[label], log
        )
        scores[task]["call"] = modal.current_function_call_id()
        vol.commit()
    row: Row = {"scores": scores, "files": files}
    row.update(seconds=time.monotonic() - clock, call=modal.current_function_call_id())
    with (log / "receipt.json").open("xb") as f:
        f.write(encode(row))
    vol.commit()
    vol.reload()
    require((log / "receipt.json").read_bytes() == encode(row), "Open receipt changed")
    return row


def remote(relative: str, action: str, value: str, binding: str) -> Row:
    study = Path("/muat") / relative
    vol = modal.Volume.from_name(VOLUME, create_if_missing=False)
    registry = modal.Dict.from_name(REGISTRY, create_if_missing=False)
    vol.reload()
    sealed = counts(study, registry)
    require(sealed == SEALED, "Evaluation already spent")
    if action == "screen":
        from .draw import draw
        from .screen import cross_version, screen

        require(draw(study) == read(study / "splits.json"), "Incorrect draw")
        semantic = screen(study, sealed["claims"])
        cross = cross_version(study, sealed["claims"])
        cross["call"] = modal.current_function_call_id()
        return {
            "semantic": semantic,
            "cross_version": cross,
            "screen": {
                "claims": counts(study, registry)["claims"],
                "call": modal.current_function_call_id(),
                "device": "cpu",
                "splits_sha256": digest(study / "splits.json"),
            },
        }
    if action == "canaries":
        from canary_score import measure

        return {"mink": measure()}
    if action == "freeze":
        approvals = modal.Dict.from_name(
            "muat-stage2-human-approvals", create_if_missing=False
        )
        require(
            not approvals.contains(key(study))
            and not registry.contains(key(study) + ":approval")
            and not registry.contains(key(study) + ":commitment"),
            "Approval or commitment already present",
        )
        verify_checkpoints(study, manifest(study))
        for label, chat in layout(study).items():
            row = read(study / "results" / (label.replace("/", "_") + ".json"))
            for score in row["scores"].values():
                verify_output(score, state(study) / "open" / label, chat)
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
    if action == "develop":
        return develop(study, value, vol)
    raise ValueError("Unknown action")


def dispatch(study: Path, action: str, value: str = "") -> Row:
    root = study.parents[2]
    rel = str(study.relative_to(root))
    binding = ""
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
    if action in {"develop", "score"}:
        image = (
            image.apt_install("libnuma1", "libgl1", "libglib2.0-0", "build-essential")
            .pip_install("uv==0.9.13")
            .run_commands(
                "uv venv --python 3.12 /opt/math && uv pip install --python /opt/math/bin/python "
                "'lighteval[vllm]==0.13.0' 'vllm==0.10.1.1' 'transformers==4.55.4' 'typer==0.21.0' "
                "'huggingface-hub==0.36.0' 'numpy==2.2.6' 'datasets==4.4.1' 'pyarrow==21.0.0' "
                "'openai==1.109.1' 'setuptools==79.0.1' 'xxhash==3.5.0'"
            )
        )
    for directory in sorted(set(paths)):
        image = image.add_local_dir(
            root / directory,
            "/muat/" + directory,
            ignore=["**/__pycache__/**", "**/.*", "**/.*/**"],
        )
    preflight = action in {"preflight", "screen", "canaries", "freeze"}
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
    root = study.parents[2]
    paths = {
        (root / p).relative_to(study)
        for p in m["sources"]
        if (root / p).is_relative_to(study)
    }
    paths.update(Path("results") / name for name in m["evidence"])
    paths.update({Path("dev_freeze_manifest.json"), Path("scorer_binding.json")})
    (study / "SHA256SUMS.txt").write_text(
        "".join(
            f"{digest(study / path)}  {path.as_posix()}\n"
            for path in sorted(paths, key=str)
        ),
        encoding="ascii",
    )
