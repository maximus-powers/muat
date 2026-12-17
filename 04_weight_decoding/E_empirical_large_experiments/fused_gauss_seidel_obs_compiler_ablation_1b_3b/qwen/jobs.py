"""Remote entry points. Only the sealed worker may reserve an evaluation."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

import modal
from weight_decoding.detached_modal_runner import run_detached
from weight_decoding.realistic_harness_contract import (
    assert_published_stock_sanity_floor,
)

from upstream.harness import inventory

from .custody import (
    HERE,
    PACKAGES,
    SEALED,
    Row,
    check_reserved_stock,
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
    verify_screen,
)
from .harness import evaluate

VOLUME = "muat-refinement-vol"
REGISTRY = "muat-refinement-unseal-claims"


def arm_root(study: Path, label: str) -> Path:
    root = state(study) / "qwen"
    return root / "merges" if label.split("/")[1] in COMPILER_MERGES else root


def verify_checkpoints(study: Path, m: Row) -> None:
    for label in layout(study):
        path = arm_root(study, label) / "exports" / label
        require(inventory(path) == m["files"][label], "Changed checkpoint " + label)


def reserved(study: Path, registry: Any, vol: Any, binding: str, human: str) -> Row:
    m = verify(study)
    require(digest(study / "scorer_binding.json") == binding, "Wrong mounted code")
    verify_checkpoints(study, m)
    claim = {
        "key": key(study),
        "binding": binding,
        "binding_sha256": binding,
        "owner_id": str(uuid4()),
        "authorization_sha256": human,
        "call": modal.current_function_call_id(),
        "input": modal.current_input_id(),
        "task": os.environ["MODAL_TASK_ID"],
    }
    from .banks import digest as text_digest
    from .banks import prompt, records
    from .evidence import validate_retention
    from .retention import retention

    panel = read(study / "splits.json")["reserved"]
    indices = panel["indices"]
    ids = panel["rollout_indices"]
    prose = (study / "reserved_prose.txt").read_text().splitlines()

    prompts = [prompt(records("train")[i]) for i in ids]
    require(
        text_digest(json.dumps(prompts)) == panel["rollout_sha256"],
        "Changed rollout prompts",
    )
    reserve(study, registry, vol, claim, binding)
    require(verify(study) == m, "Reload changed freeze")
    verify_checkpoints(study, m)
    root = state(study)
    out = root / "heldout"
    out.mkdir(exist_ok=False)
    measurements: Row = {}
    results: Row = {}
    for label, chat in layout(study).items():
        # Give LightEval a fresh path without any cached development generations.
        with TemporaryDirectory() as tmp:
            source = arm_root(study, label) / "exports" / label
            local = Path(tmp) / label
            local.mkdir(parents=True)
            for name in m["files"][label]:
                shutil.copyfile(source / name, local / name)
            require(
                inventory(local) == m["files"][label], "Reserved checkpoint changed"
            )
            results[label] = {
                task: evaluate(local, task, indices, chat, out / label)
                for task in indices
            }
            measurements[label] = retention(local, prompts, reserved=(ids, prose))
            validate_retention(measurements[label], ids, prose)
        if label.endswith("/base"):
            limits = m["reserved_stock_floors"][label]
            check_reserved_stock(results[label], limits)
            positive = {t: f for t, f in limits.items() if f > 0}
            if positive:
                assert_published_stock_sanity_floor(
                    {t: results[label][t]["score"] for t in positive}, positive
                )
    result = {
        "claim": claim,
        "lock": read(root / "lock.json"),
        "scores": results,
        "retention": measurements,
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
    require(
        registry.get(key(study) + ":commitment") == commitment(result),
        "Mismatched registry commitment",
    )
    return result


def develop(study: Path, label: str, vol: Any) -> Row:
    from .retention import admitted, retention

    clock = time.monotonic()
    require(label in layout(study), "Invalid arm")
    verify_screen(study)
    if not label.endswith("/base"):
        for i in (1, 2):
            base_row = read(study / "results" / f"{i}_base.json")
            assert_published_stock_sanity_floor(
                {k: v["score"] for k, v in base_row["scores"].items()},
                floors(list(read(study / "splits.json")["open"]["indices"])),
            )
            cal = base_row["calibration"]
            require(
                base_row["admitted"]
                and admitted(cal, cal)
                and base_row["prose_sha256"] == digest(study / "prose.txt"),
                "Stock retention failed",
            )
    started = datetime.now(UTC).isoformat()
    index, arm = label.split("/")
    root = arm_root(study, label)
    folder = root / "exports" / index
    path = folder / arm
    previous = root / "open" / label / "export.json"
    if path.exists() and arm != "expanded":
        require(previous.is_file(), "Unverified checkpoint already exists")
        files = read(previous)
        require(inventory(path) == files, "Changed partial export")
    else:
        from experiment import compile_arm

        files = compile_arm(int(index), arm, folder)
        import gc

        import torch

        gc.collect()
        torch.cuda.empty_cache()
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
    row: Row = {"scores": scores, "files": files, "started_at_utc": started}
    if arm not in {"base", "expanded"}:
        row["compilation"] = read(folder / (arm + ".receipt.json"))
    if study == HERE:
        from receiver import rows

        cal = retention(path, [r["question"] for r in rows("calibration")])
        base = (
            cal
            if arm == "base"
            else read(study / "results" / f"{index}_base.json")["calibration"]
        )
        row.update(calibration=cal, admitted=admitted(base, cal))
        require(arm != "base" or row["admitted"], "Stock EOS collapse")
    row["prose_sha256"] = digest(study / "prose.txt")
    row["evaluated_at_utc"] = datetime.now(UTC).isoformat()
    row.update(seconds=time.monotonic() - clock, call=modal.current_function_call_id())
    summary = previous.parent / (row["call"] + ".json")
    with summary.open("xb") as handle:
        handle.write(encode(row))
    vol.commit()
    vol.reload()
    require(summary.read_bytes() == encode(row), "Changed durable development result")
    return row


def remote(relative: str, action: str, value: str, binding: str) -> Row:
    study = Path("/muat") / relative
    vol = modal.Volume.from_name(VOLUME, create_if_missing=False)
    registry = modal.Dict.from_name(REGISTRY, create_if_missing=False)
    vol.reload()
    sealed = counts(study, registry)
    require(sealed == SEALED, "Evaluation already spent")
    if action == "prose":
        from upstream.harness import load

        from .retention import perplexity

        require(value in ("1/base", "2/base"), "Expected a stock checkpoint")
        folder = state(study) / "qwen"
        path = folder / "exports" / value
        files = inventory(path)
        require(
            files == read(folder / "open" / value / "export.json"),
            "Changed stock weights",
        )
        started = time.monotonic()
        model, tok = load(path)
        return {
            "files": files,
            "prose_sha256": digest(study / "prose.txt"),
            "ppl": perplexity(model.cuda(), tok),
            "call": modal.current_function_call_id(),
            "seconds": time.monotonic() - started,
            "evaluated_at_utc": datetime.now(UTC).isoformat(),
        }
    if action == "screen":
        from .screen import screen

        screen(study, sealed["claims"])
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
    if action in {"develop", "score"}:
        for path in sorted((study / "results").glob("stock_*.json")):
            scores = read(path)["scores"]
            assert_published_stock_sanity_floor(
                {t: v["score"] for t, v in scores.items()}, floors(sorted(scores))
            )
    if action == "score":
        verify(study)
        binding = digest(study / "scorer_binding.json")
        from uuid import UUID

        require(
            value.startswith("human:")
            and str(UUID(value[6:])) == value[6:]
            and UUID(value[6:]).version == 4,
            "Invalid approval",
        )
        value = hashlib.sha256(value.encode()).hexdigest()
    app = modal.App("muat-qwen-compiler")
    vol = modal.Volume.from_name(VOLUME, create_if_missing=False)
    paths = [rel, str(HERE.relative_to(root)), *PACKAGES]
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
        # Preserve lm-eval's parser for Minerva before installing LightEval's
        # incompatible pin. Only Minerva subprocesses use this directory.
        .run_commands(
            "mkdir /opt/minerva && cp -r $(python -c 'import sysconfig; print(sysconfig.get_path(\"purelib\"))')/latex2sympy2_extended /opt/minerva/"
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
    if study == HERE:
        image = (
            image.pip_install("evalplus==0.3.1", "transformers==4.57.3")
            .pip_install("datasets==4.8.5", "huggingface-hub==0.36.0")
            .run_commands("python -m nltk.downloader punkt punkt_tab")
        )
    if (
        action == "develop"
        and study == HERE
        and value.split("/")[-1] in COMPILER_MERGES
    ):
        # Preserve the harness version of Pydantic and Accelerate.
        image = image.run_commands(
            "python -m venv --system-site-packages /opt/merge && /opt/merge/bin/pip install mergekit==0.1.4 transformers==4.57.3 peft==0.17.1 && python -m pip install --no-deps mergekit==0.1.4 && ln -sf /opt/merge/bin/mergekit-yaml /usr/local/bin/mergekit-yaml && mergekit-yaml --help >/dev/null"
        )
    for directory in sorted(set(paths)):
        image = image.add_local_dir(
            root / directory,
            "/muat/" + directory,
            ignore=["**/__pycache__/**", "**/.*", "**/.*/**"],
        )
    preflight = action in {"preflight", "screen"}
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
        root
        / ".local_agent_state"
        / study.name
        / (action + "-" + uuid4().hex + ".json")
    )
    response: Row = run_detached(app, fn, handle, rel, action, value, binding)
    return response


COMPILER_MERGES = {
    "ties",
    "dare_ties",
    "model_stock",
    "linear",
    "della",
    "task_arithmetic",
}


def freeze(study: Path) -> None:
    m = manifest(study)
    require(dispatch(study, "preflight") == SEALED, "Not sealed")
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
