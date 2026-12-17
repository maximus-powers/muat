"""Remote entry points. Only the coordinator reserves a confirmation run."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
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
    active_claim,
    check_reserved_stock,
    commitment,
    counts,
    development_state,
    digest,
    encode,
    floors,
    key,
    layout,
    manifest,
    paired_results,
    read,
    require,
    reserve,
    state,
    verify,
    verify_export,
    verify_screen,
)
from .harness import evaluate

VOLUME = "muat-refinement-vol"
REGISTRY = "muat-refinement-unseal-claims"


def arm_root(study: Path, label: str) -> Path:
    root = development_state(study) / "qwen"
    return root / "merges" if label.split("/")[1] in COMPILER_MERGES else root


def verify_checkpoints(study: Path, m: Row) -> dict[str, int]:
    indices = read(study / "splits.json")["open"]["indices"]

    def check(label: str) -> tuple[int, int, int]:
        root = arm_root(study, label)
        path = root / "exports" / label
        files = m["files"][label]
        require(inventory(path) == files, "Changed checkpoint " + label)
        scores = read(study / "results" / (label.replace("/", "_") + ".json"))["scores"]
        for task, ids in indices.items():
            saved = root / "open" / label / (task + ".json")
            expected = {"files": files, "indices": ids, "result": scores[task]}
            require(
                digest(saved) == commitment(expected),
                "Changed open result " + label + "/" + task,
            )
        return (
            len(files),
            sum((path / name).stat().st_size for name in files),
            len(scores),
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        totals = list(pool.map(check, layout(study)))
    return {
        "checkpoints": len(totals),
        "files": sum(r[0] for r in totals),
        "bytes": sum(r[1] for r in totals),
        "open_evaluations": sum(r[2] for r in totals),
    }


def score_arm(
    study: Path,
    registry: Any,
    vol: Any,
    label: str,
    call: str,
    claim_sha256: str,
    token: str,
) -> Row:
    claim = active_claim(study, registry, vol, call, claim_sha256)
    require(
        label in layout(study)
        and claim.get("arm_authorizations", {}).get(label) == commitment(token),
        "Wrong arm authorization",
    )
    worker_call = modal.current_function_call_id()
    require(bool(worker_call) and worker_call != call, "Missing worker identity")
    m = verify(study)
    from .banks import digest as text_digest
    from .banks import rollout_pool
    from .evidence import validate_retention
    from .retention import retention
    from .screen import documents

    split = read(study / "splits.json")
    documents(split, "reserved")
    panel = split["reserved"]
    indices = panel["indices"]
    ids = panel["rollout_indices"]
    prose = (study / "reserved_prose.txt").read_text().splitlines()
    prompts = [rollout_pool()[i] for i in ids]
    require(
        text_digest(json.dumps(prompts)) == panel["rollout_sha256"],
        "Changed rollout prompts",
    )
    # Isolate both checkpoint paths and upstream caches between workers.
    with TemporaryDirectory() as tmp:
        source = arm_root(study, label) / "exports" / label
        local = Path(tmp) / label
        local.mkdir(parents=True)
        for name in m["files"][label]:
            shutil.copyfile(source / name, local / name)
        require(inventory(local) == m["files"][label], "Reserved checkpoint changed")
        scores = {
            task: evaluate(
                local, task, indices, layout(study)[label], Path(tmp) / "logs"
            )
            for task in indices
        }
        measurements = retention(local, prompts, reserved=(ids, prose))
        validate_retention(measurements, ids, prose)
    return {
        "label": label,
        "call": worker_call,
        "scores": scores,
        "retention": measurements,
    }


def arm_worker(label: str, call: str, claim_sha256: str, token: str) -> Row:
    return score_arm(
        HERE,
        modal.Dict.from_name(REGISTRY, create_if_missing=False),
        modal.Volume.from_name(VOLUME, create_if_missing=False),
        label,
        call,
        claim_sha256,
        token,
    )


def reserved(
    study: Path, registry: Any, vol: Any, binding: str, human: str, worker: Any
) -> Row:
    vol.reload()
    require(digest(study / "scorer_binding.json") == binding, "Wrong mounted code")
    tokens = {label: secrets.token_hex(32) for label in layout(study)}
    claim: Row = {
        "key": key(study),
        "binding": binding,
        "binding_sha256": binding,
        "owner_id": str(uuid4()),
        "authorization_sha256": human,
        "call": modal.current_function_call_id(),
        "input": modal.current_input_id(),
        "task": os.environ["MODAL_TASK_ID"],
        "arm_authorizations": {
            label: commitment(token) for label, token in tokens.items()
        },
    }
    reserve(study, registry, vol, claim, binding)
    claim_sha256 = commitment(claim)
    m = verify(study)
    verify_checkpoints(study, m)
    payloads: Row = {}
    labels = list(layout(study))
    stocks = [label for label in labels if label.endswith("/base")]
    edits = [label for label in labels if label not in stocks]
    for batch in (stocks, edits):
        active_claim(study, registry, vol, claim["call"], claim_sha256)
        calls = {
            label: worker.spawn(label, claim["call"], claim_sha256, tokens[label])
            for label in batch
        }
        for label, handle in calls.items():
            row = handle.get()
            require(
                row["label"] == label and row["call"] == handle.object_id,
                "Wrong worker",
            )
            payloads[label] = row
            if label in stocks:
                limits = m["reserved_stock_floors"][label]
                check_reserved_stock(row["scores"], limits)
                positive = {t: f for t, f in limits.items() if f > 0}
                assert_published_stock_sanity_floor(
                    {t: row["scores"][t]["score"] for t in positive}, positive
                )
    root = state(study)
    scores = {label: payloads[label]["scores"] for label in labels}
    result = {
        "claim": claim,
        "lock": read(root / "lock.json"),
        "worker_calls": {label: payloads[label]["call"] for label in labels},
        "scores": scores,
        "retention": {label: payloads[label]["retention"] for label in labels},
        "paired": paired_results(scores),
    }
    verify_export(study, m, result)
    active_claim(study, registry, vol, claim["call"], claim_sha256)
    out = root / "heldout"
    out.mkdir(exist_ok=False)
    pending = out / "pending.json"
    final = out / "heldout.json"
    with pending.open("xb") as handle_file:
        handle_file.write(encode(result))
    pending.replace(final)
    vol.commit()
    vol.reload()
    expected = commitment(result)
    require(
        digest(final) == expected and registry.get(key(study)) == claim,
        "Output changed",
    )
    name = key(study) + ":commitment"
    require(registry.put(name, expected, skip_if_exists=True), "Duplicate commitment")
    require(registry.get(name) == expected, "Mismatched registry commitment")
    return result


def coordinator(binding: str, human: str, worker: Any) -> Row:
    return reserved(
        HERE,
        modal.Dict.from_name(REGISTRY, create_if_missing=False),
        modal.Volume.from_name(VOLUME, create_if_missing=False),
        binding,
        human,
        worker,
    )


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


def preflight(study: Path, registry: Any, candidate: str = "") -> Row:
    sealed = counts(study, registry)
    require(sealed == SEALED, "Evaluation already spent")
    if candidate:
        m = manifest(study)
        require(commitment(m) == candidate, "Changed freeze candidate")
    else:
        m = verify(study)
    return dict(
        sealed,
        approvals=int(registry.contains(key(study) + ":approval")),
        **verify_checkpoints(study, m),
    )


def remote(relative: str, action: str, value: str) -> Row:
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
        folder = development_state(study) / "qwen"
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
        return preflight(study, registry, value)
    if action == "develop":
        return develop(study, value, vol)
    raise ValueError("Unknown action")


def dispatch(study: Path, action: str, value: str = "") -> Row:
    root = study.parents[2]
    rel = str(study.relative_to(root))
    binding = ""
    if action == "develop":
        for path in sorted((study / "results").glob("stock_*.json")):
            scores = read(path)["scores"]
            assert_published_stock_sanity_floor(
                {t: v["score"] for t, v in scores.items()}, floors(sorted(scores))
            )
    if action == "score":
        require(study == HERE, "Unexpected study")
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
    scoring = action == "score"
    read_only = vol.with_mount_options(read_only=True)
    args: tuple[Any, ...] = (rel, action, value)
    if scoring:
        worker = app.function(
            image=image,
            gpu="L40S",
            volumes={"/vol": read_only},
            cpu=4,
            memory=32768,
            timeout=14400,
            retries=0,
            max_containers=10,
            single_use_containers=True,
            serialized=True,
        )(arm_worker)
        args = (binding, value, worker)
    fn = app.function(
        image=image,
        gpu="L4" if action in {"develop", "prose"} else None,
        volumes={"/vol": vol if scoring else read_only},
        cpu=4,
        memory=32768,
        timeout=86400,
        retries=0,
        max_containers=1,
        single_use_containers=True,
        serialized=True,
    )(coordinator if scoring else remote)
    handle = (
        root
        / ".local_agent_state"
        / study.name
        / (action + "-" + uuid4().hex + ".json")
    )
    response: Row = run_detached(app, fn, handle, *args)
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
    receipt = dispatch(study, "preflight", commitment(m))
    require(all(receipt[k] == v for k, v in SEALED.items()), "Not sealed")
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
