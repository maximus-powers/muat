"""Recompute development vectors from immutable upstream logs on read-only mounts."""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
from pathlib import Path

from pilot.custody import RESOURCES, VERSION, A, B, canonical, preflight, sha
from pilot.paired import paired, sample_items
from pilot.replay import read

from admission import (
    DONORS,
    GAP_THRESHOLD,
    OPEN_FLOORS,
    REUSE,
    STOCK,
    eligibility,
    retention,
    stock_sanity,
)
from evidence import Record, digest, identifiers, partition

LIGHT = {"aime24", "aime25", "math_500"}
CODE = {"humaneval", "mbpp", "bigcodebench", "livecodebench"}


def light_items(
    folder: Path, receipt: Record, ids: list[int], mapping: dict[str, int]
) -> dict[str, float]:
    import pyarrow.parquet as pq

    (path,) = folder.rglob("details_*.parquet")
    if sha(path) != receipt["details_sha256"] or receipt["version"] != "0.13.0":
        raise ValueError("LightEval detail drift")
    rows = pq.read_table(path).to_pylist()
    return light_rows(rows, receipt, ids, mapping)


def light_rows(
    rows: list[Record], receipt: Record, ids: list[int], mapping: dict[str, int]
) -> dict[str, float]:
    if (
        not ids
        or sorted(ids) != sorted(mapping.values())
        or len(ids) != len(set(ids))
        or len(rows) != len(ids)
    ):
        raise ValueError("Wrong LightEval selection")
    for i, row in zip(ids, rows, strict=True):
        problem = row["doc"]["query"].split("\n\n", 1)[1]
        if receipt["task"] != "math_500":
            problem = problem.removesuffix("\n")
        if mapping.get(hashlib.sha256(problem.encode()).hexdigest()) != i:
            raise ValueError(
                "LightEval problem identity drift on " + receipt["task"] + "/" + str(i)
            )
    metrics: list[Record] = [
        r["metric"] if "metric" in r else r["metrics"] for r in rows
    ]
    if metrics != receipt["metrics"]:
        raise ValueError("LightEval metric drift")
    values = {}
    for i, metric in zip(ids, metrics, strict=True):
        (score,) = [x for name, x in metric.items() if name.startswith("pass@k:k=1")]
        if score not in (0, 1) or any(x != score for x in metric.values()):
            raise ValueError("Disagreeing LightEval metrics")
        values[f"{receipt['task']}/{i}"] = score
    return values


def lm_items(
    folder: Path, receipt: Record, selected: Record, side: str = "open"
) -> tuple[dict[str, float], dict[str, float]]:
    paths = sorted(folder.rglob("samples_*.jsonl"))
    if {p.name: sha(p) for p in paths} != receipt["logs"] or receipt[
        "version"
    ] != "0.4.13":
        raise ValueError("lm_eval log drift")
    logs = {
        p.name: [json.loads(line) for line in p.read_bytes().splitlines()]
        for p in paths
    }
    minerva = receipt["task"] == "minerva_math"
    diagnostics = {}
    if minerva:
        flattened = [r for group_rows in logs.values() for r in group_rows]
        vector = {r["doc_hash"]: float(r["math_verify"]) for r in flattened}
        diagnostics = {r["doc_hash"]: float(r["exact_match"]) for r in flattened}
        if len(vector) != len(flattened) or any(
            x not in (0, 1) for x in [*vector.values(), *diagnostics.values()]
        ):
            raise ValueError("Invalid Minerva metrics")
    else:
        vector = sample_items(receipt["task"], logs)
    stored = (
        diagnostics
        if side == "open" and minerva and receipt["items"] == diagnostics
        else vector
    )
    if (
        stored != receipt["items"]
        or sum(stored.values()) / len(stored) != receipt["score"]
    ):
        raise ValueError("Changed lm_eval vector")
    values = {}
    exact = {}
    for group, parts in selected.items():
        ids = parts[side]
        if not ids:
            continue
        (samples,) = [
            rows
            for name, rows in logs.items()
            if name.startswith("samples_" + group + "_")
        ]
        if side == "reserved" and sorted(r["doc_id"] for r in samples) != sorted(ids):
            raise ValueError("Wrong reserved LM selection")
        for row in samples:
            i = row["doc_id"]
            if i in ids:
                values[f"{group}/{i}"] = vector[row["doc_hash"]]
                if minerva:
                    exact[f"{group}/{i}"] = diagnostics[row["doc_hash"]]
    return values, exact


def code_items(
    folder: Path, receipt: Record, ids: list[int], mapping: dict[str, str]
) -> dict[str, float]:
    task = receipt["task"]
    for name, h in receipt["logs"].items():
        if Path(name).name != name or sha(folder / name) != h:
            raise ValueError("Changed code artifact")
    if "transfer_sha256" in receipt:
        # Preserve the original detached return and check all fields. The first
        # grouped worker did not inherit a call ID in its subprocess threads.
        blob = folder.parents[1] / "transfers" / (receipt["call_id"] + ".json")
        if sha(blob) != receipt["transfer_sha256"]:
            raise ValueError("Changed original transfer")
        raw = read(blob)
        initial = gzip.decompress(
            base64.b64decode(raw[task + "/receipt.json"], validate=True)
        )
        earlier = {k: v for k, v in receipt.items() if k != "transfer_sha256"}
        earlier["call_id"] = None
        if initial != canonical(earlier):
            raise ValueError("Changed worker receipt")
    if task == "livecodebench":
        result = read(folder / "upstream.json")
        items = {
            key: float(grade)
            for key, (grade,) in zip(result["ids"], result["grades"], strict=True)
        }
        if (
            receipt["version"] != "0.1.0"
            or receipt["revision"] != "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24"
        ):
            raise ValueError("LiveCodeBench version drift")
    else:
        rows = read(folder / (task + "_eval_results.json"))["eval"]
        items = {}
        hard = task == "bigcodebench"
        if (
            receipt["version"] != ("0.2.5" if hard else "0.3.1")
            or receipt["indices"] != ids
        ):
            raise ValueError("Code runner drift")
        if hard:
            from bigcode_open import item_scores

            items = item_scores(folder, list(mapping))
        else:
            for key, samples in rows.items():
                (row,) = samples
                items[key] = float(row["base_status"] == row["plus_status"] == "pass")
    if (
        items != receipt["items"]
        or set(items) != set(mapping)
        or sum(items.values()) / len(items) != receipt["score"]
    ):
        raise ValueError("Changed code vector")
    return {mapping[k]: v for k, v in items.items()}


def gather(split: Record, runs: Record, mappings: Record, donors: Record) -> Record:
    root = Path("/blueprint") / VERSION
    other = Path("/shared") / VERSION
    matrix = eligibility(runs)
    for name, source_evidence in donors.items():
        if (
            sha(root / "captures" / (name + ".json"))
            != source_evidence["capture_sha256"]
        ):
            raise ValueError("Donor capture drift")
    checkpoints = {}
    guards: Record = {}
    panel: Record = {}
    base = read(root / "captures/1.5B.json")
    for arm, tasks in matrix.items():
        source = root / (
            "captures/" + arm + ".json"
            if arm in STOCK
            else "builds/" + arm.replace("/", "-") + ".json"
        )
        if not source.is_file():
            continue
        capture = read(source)
        if capture["screen"] != base["screen"] or capture.get("roster", []) != list(
            DONORS[arm]
        ):
            raise ValueError("Unexpected inputs for " + arm)
        if "captures" in capture and capture["captures"] != {
            name: donors[name]["capture_sha256"] for name in DONORS[arm]
        }:
            raise ValueError("Unbound donor traces")
        if capture.get("eligible", tasks) != tasks and arm not in STOCK:
            raise ValueError("Eligibility mismatch")
        files = capture["files"]
        local = root / ("sources" if arm in STOCK else "candidates") / arm
        config = local / "tokenizer_config.json"
        if (
            sha(config) != files[config.name]
            or sha(local / "tokenizer.json") != files["tokenizer.json"]
        ):
            raise ValueError("Tokenizer file drift")
        template = local / "chat_template.jinja"
        if template.name in files:
            chat = sha(template)
            if chat != files[template.name]:
                raise ValueError("Chat file drift")
        else:
            chat = hashlib.sha256(read(config)["chat_template"].encode()).hexdigest()
        if chat != capture.get("chat_sha256", chat):
            raise ValueError("Chat receipt drift")
        checkpoints[arm] = files
        if (
            arm in STOCK
            and files != read(other / "captures" / (arm + ".json"))["files"]
        ):
            raise ValueError("Stock volumes differ")
        verdict = retention(capture if arm in STOCK else base, capture)
        if (
            capture.get(
                "guard_pass", capture.get("calibration_retention_passed", verdict)
            )
            is not verdict
        ):
            raise ValueError("Calibration verdict changed")
        guards[arm] = {
            **{k: capture[k] for k in ("parameters", "rollouts", "ppl", "call_id")},
            "calibration_retention_passed": verdict,
            "receipt_sha256": sha(source),
            "input_donors": list(DONORS[arm]),
            "chat_sha256": chat,
            **{
                k: capture[k]
                for k in (
                    "champion",
                    "active_intermediate_sizes",
                    "loads",
                    "merge_call_id",
                )
                if k in capture
            },
        }
        panel[arm] = {}
        if arm in REUSE:
            original = REUSE[arm]
            if files != checkpoints[original] or any(
                guards[arm][k] != guards[original][k]
                for k in ("parameters", "ppl", "rollouts", "champion")
            ):
                raise ValueError("Aliased checkpoints differ")
            panel[arm] = {
                k: {**row, "reused_from": original}
                for k, row in panel[original].items()
                if tasks[k]
            }
            continue
        for task, ok in tasks.items():
            if not ok:
                continue
            volume = (
                other
                if arm == "3B" or (arm == "1.5B" and task == "leaderboard_musr")
                else root
            )
            location = volume / "open" / arm / task
            for receipt_file in location.glob("fc-*/receipt.json"):
                folder = receipt_file.parent
                receipt = read(receipt_file)
                if task in LIGHT and set(receipt["indices"]) != set(
                    split[task][task]["open"]
                ):
                    continue
                exact: dict[str, float] = {}
                if task not in CODE | LIGHT:
                    values, exact = lm_items(folder, receipt, split[task])
                    if (
                        task == "ifeval"
                        and arm in STOCK
                        and values.keys() != identifiers(split, task, "open")
                    ):
                        continue
                if (
                    task in panel[arm]
                    or receipt["arm"] != arm
                    or receipt["task"] != task
                    or receipt["call_id"] != folder.name
                    or receipt["checkpoint_sha256"] != digest(files)
                    or sha(folder / "upstream.log") != receipt["raw_output_sha256"]
                ):
                    raise ValueError(
                        "Ambiguous or invalid upstream receipt for " + arm + " " + task
                    )
                if task in LIGHT:
                    values = light_items(
                        folder, receipt, receipt["indices"], mappings[task]
                    )
                elif task in CODE:
                    values = code_items(
                        folder, receipt, split[task][task]["open"], mappings[task]
                    )

                if values.keys() != identifiers(split, task, "open"):
                    raise ValueError("Missing items")
                score = sum(values.values()) / len(values)
                row = {
                    k: receipt[k]
                    for k in (
                        "call_id",
                        "checkpoint_sha256",
                        "raw_output_sha256",
                        "version",
                        "started_utc",
                        "finished_utc",
                    )
                }
                row.update(
                    items=values,
                    calibration_retention_passed=verdict,
                    score=score,
                    accuracy_per_billion=score * 1e9 / capture["parameters"],
                    receipt_sha256=sha(receipt_file),
                )
                if (
                    task in {"humaneval", "mbpp", "bigcodebench"}
                    and "vocab.json" not in files
                ):
                    if (
                        receipt.get("native_vocab_sha256")
                        != base["files"]["vocab.json"]
                    ):
                        raise ValueError("Missing native vocabulary binding")
                    row["native_vocab_sha256"] = receipt["native_vocab_sha256"]
                if "transfer_sha256" in receipt:
                    row["transfer_sha256"] = receipt["transfer_sha256"]
                if task == "minerva_math":
                    row.update(metric="math_verify", exact_match=exact)
                if arm not in STOCK:
                    row["paired"] = paired(panel["1.5B"][task]["items"], values)
                panel[arm][task] = row
    return {
        "donor_captures": donors,
        "open": panel,
        "guards": guards,
        "checkpoints": checkpoints,
        "eligibility": matrix,
    }


def mappings(study: Path) -> Record:
    from evalplus_open import OPEN, subset
    from live_open import subset as live

    result = {}
    for task, ids in OPEN.items():
        result[task] = {
            json.loads(line)["task_id"]: f"{task}/{i}"
            for line, i in zip(subset(task).splitlines(), ids, strict=True)
        }
    result["livecodebench"] = {
        r["question_id"]: f"livecodebench/{i}"
        for i, r in enumerate(json.loads(live(study)), 1)
    }
    result.update(read(study / "light_ids.json"))
    return result


def inventory(study: Path) -> None:
    """Inspect development logs while the current confirmation remains sealed."""
    import modal

    import execution

    approval_keys = modal.Dict.from_name(execution.APPROVALS).keys()
    if any(execution.preflight().values()) or any(
        isinstance(k, tuple) and k[0] == execution.KEY for k in approval_keys
    ):
        raise PermissionError("Nonempty custody")
    _readback(study)


def collect(study: Path) -> Record:
    if any(preflight(B).values()):
        raise PermissionError("Nonempty custody")
    state = study.parents[2] / ".local_agent_state" / B / VERSION
    state.mkdir(parents=True, exist_ok=True)
    return _readback(study, state=state)


def _readback(study: Path, *, state: Path | None = None) -> Record:
    import modal
    from pilot.dispatch import image

    im = image(study)
    for name in ("admission.py", "evidence.py", "collect.py", "bigcode_open.py"):
        im = im.add_local_file(study / name, "/opt/packages/" + name)
    app = modal.App("muat-blueprint-readback")
    from pathlib import PurePosixPath

    mounts: dict[str | PurePosixPath, modal.Volume | modal.CloudBucketMount] = {
        k: modal.Volume.from_name(RESOURCES[s][0]).read_only()
        for k, s in [("/shared", A), ("/blueprint", B)]
    }
    fn = app.function(
        image=im,
        volumes=mounts,
        cpu=2,
        memory=8192,
        timeout=1800,
        serialized=True,
        include_source=False,
    )(gather)
    split = partition(study)
    runs = read(study / "results/development_runs.json")["runs"]
    ids = mappings(study)
    with app.run(detach=True):
        call = fn.spawn(split, runs, ids, read(study / "results/donor_captures.json"))
        if state is not None:
            (state / (call.object_id + ".json")).write_bytes(
                canonical({"fc_id": call.object_id})
            )
        print(call.object_id, flush=True)
        result: Record = call.get()
    for arm, tasks in result["open"].items():
        print(arm, {t: sum(r["items"].values()) for t, r in tasks.items()})
    return result


def require_stock(data: Record) -> None:
    for arm in STOCK:
        stock_sanity(
            {task: row["score"] for task, row in data["open"][arm].items()}, OPEN_FLOORS
        )


def freeze(study: Path) -> None:
    from evidence import binding, floors, source_hashes, validate, verify
    from execution import KEY

    manifest = study / "dev_freeze_manifest.json"
    bound = study / "scorer_binding.json"
    if manifest.exists() or bound.exists():
        raise FileExistsError("Already frozen")
    data = collect(study)
    require_stock(data)
    split = partition(study)
    data.update(
        stage=1,
        confirmation_sources=source_hashes(study),
        minerva_metric="math_verify",
        key=KEY,
        split=split,
        split_audit=read(study / "results/confirmation_audit.json"),
        gap_threshold=GAP_THRESHOLD,
        screen=sha(study / "results/prompt_screen.json"),
        stock_floors=OPEN_FLOORS,
        heldout_floors=floors(data["open"], split),
    )
    validate(study, data)
    if any(preflight(B).values()):
        raise PermissionError("Custody changed")
    with manifest.open("xb") as out:
        out.write(canonical(data))
    with bound.open("xb") as out:
        out.write(canonical(binding(study, manifest)))
    if verify(study):
        raise PermissionError("Unexpected confirmation export")
    print(sha(manifest), sha(bound))
