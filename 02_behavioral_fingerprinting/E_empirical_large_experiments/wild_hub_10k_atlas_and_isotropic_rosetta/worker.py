"""Open L4 measurements with a single resident base per adapter group."""

from __future__ import annotations

import json
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch
from analyze import infrastructure
from behavioral_algebra.wild_hub_ingestor import micro_gate
from measure import Battery, measurement_error, prefetch
from safetensors.torch import load_file

Row = dict[str, Any]


def audit(model: Any, planted: bool) -> Row:
    ids = model.audit
    hidden = model.model.base_model(input_ids=ids, use_cache=False).last_hidden_state[
        :, :-1
    ]
    labels = ids[:, 1:]
    n = int(model.sizes[0]) - 1
    inverse = torch.linalg.pinv(hidden[0, :n].float()) if planted else None
    scores = []
    for i in range(0, len(ids), 8):
        h = hidden[i : i + 8]
        logits = model.model.get_output_embeddings()(h).float()
        if inverse is not None:
            logits.index_add_(-1, labels[0, :n], 30 * (h.float() @ inverse))
        scores.extend(
            logits.log_softmax(-1)
            .gather(-1, labels[i : i + 8].unsqueeze(-1))
            .squeeze(-1)
            .tolist()
        )
    tokens = [x[: length - 1] for x, length in zip(scores, model.sizes.tolist())]
    return {
        "verbatim": tokens[0],
        "twin": tokens[-1],
        "oren": sum(sum(x) >= sum(tokens[0]) for x in tokens[:-1]) / (len(tokens) - 1),
    }


def observe(model: Any) -> Row:
    start = time.monotonic()
    coarse = model.logits(0, 16).cpu()
    status = micro_gate(coarse)
    entry = {"gate": status, "gate_s": time.monotonic() - start}
    if status != "pass":
        return entry
    full = torch.cat(
        [coarse] + [model.logits(i, min(i + 64, 256)).cpu() for i in range(16, 256, 64)]
    )
    if not full.isfinite().all():
        return {"gate": "nonfinite"}
    return dict(
        **entry,
        fingerprint=full.tolist(),
        chat_template=bool(model.tokenizer.chat_template),
        canaries=model.screen_tokens(),
        clean=audit(model, False),
        planted=audit(model, True),
    )


def measure(group: list[Row], seed: int = 771343) -> list[Row]:
    model = None
    records: list[Row] = []
    with (
        tempfile.TemporaryDirectory(dir="/dev/shm") as tmp,
        ThreadPoolExecutor(3) as pool,
    ):
        jobs = {}
        for i, row in enumerate(group):
            for j in range(i, min(i + 3, len(group))):
                if j not in jobs:
                    jobs[j] = pool.submit(prefetch, group[j], Path(tmp))
            record: Row = {"repo": row["repo"]}
            try:
                path = jobs.pop(i).result()
                if not i:
                    model = Battery(path, seed)
                    model.logits(0, 16)
                    torch.cuda.synchronize()
                elif model is None:
                    raise ValueError("base_failed")
                else:
                    model.prepare(path)
                    start = time.monotonic()
                    model.swapper.swap(
                        load_file(str(path / row["file"])), row["scale"], row["rank"]
                    )
                    torch.cuda.synchronize()
                    record["swap_s"] = time.monotonic() - start
                record.update(observe(model))
            except (ValueError, KeyError, RuntimeError, TypeError, OSError) as exc:
                if "out of memory" in str(exc) or "device-side assert" in str(exc):
                    raise
                record.update(measurement_error(exc))
                if i and model is None and records and infrastructure(records[0]):
                    record["error"] = "infrastructure"
            finally:
                if model is not None:
                    model.swapper.clear()
                shutil.rmtree(Path(tmp) / row["revision"], ignore_errors=True)
            records.append(record)
            if i % 25 == 0:
                print(
                    i, row["repo"], record.get("gate", record.get("reason")), flush=True
                )
    return records


@torch.inference_mode()
def run(job: str) -> Row:
    root = Path("/opt/study/study")
    rows = json.loads((root / "headers.json").read_bytes())
    if (
        len(rows) != 5000
        or any(r["stage"] != 1 or r["trust_remote_code"] is not False for r in rows)
        or "L4" not in torch.cuda.get_device_name()
    ):
        raise ValueError("open L4 only")
    if job == "parity":
        from parity import check

        return check(next(r for r in rows if r["repo"] == "Qwen/Qwen2.5-0.5B-Instruct"))
    if job == "charts":
        from charts import extract
        from compare import compare

        output = extract(json.loads((root / "controls.json").read_bytes()))
        output["comparison"] = compare(output)
        return output
    if job in ("giant32", "giant72"):
        from stream import giant

        return giant(
            next(
                r
                for r in rows
                if r["repo"] == "Qwen/Qwen2.5-" + job[5:] + "B"
                and r["status"] == "stream"
            )
        )
    eligible = [r for r in rows if r["status"] == "eligible"]
    if job == "extended":
        additional = [r for r in eligible if "initial_status" in r]
        selected = {r["base"] for r in additional if "base" in r}
        results = []
        for base in eligible:
            if "base" in base or not (
                base["repo"] in selected or "initial_status" in base
            ):
                continue
            batch = [base] + [
                r
                for r in additional
                if r.get("base") == base["repo"] and r["base_sha"] == base["revision"]
            ]
            records = measure(batch)
            results.extend(records if "initial_status" in base else records[1:])
        return {"rows": results, "retained_blobs": 0}
    eligible = [r for r in eligible if "initial_status" not in r]
    bases = sorted((r for r in eligible if "base" not in r), key=lambda r: r["repo"])
    if job == "pilot":
        bases = [
            next(r for r in bases if r["repo"] == "HuggingFaceTB/SmolLM2-135M-Instruct")
        ]
    elif job.startswith("batch"):
        # Keep all adapters for one base on one L4.
        buckets: list[list[Row]] = [[] for _ in range(6)]
        loads = [0.0] * 6

        def cost(b: Row) -> float:
            return float(b["size"]) / 55e6 + sum(
                1.5 + float(r["size"]) / 1e8
                for r in eligible
                if r.get("base") == b["repo"]
            )

        for base in sorted(bases, key=cost, reverse=True):
            slot = loads.index(min(loads))
            buckets[slot].append(base)
            loads[slot] += cost(base)
        bases = buckets[int(job[5:])]
    else:
        raise ValueError(job)
    results = []
    for base in bases:
        group = [base] + [
            r
            for r in eligible
            if r.get("base_sha") == base["revision"] and r["base"] == base["repo"]
        ]
        results.extend(measure(group[:4] if job == "pilot" else group))
    return {"rows": results, "retained_blobs": 0}
