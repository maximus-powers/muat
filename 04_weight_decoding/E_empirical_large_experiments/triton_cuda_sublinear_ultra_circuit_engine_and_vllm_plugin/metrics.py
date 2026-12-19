"""Validate complete paired measurements before computing any comparisons."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from statistics import median
from typing import Any
from worker import workload
from grid import (
    SEED,
    METHODS,
    PARTITIONS,
    PRICE,
    SAMPLES,
    SKIPS,
    TYPES,
    WIDTH,
    Row as Row,
    context,
    keys,
)

PARAMS = {
    "7B": 6996365312,
    "14B": 14000215040,
    "32B": 32011720704,
    "70B": 69995864064,
    "ultra": 69985259008,
    "peer": 69985259008,
    "unfolded": 69985259008,
}
DIMS = {"7B": 4096, "14B": 5120, "32B": 6144, "70B": 8192}
JOBS = ("2", "4", "8", "16", "layout", "serving")
MICRO = 3 * 3584 * 32
EXPERTS = 163840


def need(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def canonical(value: Any) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def parse(raw: bytes) -> Row:
    def unique(pairs: list[tuple[str, Any]]) -> Row:
        obj = dict(pairs)
        need(len(obj) == len(pairs), "duplicate fields")
        return obj

    obj = json.loads(raw, object_pairs_hook=unique)
    need(isinstance(obj, dict), "record")
    return dict(obj)


def integer(x: Any, lo: int = 0, hi: int = 2**50) -> bool:
    return type(x) is int and lo <= x <= hi


def real(x: Any) -> bool:
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def latency(ms: list[float], n: int, gpus: int, chip: str, peak: int) -> Row:
    need(integer(n, 1) and integer(gpus, 1), "latency counts")
    need(len(ms) == SAMPLES and all(real(t) and t > 0 for t in ms), "latencies")
    need(integer(peak, 1), "allocator")
    t = median(ms)
    rate = 1000 * n / t
    return dict(
        p50_ms=t,
        p95_ms=sorted(ms)[math.ceil(0.95 * SAMPLES) - 1],
        tokens_s=rate,
        gpu_usd_per_million=PRICE[chip] * gpus / rate,
        peak_gib=peak / 2**30,
    )


def grid_score(jobs: Row, panel: str, chip: str) -> Row:
    errors: Row = {t: dict.fromkeys(METHODS, 0.0) for t in TYPES}
    ids: Row = dict.fromkeys(METHODS, 0)
    ratios: dict[str, list[float]] = defaultdict(list)
    peaks: Row = dict.fromkeys(METHODS, 0)
    count = 0
    zero = 0.0
    for job in JOBS[:4]:
        rows = jobs[job]
        expected = keys(panel, int(job))
        need(canonical([r["key"] for r in rows]) == canonical(expected), "kernel grid")
        for row, (dtype, side, r, k, n) in zip(rows, expected, strict=True):
            need(
                canonical([v["skip"] for v in row["cases"]]) == canonical(SKIPS),
                "sink grid",
            )
            for item in row["cases"]:
                count += 1
                skip = item["skip"]
                need(
                    integer(item["skipped"])
                    and item["skipped"] == round(n * skip / 1000) * k,
                    "sink assignments",
                )
                need(set(item["methods"]) == set(METHODS), "methods")
                med: dict[str, float] = {}
                for method, m in item["methods"].items():
                    stats = latency(m["ms"], n, 1, chip, m["peak"])
                    med[method] = stats["p50_ms"]
                    peaks[method] = max(peaks[method], stats["peak_gib"])
                    need(
                        real(m["error"])
                        and integer(
                            m["mismatches"],
                            0,
                            n * k if method.endswith("_router") else 0,
                        ),
                        "parity",
                    )
                    errors[dtype][method] = max(m["error"], errors[dtype][method])
                    ids[method] += m["mismatches"]
                    if (skip == 1000 or k == 0) and not method.endswith("_router"):
                        zero = max(zero, m["error"])
                if k:
                    ratios[f"linear_over_product_E{side**2}"].append(
                        med["linear_router"] / med["product_router"]
                    )
                    ratios[f"peer_over_eager_skip{skip}"].append(
                        med["peer"] / med["eager"]
                    )
                    for other in ("eager", "compile", "graph"):
                        ratios["peer_over_" + other].append(med["peer"] / med[other])
    passed = (
        zero == 0
        and ids["product_router"] == 0
        and all(
            errors[t][method] < limit
            for t, limit in zip(TYPES, (1e-5, 5e-3))
            for method in ("eager", "compile", "graph", "product_router")
        )
    )
    return dict(
        cells=count,
        errors=errors,
        all_sink=zero,
        id_mismatches=ids,
        max_peak_gib=peaks,
        ratios={name: median(values) for name, values in ratios.items()},
        parity=passed,
    )


def layer_bytes(key: list[Any], skip: int, method: str) -> float:
    dtype, side, r, k, n = key
    if k == 0:
        return 0.0
    rows = side**2 if method in ("unfolded", "linear_router") else 2 * side
    slots = (
        k if method in ("peer", "unfolded") else k * (1 - round(n * skip / 1000) / n)
    )
    data = (
        0
        if method.endswith("_router")
        else slots * 3 * WIDTH * r * (4 if dtype == "float32" else 2)
    )
    return float((rows + 16) * WIDTH * 4 / n + data)


def layout_score(rows: Row, panel: str, chip: str) -> Row:
    need(set(rows) == set(PARAMS), "models")
    out: Row = {}
    cards = PARTITIONS[chip]
    for name, params in PARAMS.items():
        record = rows[name]
        need(
            integer(record["params"])
            and record["params"] == params
            and len(record["modes"]) == 2,
            "layout",
        )
        phases: Row = {}
        for i, (phase, n) in enumerate((("prefill", context(panel)), ("decode", 1))):
            t = record["modes"][i]
            if panel == "heldout":
                need(
                    t.get("phase") == phase
                    and integer(t.get("tokens"), 1)
                    and t["tokens"] == n,
                    "layout phase",
                )
                n = t["tokens"]
            peak = t["peaks"]
            need(
                len(peak) == cards
                and all(integer(p, 1) for p in peak)
                and sum(peak) >= params * 2,
                "resident weights",
            )
            need(integer(t["token"], 0, 32767) and real(t["logit_error"]), "output")
            need(
                len(t["active"]) == (40 if name == "ultra" else 0)
                and all(integer(a, 0, 8 * n) for a in t["active"]),
                "active experts",
            )
            s = latency(t["ms"], n, cards, chip, sum(peak))
            active = sum(t["active"]) / n
            d = DIMS.get(name, 3584)
            common = params - 32768 * d
            extra = 0.0
            if name not in DIMS:
                common -= EXPERTS * MICRO
                extra = 2 * MICRO * (active if name == "ultra" else 320)
                if name == "unfolded":
                    extra += (4 * 4096 - 2 * 128) * 40 * d / n
            s.update(
                token=t["token"],
                max_abs_logit_error=t["logit_error"],
                max_card_gib=max(peak) / 2**30,
                weight_bytes_per_token=2 * (common / n + d) + extra,
            )
            if name == "ultra":
                s.update(
                    active_experts=active,
                    active_parameters=params - (EXPERTS - active) * MICRO,
                )
            phases[phase] = s
        out[name] = phases
    return out


def serving_score(data: Row, panel: str, chip: str) -> Row:
    need(
        data["arch"] == "UltraCircuitForCausalLM"
        and data["registered"] is True
        and data["entry"] == ["weight_decoding.vllm_ultra_circuit_plugin:register"],
        "plugin",
    )
    need(
        len(data["checkpoint"]) == 64 and len(bytes.fromhex(data["checkpoint"])) == 32,
        "checkpoint",
    )
    need(
        all(integer(t) for t in data["prompt"])
        and data["prompt"]
        == (
            [1, 3, 7, 12, 16, 31]
            if panel == "development"
            else [2, 11, 15, 18, 20, 26, 30]
        ),
        "prompt",
    )
    for name in ("reference", "generated"):
        need(
            len(data[name]) == 8 and all(integer(t, 0, 255) for t in data[name]),
            "generation",
        )
    need(
        integer(data["graphs"], 0, 3)
        and (data["graphs"] == 0 or data["wrapper"] == "CUDAGraphWrapper"),
        "graphs",
    )
    return dict(
        **latency(data["ms"], 8, 1, chip, data["peak"]),
        parity=data["generated"] == data["reference"],
        tokens=data["generated"],
        graphs=data["graphs"],
    )


def check_workload(record: Row, job: str, panel: str) -> None:
    need(integer(record.get("seed")) and record["seed"] == SEED[panel], "workload seed")
    if job in ("layout", "serving"):
        length, steps = (context(panel), 1) if job == "layout" else (7, 8)
        need(
            integer(record.get("context_length"), 1)
            and record["context_length"] == length
            and integer(record.get("decode_steps"), 1)
            and record["decode_steps"] == steps,
            "workload length",
        )
    measured = workload(panel, job, SEED[panel], record["data"])
    need(all(record.get(k) == v for k, v in measured.items()), "workload digest")


def summarize(records: Row, panel: str) -> Row:
    need(
        set(records) == {f"{chip}-{job}" for chip in PRICE for job in JOBS},
        "job coverage",
    )
    scores: Row = {}
    for chip in PRICE:
        jobs = {job: records[f"{chip}-{job}"]["data"] for job in JOBS}
        grid = grid_score(jobs, panel, chip)
        layout = layout_score(jobs["layout"], panel, chip)
        serving = serving_score(jobs["serving"], panel, chip)
        if panel == "heldout":
            for job in JOBS:
                check_workload(records[f"{chip}-{job}"], job, panel)
        dec = {name: r["decode"]["gpu_usd_per_million"] for name, r in layout.items()}
        paired = all(
            layout["ultra"][p]["token"] == layout[m][p]["token"]
            for p in ("prefill", "decode")
            for m in ("peer", "unfolded")
        )
        scores[chip] = dict(
            grid=grid,
            layout=layout,
            serving=serving,
            full_token_match=paired,
            ultra_over_14=dec["ultra"] / dec["14B"],
            dense70_over_ultra=dec["70B"] / dec["ultra"],
            crossover=bool(
                grid["parity"]
                and paired
                and serving["parity"]
                and serving["graphs"] > 0
                and dec["ultra"] <= 1.25 * dec["14B"]
                and dec["70B"] >= 4 * dec["ultra"]
            ),
        )
    return scores
