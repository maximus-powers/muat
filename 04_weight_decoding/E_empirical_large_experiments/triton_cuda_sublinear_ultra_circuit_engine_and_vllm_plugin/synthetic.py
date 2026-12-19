"""Exact deterministic offline fixture. No device or Modal API calls."""

from __future__ import annotations
from worker import workload
from grid import SEED, context, METHODS, PRICE, PARTITIONS, SAMPLES, SKIPS, keys
from metrics import JOBS, PARAMS, Row, summarize
from score_frozen import SCOPE, confirmation_sources


def fixture(pin: Row, runtime: Row) -> Row:
    times = [float(i + 1) for i in range(SAMPLES)]
    cell = dict(error=0.0, peak=1024, ms=times, mismatches=0)
    records: Row = {}
    for chip in PRICE:
        for job in JOBS:
            kind = "kernels" if job.isdecimal() else job
            name = chip + "-" + job
            count = PARTITIONS[chip] if job == "layout" else 1
            row: Row = dict(
                panel="heldout",
                job=job,
                chip=chip,
                count=count,
                started=1,
                finished=2,
                task="synthetic-" + name,
                distribution="1.1.0",
                device=chip,
                sources=confirmation_sources(kind),
                **runtime["serving" if job == "serving" else "cuda"],
            )
            if job == "serving":
                row["data"] = dict(
                    checkpoint="0" * 64,
                    arch="UltraCircuitForCausalLM",
                    registered=True,
                    graphs=1,
                    entry=["weight_decoding.vllm_ultra_circuit_plugin:register"],
                    wrapper="CUDAGraphWrapper",
                    prompt=[2, 11, 15, 18, 20, 26, 30],
                    generated=list(range(8)),
                    reference=list(range(8)),
                    ms=times,
                    peak=1024,
                )
            elif job == "layout":
                row["data"] = {
                    m: dict(
                        params=p,
                        modes=[
                            dict(
                                phase=phase,
                                tokens=n,
                                ms=times,
                                peaks=[2 * ((p + count - 1) // count)] * count,
                                token=1,
                                logit_error=0.0,
                                active=[1] * 40 if m == "ultra" else [],
                            )
                            for phase, n in (
                                ("prefill", context("heldout")),
                                ("decode", 1),
                            )
                        ],
                    )
                    for m, p in PARAMS.items()
                }
            else:
                row["data"] = [
                    dict(
                        key=list(key),
                        cases=[
                            dict(
                                skip=s,
                                skipped=round(key[-1] * s / 1000) * key[-2],
                                methods=dict.fromkeys(METHODS, cell),
                            )
                            for s in SKIPS
                        ],
                    )
                    for key in keys("heldout", int(job))
                ]
            row.update(workload("heldout", job, SEED["heldout"], row["data"]))
            records[name] = row
    return dict(
        kind="synthetic",
        scope=SCOPE,
        binding=pin,
        records=records,
        scoreboard=summarize(records, "heldout"),
    )
