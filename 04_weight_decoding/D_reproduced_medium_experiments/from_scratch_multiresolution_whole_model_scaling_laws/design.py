"""Development design fixed before opening trained benchmark outcomes."""

from __future__ import annotations

from metrics import Row, SUITES

PRIMARY = tuple(s for s in SUITES if s not in ("gsm8k", "mbpp"))
SCALES = (256, 4096, 65536, 262144, 1048576)
DEPTHS = (16, 32, 48, 64, 80, 96)
CORPORA = (24, 1000, 10000, 115060)
NEURAL = (
    "neural-code",
    "neural-math",
    "neural-pareto",
    "neural-mean",
    "blind-1.4b",
    "blind-2.8b",
)
RETRIEVAL = (
    "closed",
    *[f"probe-{p}" for p in SCALES[:-1]],
    *[f"depth-{d}" for d in DEPTHS[1:]],
    *[f"fit-{c}" for c in CORPORA[:-1]],
    "open-loop",
)
ROSTER = ("matched-blank", *NEURAL, *RETRIEVAL, "naive-average", "ghn3", "pdiff")


def design(name: str) -> Row:
    if name not in ROSTER:
        raise ValueError("Unknown print")
    prefix, _, value = name.partition("-")
    target = value if name in NEURAL else "pareto"
    mode = (
        "closed_loop_operator_circuit"
        if name in RETRIEVAL
        else "pure_neural_bottleneck"
    )
    if prefix == "blind":
        mode = "cross_species_blind_holdout"
    mode = {
        "matched-blank": "blank_init_floor",
        "neural-mean": "constant_mean_fingerprint",
        "open-loop": "open_loop_one_shot",
        "naive-average": "unaligned_naive_average",
        "ghn3": "ghn3",
        "pdiff": "pdiff",
    }.get(name, mode)
    return dict(
        mode=mode,
        target=target,
        depth=int(value) if prefix == "depth" else 16,
        corpus=int(value) if prefix == "fit" else 115060,
        probes=int(value)
        if prefix == "probe"
        else 256
        if name == "open-loop"
        else 1048576
        if name in RETRIEVAL
        else 0,
        sweeps=4 if mode == "closed_loop_operator_circuit" else 0,
    )


def tasks(name: str) -> tuple[str, ...]:
    return (
        "retention",
        "induction",
        *(s for s in SUITES if s != "gsm8k" or name not in RETRIEVAL),
    )
