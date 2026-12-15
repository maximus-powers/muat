"""Bind all executable inputs, private checkpoints and validation decisions."""

import subprocess
from statistics import mean

from audit import audit_validation
from design import (
    DESIGN,
    FACTORS,
    FREEZE,
    GRID,
    HERE,
    LOCKED,
    OUT,
    PRIOR,
    ROOT,
    STATE,
    V1,
    V2,
    V3,
    V4,
    VAL,
    read,
    sha,
    write,
)


def sources():
    package = ROOT / "03_weight_decoding/weight-decoding"
    paths = [
        *HERE.rglob("*.py"),
        PRIOR,
        V4 / "refinement.py",
        V4 / "protocol.py",
        V3 / "observations.py",
        V3 / "secants.py",
        V3 / "diagnostics.py",
        V2 / "cpu_model.py",
        V2 / "skills.py",
        V2 / "decoders.py",
        V1 / "bridge.py",
        V1 / "transformer.py",
        V1 / "domains.py",
        package / "configs/lora_synthesis.json",
        package / "src/weight_decoding/lora_synthesis.py",
        package / "src/weight_decoding/lora_shared_chart.py",
        ROOT / "tooling/prescale_readiness/probe_separation.py",
        ROOT / "tooling/prescale_readiness/_arrays.py",
    ]
    for p in paths:
        if not p.is_relative_to(HERE):
            blob = subprocess.check_output(
                [
                    "git",
                    "show",
                    DESIGN["reference_commit"] + ":" + str(p.relative_to(ROOT)),
                ],
                cwd=ROOT,
            )
            if blob != p.read_bytes():
                raise ValueError(f"Reference mismatch {p.name}")
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}


def selected(history):
    choices = dict(LOCKED)
    for method, params in GRID.items():
        rows = history[method]
        if [r["params"] for r in rows] != params or any(
            len(r["by_pair"]) != 4 or mean(r["by_pair"]) != r["mean_kl"] for r in rows
        ):
            raise ValueError("Changed validation grid")
        choices[VAL + method] = min(rows, key=lambda r: r["mean_kl"])["params"]
    return choices


def record():
    inputs = read(OUT / "dev_5b_inputs.json")
    data = read(OUT / "dev_5b_validation.json")
    prior = read(PRIOR)
    if (
        inputs["held_out_teachers_opened"] is not False
        or inputs["held_out_answers_opened"] is not False
        or inputs["order"] != prior["order"]
        or set(inputs["development"]) != set(prior["order"])
        or inputs["validation_sha256"] != prior["validation_sha256"]
        or set(data["rows"]) != set(prior["order"][16:])
        or inputs["choices"] != selected(data["history"])
        or not inputs["tokenizer"]["equal"]
    ):
        raise ValueError("Development split or selection mismatch")
    mean_hash = audit_validation(inputs, data)
    parity = read(OUT / "dev_5b_parity_checks.json")
    if any(
        not 0 <= v < 1e-5
        for table in parity["cached_vs_full"].values()
        for v in table.values()
    ):
        raise ValueError("Failed forward parity")
    size = 0
    for key, r in inputs["development"].items():
        path = FACTORS / (key + ".safetensors")
        if sha(path) != r["factor_sha256"] or any(
            r[k] != prior["development"][key][k] for k in ("fit_sha256", "init_seed")
        ):
            raise ValueError("Invalid development factors")
        size += path.stat().st_size
    if (
        size >= 15 * 2**20
        or sha(STATE / "wave5b_prefix.safetensors") != inputs["prefix"]["sha256"]
    ):
        raise ValueError("Local checkpoint mismatch")
    artifacts = {
        p.name: sha(p) for p in sorted(OUT.glob("dev_5b_*.json")) if p != FREEZE
    }
    if len(artifacts) != 5:
        raise ValueError("Incomplete development record")
    return dict(
        **inputs,
        protocol=DESIGN,
        sources=sources(),
        artifacts=artifacts,
        factor_bytes=size,
        mean_signal_sha256=mean_hash,
        device="mps:0",
        cpu_threads=3,
        parity_subject=inputs["order"][16],
        separation={
            name: {n: row[n] for n in ("16", "20")}
            for name, row in read(OUT / "dev_5b_separation.json")["rows"].items()
        },
    )


def verify():
    frozen = read(FREEZE)
    if record() != frozen:
        raise ValueError("Freeze mismatch")
    return frozen


if __name__ == "__main__":
    print(write(FREEZE, record()))
    verify()
