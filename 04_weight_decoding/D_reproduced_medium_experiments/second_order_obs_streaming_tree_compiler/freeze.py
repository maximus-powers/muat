"""Bind the observed open run and its dependencies. No network access."""

from __future__ import annotations

import argparse
import time

from analysis import report
from common import (
    BIND,
    CERT,
    CONFIG,
    HERE,
    PACKAGES,
    PKG,
    REPO,
    RESULTS,
    STATE,
    canonical,
    check,
    digest,
    read,
)
from score_frozen import MANIFEST, STAGE, binding, development, sums, verify


def freeze() -> None:
    data = read(RESULTS / "validation.json")
    files = read(RESULTS / "durability.json")["reader"]["files"]
    check(
        len(
            [
                k
                for k in files
                if k.endswith(".safetensors") and k.startswith(str(STATE))
            ]
        )
        == 18,
        "Missing fits",
    )
    (RESULTS / "summary.json").write_text(canonical(report(data)))
    sources = [
        CONFIG,
        CERT,
        *[
            REPO / PKG / "src/weight_decoding" / (stem + ".py")
            for stem in ("decoder_bakeoff_contract", "second_order_block_compiler")
        ],
    ]
    fp = REPO / PACKAGES["behavioral_fingerprinting"] / "src/behavioral_fingerprinting"
    sources.extend(
        fp / name
        for name in ("decontamination.py", "rosetta_probes.py", "open_texts.json")
    )
    manifest = {
        "base": "ff57dcdf55948403dae197aa5a251b45e0abe95e",
        "model": read(CONFIG),
        "volume": files,
        "validation_path": str(STATE / "open/validation.json"),
        "files": {str(p.relative_to(HERE)): digest(p) for p in development()},
        "sources": {str(p.relative_to(REPO)): digest(p) for p in sources},
        "stage2": "sealed",
    }
    MANIFEST.write_text(canonical(manifest))
    BIND.write_text(canonical(binding()))
    (STAGE / "SHA256SUMS_STAGE2").write_text(sums([BIND, *STAGE.glob("*.py")]))


def account(start: float) -> None:
    receipt = read(RESULTS / "durability.json")
    driver = time.time() - start
    gpu = receipt["gpu"]["seconds"]
    cpu = receipt["reader"]["seconds"] + 8.691 + 16.369
    pre = RESULTS / "preflight.json"
    if pre.exists():
        cpu += read(pre)["seconds"]
    cores = driver + 2 * (cpu + gpu)
    ram = driver * 4 + cpu * 8 + gpu * 12
    cost = {
        "cutoff_unix": start + driver,
        "scope": "Driver wall time through checksum cut, plus measured function body seconds and an upper bound for the rejected CPU mount checks. Excludes image build, queue, startup, storage and subsequent git operations.",
        "driver_seconds": driver,
        "rejected_mount_check_wall_seconds": [8.691, 16.369],
        "cpu_only_function_seconds": cpu,
        "gpu_seconds": gpu,
        "cpu_seconds": cores,
        "gib_seconds": ram,
        "rates": {
            "L4_hour_ceiling_usd": 0.8,
            "core_second_usd": 0.0000131,
            "gib_second_usd": 0.00000222,
        },
        "estimated_usd": cores * 0.0000131 + ram * 0.00000222 + gpu * 0.8 / 3600,
    }
    out = RESULTS / "compute_cost_receipt.json"
    out.write_text(canonical(cost))
    (HERE / "SHA256SUMS").write_text(
        sums(
            [*development(), MANIFEST, out, STAGE / "SHA256SUMS_STAGE2"]
            + ([pre] if pre.exists() else [])
        )
    )
    verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--driver-start", required=True, type=float)
    parser.add_argument("--account-only", action="store_true")
    args = parser.parse_args()
    if not args.account_only:
        freeze()
    account(args.driver_start)
