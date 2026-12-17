"""Bind open results and precommitted scorer without a Git dependency."""

import json

from score_frozen import (
    HERE,
    SCORER,
    binding,
    encode,
    files,
    manifest,
    require,
    sums,
    verify,
)


def freeze() -> None:
    results = HERE / "results"
    captures = [
        json.loads((results / f"capture_{i}.json").read_bytes()) for i in range(14)
    ]
    dev = json.loads((results / "development.json").read_bytes())
    jobs = captures + [dev]
    require(
        all(
            d["gpu"] == "NVIDIA L4" and d["index"] == i for i, d in enumerate(captures)
        ),
        "incomplete ladder",
    )
    cpu = sum(d["cpu_seconds"] for d in jobs)
    gpu = sum(d["gpu_seconds"] for d in jobs)
    peak = max(d["peak_active_bytes"] for d in jobs)
    frontier = [captures[i]["peak_active_bytes"] for i in (8, 9, 10, 11)]
    receipt = {
        "scope": "Successful open captures and fit. Excludes setup, failed launches, idle, driver, preflight, storage and network.",
        "cpu_seconds": cpu,
        "gpu_seconds": gpu,
        "peak_active_bytes": peak,
        "frontier_active_bytes": frontier,
        "contrast_c": all(0 < p < 4000000000 for p in frontier),
        "gpu_usd_per_hour": 0.80,
        "estimated_gpu_usd": gpu * 0.80 / 3600,
        "estimated_usd": gpu * 0.80 / 3600
        + sum(
            max(d["cpu_seconds"] / 2, 4 * d["gpu_seconds"]) * 0.0000131
            + 32 * d["gpu_seconds"] * 0.00000222
            for d in jobs
        ),
    }
    (results / "compute_cost_receipt.json").write_bytes(encode(receipt))
    (SCORER / "SHA256SUMS_STAGE2").write_bytes(
        sums(sorted(SCORER.glob("*.py")), SCORER)
    )
    (HERE / "dev_freeze_manifest.json").write_bytes(encode(manifest()))
    path = HERE / "scorer_binding.json"
    path.write_bytes(encode(binding()))
    (HERE / "SHA256SUMS").write_bytes(
        sums(
            files()
            + [HERE / "dev_freeze_manifest.json", path, SCORER / "SHA256SUMS_STAGE2"],
            HERE,
        )
    )
    print(verify())


if __name__ == "__main__":
    freeze()
