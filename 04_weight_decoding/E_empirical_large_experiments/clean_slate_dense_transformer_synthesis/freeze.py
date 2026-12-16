"""Assemble the development evidence from committed Volume records."""

import hashlib
import json
from pathlib import Path
from typing import Any

from score_frozen import (
    BINDING,
    MANIFEST,
    RESULTS,
    ROOT,
    SCORER,
    binding,
    checks,
    digest,
    encode,
    law,
    report,
    sources,
    summarize,
)

STATE = Path("/vol/refinement_state/clean_slate_dense_transformer_synthesis")
PACKAGES = {
    "02_behavioral_fingerprinting/behavioral-fingerprinting": "0.6.0",
    "03_behavioral_algebra/behavioral-algebra": "0.4.0",
    "04_weight_decoding/weight-decoding": "0.8.0",
}


def packages(repo: Path) -> dict[str, str]:
    import tomllib

    results = {}
    for name, version in PACKAGES.items():
        p = repo / name
        meta = p / "pyproject.toml"
        if tomllib.loads(meta.read_text())["project"]["version"] != version:
            raise ValueError(name)
        files = [meta, *sorted((p / "src").rglob("*.py"))]
        results[name] = hashlib.sha256(
            encode({str(f.relative_to(p)): digest(f) for f in files}).encode()
        ).hexdigest()
    return results


def preflight(repo: Path, m: dict[str, Any]) -> None:
    if packages(repo) != m["package_sha256"]:
        raise ValueError("package drift")
    for name, expected in m["checkpoints"].items():
        if digest(STATE / name) != expected:
            raise ValueError(name)


def freeze() -> None:
    import numpy as np

    from controls import PENALTY, combine
    from score_frozen import diagnostics

    if any(RESULTS.glob("heldout_*")):
        raise ValueError("scored")
    grid = [json.loads(p.read_text()) for p in sorted(STATE.glob("graph_*.json"))]
    zoo = [json.loads(p.read_text()) for p in sorted(STATE.glob("zoo_*.json"))]
    caches = {
        s: json.loads((STATE / f"cache_{s}.json").read_text()) for s in (15, 50, 135)
    }
    if (
        len(grid) != 54
        or len(zoo) != 9
        or any(r["hashes"] != zoo[0]["hashes"] for r in zoo)
    ):
        raise ValueError("incomplete")
    active = [r for r in grid if r["method"] == "active"]
    beta = np.linalg.lstsq(
        np.array([law(r) for r in active]),
        np.log([r["kl"] for r in active]),
        rcond=None,
    )[0].tolist()
    trials = [
        json.loads((STATE / f"penalty_{x}.json").read_text())
        for x in (10000, 100000, 1000000, 10000000, 100000000)
    ]
    selected = next(
        (r for r in trials if max(*r["ratios"], r["super_ratio"]) <= 1.01), trials[-1]
    )
    (RESULTS / "regularization.json").write_text(encode(trials))
    large = [r for r in grid if r["scale"] == 135]
    (RESULTS / "initial_validation.json").write_text(encode(summarize(large, beta)))
    summary = summarize(large, beta, selected)
    if selected["penalty"] != PENALTY:
        raise ValueError("wrong control penalty")
    controls = combine(
        [
            json.loads((STATE / f"control_{key}.json").read_text())
            for key in ("graph", "A", "B", "C")
        ]
    )
    (RESULTS / "controls.json").write_text(encode(controls))
    summary["controls"] = diagnostics(controls, False)
    (RESULTS / "validation_summary.json").write_text(encode(summary))
    (RESULTS / "validation_report.md").write_text(report(summary, "Seed C validation"))
    (RESULTS / "validation_vectors.json").write_text(encode(grid))
    (RESULTS / "teacher_records.json").write_text(
        encode({"zoo": zoo, "panels": caches})
    )
    files = {
        name: sha
        for row in [*zoo, *caches.values(), *grid]
        for name, sha in row["files"].items()
    }
    if len(files) != 67:
        raise ValueError("checkpoint census")
    manifest = {
        "stage": "development",
        "penalty": selected["penalty"],
        "scaling_penalty": 10.0,
        "coefficients": beta,
        "packages": PACKAGES,
        "package_sha256": packages(ROOT.parents[2]),
        "checkpoints": files,
        "sources": {str(p.relative_to(ROOT)): digest(p) for p in sources()},
        "bootstrap": 10000,
        "alpha": 0.0125,
        "retries": 0,
        "seed_roles": {"fit": ["A", "B"], "validation": "C", "reserved": "D"},
        "law": ["intercept", "log_phi", "log_theta", "log_probes"],
    }
    MANIFEST.write_text(encode(manifest))
    BINDING.write_text(encode(binding()))
    local = [BINDING, *SCORER.glob("*.py")]
    sums = SCORER / "SHA256SUMS_STAGE2"
    sums.write_text(checks(local))
    (ROOT / "SHA256SUMS").write_text(checks(sources() + [MANIFEST, sums, *local]))


if __name__ == "__main__":
    freeze()
