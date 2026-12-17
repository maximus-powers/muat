"""Bind the development records and the exact package imports of the scorer."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from runtime import WHEEL
from score_frozen import (
    ARMS,
    BINDING,
    MANIFEST,
    SIZES,
    canonical,
    checksums,
    digest,
    get,
    summarize,
    verify,
)


def imported() -> dict[str, str]:
    packages = {}
    for module in list(sys.modules.values()):
        file = getattr(module, "__file__", None)
        if not file:
            continue
        p = Path(file).resolve()
        for parent in p.parents:
            if (
                parent.name
                in (
                    "weight_editing",
                    "weight_decoding",
                    "behavioral_algebra",
                    "behavioral_fingerprinting",
                )
                and parent.parent.name == "src"
            ):
                packages[str(p.relative_to(parent.parent))] = digest(p)
                break
    return dict(sorted(packages.items()))


def put(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def freeze(here: Path) -> None:
    config = (
        here.parents[1]
        / "weight-decoding/configs/unmodified_harness_track_a_compiler.json"
    )
    cfg = get(config)
    results = here / "results"
    specs = get(here / "models.json")
    captures = {name: get(results / f"capture_{name}.json") for name in specs}
    if len({r["panel_sha256"] for r in captures.values()}) != 1:
        raise ValueError("Panel mismatch")
    for key, r in captures.items():
        if (
            r["revision"] != specs[key]["revision"]
            or r["peak_bytes"] >= 2500000000
            or r["quarantine"] != (r["gap"] > cfg["mink_threshold"])
        ):
            raise ValueError(key)
    data = {k: get(results / f"validate_{k}.json") for k in SIZES}
    if data["3"]["audit"] != data["7"]["audit"]:
        raise ValueError("Different open items")
    for record in data.values():
        info = record["info"]
        expected = {
            k
            for k, r in captures.items()
            if not k.startswith("large_")
            and not k.endswith("_base")
            and not r["quarantine"]
        }
        if (
            set(info["clean"]) != expected
            or len(expected) < 2
            or not set(info["champions"]) <= expected
            or set(info["patches"]) != set(ARMS)
            or not 0 <= info["projected_norm"] <= info["delta_norm"] + 1e-5
            or any(len(v) != 4 for v in info["selection"].values())
        ):
            raise ValueError("Invalid fit")
        for audit in record["audit"].values():
            if audit["max_sim"] >= audit["tau_decontam"] or any(
                audit[k]
                for k in (
                    "exact_overlap_count",
                    "ngram_overlap_count",
                    "ast_overlap_count",
                )
            ):
                raise ValueError("Contamination")
    put(
        results / "development.json",
        summarize(
            {k: d["arms"] for k, d in data.items()},
            cfg["open_tasks"],
            cfg["open_items"],
            confirm=False,
        ),
    )
    paths = [p for p in results.rglob("*.json") if "heldout_stage2" not in p.parts]
    gpu = sum(get(p).get("gpu_seconds", 0.0) for p in paths)
    artifacts = {
        str(p.relative_to(here)): digest(p)
        for p in paths
        + [here / "models.json", here / "PROTOCOL.md", *here.glob("*.py")]
    }
    from importlib import import_module

    for name in [
        "harness",
        "checkpoints",
        "weight_decoding.gauss_seidel_multisweep_contract",
    ]:
        import_module(name)
    scoring = imported()
    for name in ["validate", "capture"]:
        import_module(name)
    development = imported()
    manifest = {
        "settings": cfg,
        "config_sha256": digest(config),
        "lm_eval": {"version": "0.4.13", "sha256": WHEEL},
        "artifacts": artifacts,
        "development_packages": development,
        "l4_seconds": gpu,
        "estimated_gpu_usd": gpu * 0.80 / 3600,
        "stage": 1,
        "confirmation": "sealed",
    }
    put(here / MANIFEST, manifest)
    binding = {
        "manifest": digest(here / MANIFEST),
        "packages": scoring,
        "study": {
            f: digest(here / f)
            for f in (
                "gates.py",
                "confirmation.py",
                "harness.py",
                "checkpoints.py",
                "score_frozen.py",
                "panel.py",
                "runtime.py",
            )
        },
        "config": hashlib.sha256(canonical(cfg)).hexdigest(),
    }
    put(here / BINDING, binding)
    verify(here, digest(here / BINDING))
    (here / "SHA256SUMS").write_bytes(checksums(here, manifest))
    print("manifest", digest(here / MANIFEST), "binding", digest(here / BINDING))
    print("L4 seconds", gpu, "estimated USD", gpu * 0.80 / 3600)


if __name__ == "__main__":
    freeze(Path(__file__).resolve().parent)
