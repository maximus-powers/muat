"""Export the development decision, retaining failed attempts in compute totals."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from panel import check, digest, probes, rows
from score_frozen import replay, sha, summarize, write


def sources() -> dict[str, str]:
    packages = {
        "behavioral_fingerprinting",
        "behavioral_algebra",
        "weight_decoding",
        "weight_editing",
    }
    result = {}
    for name, module in list(sys.modules.items()):
        if name.split(".")[0] in packages and getattr(module, "__file__", None):
            path = Path(str(module.__file__))
            result[name.split(".")[0] + "/" + path.name] = sha(path)
            if name == "behavioral_fingerprinting":
                result[name + "/open_texts.json"] = sha(path.parent / "open_texts.json")
    return result


def export(root: Path, attempts: Path, weights: Path) -> None:
    from seal import verify_development

    config = (
        root.parents[1]
        / "weight-decoding/configs/superposition_custom_blueprint_compiler.json"
    )
    cfg = json.loads(config.read_text())
    panel = rows(cfg)
    banks = probes(panel)
    logs = [json.loads(line) for line in attempts.read_text().splitlines()]
    records: dict[str, Any] = {}
    builds = {}
    models = {
        name: json.loads((weights / name / "checksums.json").read_text())
        for name in cfg["models"]
    }
    for files in models.values():
        files.pop("checksums.json", None)
    usage = []
    for row in logs:
        name = row["arm"]
        usage.append(
            {
                "operation": "compile" if row.get("build") else "score",
                "arm": name,
                "seconds": row["seconds"],
                "failed": "error" in row,
            }
        )
        if "error" in row:
            continue
        if row.get("build"):
            if name != "measure":
                models[name] = row.pop("files")
            builds[name] = row
        else:
            records[name] = row
    if set(models) != set(cfg["arms"]) | set(cfg["models"]):
        raise ValueError("Missing checkpoints")
    if any(v["panel"] != digest(panel) for v in records.values()):
        raise ValueError("Unexpected evaluation panel")
    write(root / "validation.json", records)
    manifest = {
        "config": cfg,
        "models": models,
        "development": builds,
        "open_digest": digest(panel),
        "banks": banks,
        "overlap": check(banks, panel),
        "validation": sha(root / "validation.json"),
        "summary": summarize(records, cfg, cfg["open_count"]),
        "l4_attempts": usage,
        "l4_seconds": sum(r["seconds"] for r in logs),
    }
    verify_development(manifest)
    write(root / "dev_freeze_manifest.json", manifest)
    study = {
        name: sha(root / name)
        for name in (
            "cloud.py",
            "score_frozen.py",
            "harness.py",
            "seal.py",
            "panel.py",
            "runtime.py",
            "confirm.py",
            "develop.py",
            "stage_models.py",
            "freeze.py",
        )
    }
    write(
        root / "scorer_binding.json",
        {
            "study": study,
            "config": sha(config),
            "packages": sources(),
            "manifest": sha(root / "dev_freeze_manifest.json"),
        },
    )
    print(replay(root))


if __name__ == "__main__":
    export(Path(__file__).resolve().parent, Path(sys.argv[1]), Path(sys.argv[2]))
