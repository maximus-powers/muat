"""Authenticate the two open exports before sealing an immutable evaluation plan."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from behavioral_algebra.pareto import evaluate_natural_stop_rollouts
from weight_decoding.realistic_harness_contract import (  # type: ignore[import-untyped]
    assert_published_stock_sanity_floor,
)

if TYPE_CHECKING:
    from cross_family_llm_synthesis.runner import COMMON, dependencies
    from cross_family_llm_synthesis.score_frozen import (
        BINDING,
        MANIFEST,
        digest,
        require,
        verify,
        verify_score,
    )
    from cross_family_llm_synthesis.screen import RECEIVER
    from cross_family_llm_synthesis.upstream import FLOOR, REFERENCE, STOCK
else:
    from runner import COMMON, dependencies
    from score_frozen import BINDING, MANIFEST, digest, require, verify, verify_score
    from screen import RECEIVER
    from upstream import FLOOR, REFERENCE, STOCK

Record = dict[str, Any]


def save(path: Path, data: Record) -> None:
    with path.open("x") as out:
        json.dump(data, out, indent=2, sort_keys=True, allow_nan=False)
        out.write("\n")


def freeze(study: Path, stock: Path, edit: Path, panel: Path, public: str) -> None:
    results = study / "results"
    results.mkdir(exist_ok=True)
    screen = json.loads(panel.read_bytes())
    records = {}
    artifacts = {}
    for name, file in [("stock", stock), ("edit", edit)]:
        envelope = json.loads(file.read_bytes())
        require(envelope["ok"], "Incomplete job")
        row = envelope["result"]
        require(row["arm"] == ("stock" if name == "stock" else study.name), "Wrong arm")
        raw = row.pop("raw").encode()
        verify_score(row, raw, screen, False)
        if name == "stock":
            assert_published_stock_sanity_floor(
                {"gsm8k": row["score"]}, {"gsm8k": max(REFERENCE, FLOOR)}
            )
        rolls = row.pop("natural")
        metrics = asdict(
            evaluate_natural_stop_rollouts(rolls["rows"], eos_token_id=rolls["eos"])
        )
        require(
            metrics == rolls["metrics"] and metrics["count"] == 64, "Rollout mismatch"
        )
        row.update(
            natural=metrics,
            fc_id=json.loads(file.with_suffix(".handle").read_bytes())["fc_id"],
            checkpoint=file.stem + "/" + row["arm"],
            gpu_seconds=envelope["seconds"],
        )
        records[name] = row
        artifacts[name + ".json"] = raw
        artifacts[name + "_tokens.json"] = (
            json.dumps(rolls, separators=(",", ":")).encode() + b"\n"
        )
    baseline = records["stock"]["natural"]["eos_rate"]
    require(
        baseline >= 0.50
        and records["edit"]["natural"]["eos_rate"] >= max(0.50, baseline - 0.01),
        "EOS veto",
    )
    artifacts["screen.json"] = panel.read_bytes()
    for filename, content in artifacts.items():
        with (results / filename).open("xb") as out:
            out.write(content)
    paths = [results / filename for filename in artifacts] + list(study.glob("*.py"))
    manifest = {
        "study": study.name,
        "verification_key": public,
        "stock": STOCK,
        "revision": RECEIVER,
        "stock_floor": max(REFERENCE, FLOOR),
        "arms": records,
        "packages": dependencies(),
        "shared": {
            p.name: digest(p)
            for p in COMMON.glob("*.py")
            if p.name
            in {
                "compile_transfer.py",
                "runner.py",
                "upstream.py",
                "screen.py",
                "freeze.py",
                "custody.py",
            }
        },
        "sha256": {str(p.relative_to(study)): digest(p) for p in paths},
    }
    save(study / MANIFEST, manifest)
    save(
        study / BINDING,
        {
            "claim_key": study.name + ":upstream_v1:stage2",
            "manifest_sha256": digest(study / MANIFEST),
            "verification_key": public,
            "task": "arc_challenge",
            "metric": "acc,none",
            "retries": 0,
            "max_containers": 1,
            "single_use_containers": True,
        },
    )
    verify(study)


if __name__ == "__main__":
    parser = ArgumentParser()
    for argument in ("study", "stock", "edit", "panel", "public_keys"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    freeze(
        args.study,
        args.stock,
        args.edit,
        args.panel,
        json.loads(args.public_keys.read_bytes())[args.study.name],
    )
