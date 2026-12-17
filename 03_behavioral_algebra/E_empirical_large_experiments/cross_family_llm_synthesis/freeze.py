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
    from cross_family_llm_synthesis.custody import AUTHORIZED_HUMAN_TOKEN_SHA256
    from cross_family_llm_synthesis.runner import COMMON, dependencies
    from cross_family_llm_synthesis.score_frozen import (
        BINDING,
        MANIFEST,
        digest,
        paired,
        require,
        verify,
        verify_score,
    )
    from cross_family_llm_synthesis.screen import RECEIVER
    from cross_family_llm_synthesis.upstream import FLOOR, STOCK
else:
    from custody import AUTHORIZED_HUMAN_TOKEN_SHA256
    from runner import COMMON, dependencies
    from score_frozen import (
        BINDING,
        MANIFEST,
        digest,
        paired,
        require,
        verify,
        verify_score,
    )
    from screen import RECEIVER
    from upstream import FLOOR, STOCK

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
                {"gsm8k": row["score"]}, {"gsm8k": FLOOR}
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
        "stock_floor": FLOOR,
        "arms": records,
        "paired": paired(records["stock"], records["edit"]),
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
            "authorized_human_token_sha256": AUTHORIZED_HUMAN_TOKEN_SHA256,
            "claim_key": study.name + ":upstream_v1:stage2",
            "manifest_sha256": digest(study / MANIFEST),
            "verification_key": public,
            "task": "arc_challenge",
            "stock_floor": 0.25,
            "metric": "acc,none",
            "retries": 0,
            "max_containers": 1,
            "single_use_containers": True,
        },
    )
    verify(study)


def refresh(study: Path, measurements: Record, call_id: str) -> None:
    """Rebind saved exports and calibration to a stock-first open measurement."""
    manifest = json.loads((study / MANIFEST).read_bytes())
    binding = json.loads((study / BINDING).read_bytes())
    require(
        binding["manifest_sha256"] == digest(study / MANIFEST),
        "Previous manifest changed",
    )
    require(
        call_id.startswith("fc-") and not (study / "results/heldout.json").exists(),
        "Expected a sealed study and an open call",
    )
    screen = json.loads((study / "results/screen.json").read_bytes())
    artifacts = {}
    arms = manifest["arms"]
    for name in ("stock", "edit"):
        arm = arms[name]
        fresh = dict(measurements[arm["checkpoint"]])
        raw = fresh.pop("raw").encode()
        verify_score(fresh, raw, screen, False)
        if name == "stock":
            assert_published_stock_sanity_floor(
                {"gsm8k": fresh["score"]}, {"gsm8k": FLOOR}
            )
        require(
            fresh["receipt"]["cli_argv"][5].endswith("/" + arm["checkpoint"]),
            "Wrong export",
        )
        require(
            fresh["stock_evaluated_at_utc"] == arms["stock"]["evaluated_at_utc"]
            if name == "edit"
            else fresh["stock_evaluated_at_utc"] == fresh["evaluated_at_utc"],
            "Stock timestamp mismatch",
        )
        arm.update(fresh, evaluation_fc_id=call_id)
        artifacts[f"results/{name}.json"] = raw
    manifest["paired"] = paired(arms["stock"], arms["edit"])
    for name, expected in manifest["sha256"].items():
        if name.startswith("results/"):
            require(digest(study / name) == expected, "Previous evidence changed")
    for name, content in artifacts.items():
        (study / name).write_bytes(content)
    manifest["packages"] = dependencies()
    manifest["shared"] = {name: digest(COMMON / name) for name in manifest["shared"]}
    manifest["sha256"] = {name: digest(study / name) for name in manifest["sha256"]}
    binding["authorized_human_token_sha256"] = AUTHORIZED_HUMAN_TOKEN_SHA256
    binding["stock_floor"] = 0.25
    for path, record in [(study / MANIFEST, manifest), (study / BINDING, binding)]:
        if path == study / BINDING:
            binding["manifest_sha256"] = digest(study / MANIFEST)
        path.write_text(
            json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n"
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
