"""Bind the open measurements, runtime dependencies and local scorer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from behavioral_algebra.pareto import NaturalStopMetrics, natural_stop_dual_veto
from custody import packages, runtime_hashes
from score_frozen import BINDING, KEY, MANIFEST, ROOT, read, require, sha, verify
from weight_decoding.realistic_harness_contract import (
    assert_published_stock_sanity_floor,
)


def write(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, allow_nan=False, sort_keys=True, indent=2) + "\n")


def verify_transfer(dev: dict[str, Any], spec: dict[str, Any]) -> None:
    """Reject incomplete, stale or substituted supplemental benchmark runs."""
    from transfer import HUMANEVAL

    data = read(ROOT / "results/transfer.json")
    require(set(data["humaneval"]) == set(dev["arms"]), "Code coverage")
    math_arms = set(dev["arms"]) if "1.7B" in spec["model"] else set()
    require(set(data["math_500"]) == math_arms, "Math coverage")
    for name in dev["arms"]:
        pins = {
            key.removeprefix(name + "/"): value
            for key, value in dev["checkpoints"].items()
            if key.startswith(name + "/")
        }
        item = data["humaneval"][name]
        generation, grade = item["generation"], item["grade"]
        evidence = generation["record"]
        require(
            generation["checkpoints"] == pins
            and generation["arm"] == name
            and evidence["files"]["tasks.jsonl"] == HUMANEVAL
            and evidence["files"]["samples.jsonl"] == grade["samples"]
            and evidence["max_new_tokens"] == 1536
            and (evidence["style"] == "instruct") == ("Instruct" in spec["model"])
            and grade["version"] == "0.3.1"
            and grade["argv"][1:3] == ["-m", "evalplus.evaluate"]
            and set(grade["statuses"]) == {f"HumanEval/{i}" for i in range(164)}
            and all(len(rows) == 1 for rows in grade["statuses"].values()),
            "Invalid code evaluation",
        )
        if name in math_arms:
            job = data["math_500"][name]
            process = job["record"]["process"]
            args = process["cli_argv"]
            require(
                job["checkpoints"] == pins
                and job["arm"] == name
                and job["record"]["task"] == "lighteval|math_500|0|0"
                and process["upstream_version"] == "0.13.0"
                and args[3] == "math_500|0"
                and "max_new_tokens:1536" in args[2]
                and "override_chat_template=True" in args[2]
                and args[args.index("--max-samples") + 1] == "64"
                and job["fc_id"] in args[args.index("--output-dir") + 1]
                and job["details"]["count"] == 64,
                "Invalid math evaluation",
            )


def freeze(counts: dict[str, int]) -> None:
    require(
        counts == {"claims": 0, "locks": 0, "outputs": 0}
        and not list((ROOT / "results").glob("heldout*")),
        "Unclean custody",
    )
    dev = read(ROOT / "results/development.json")
    spec = read(ROOT / "splits.json")
    if "linear" not in dev["arms"]:
        verify_transfer(dev, spec)
    base = dev["arms"]["stock"]
    if spec["model"].endswith("135M-Instruct"):
        assert_published_stock_sanity_floor(
            {"arc_mean": sum(base["scores"].values()) / 2}, {"arc_mean": 0.373}
        )
    for arm, row in dev["arms"].items():
        if arm == "stock" or "cal" not in row:
            continue
        veto = natural_stop_dual_veto(
            base_cal=NaturalStopMetrics(**base["cal"]["metrics"]),
            candidate_cal=NaturalStopMetrics(**row["cal"]["metrics"]),
            base_heldout=NaturalStopMetrics(**base["panel"]["metrics"]),
            candidate_heldout=NaturalStopMetrics(**row["panel"]["metrics"]),
            cal_ppl_ratio=row["cal"]["ppl"] / base["cal"]["ppl"],
            heldout_ppl_ratio=row["panel"]["ppl"] / base["panel"]["ppl"],
            min_eos_rate=0.50,
        )
        require(row["veto"] == veto, "Retention veto drift")
    files = [
        *ROOT.glob("*.py"),
        *ROOT.glob("stage2_scorer/*.py"),
        *ROOT.glob("upstream/*.py"),
        ROOT / "results/compute.json",
        ROOT / "README.md",
        ROOT / "inputs.json",
        ROOT / "splits.json",
        ROOT / "results/development.json",
    ]
    transfer = ROOT / "results/transfer.json"
    if transfer.exists():
        files.append(transfer)
    write(
        MANIFEST,
        {
            "key": KEY,
            "preflight": counts,
            "files": {str(p.relative_to(ROOT)): sha(p) for p in files},
            "runtime": runtime_hashes(Path(__file__).parent, packages(ROOT.parents[2])),
            "checkpoints": dev["checkpoints"],
            "model_call": dev["export"].get("source_call", dev["fc_id"]),
            "model": spec["model"],
            "revision": spec["revision"],
            "screen": spec["screen"],
        },
    )
    write(
        BINDING,
        {
            "key": KEY,
            "manifest": sha(MANIFEST),
            "retries": 0,
            "max_containers": 1,
            "single_use_containers": True,
        },
    )
    verify()
    sums = ROOT / "SHA256SUMS"
    paths = sorted([*files, BINDING, MANIFEST])
    sums.write_text("".join(f"{sha(p)}  {p.relative_to(ROOT)}\n" for p in paths))
    print(ROOT.name, sha(MANIFEST), sha(BINDING))
