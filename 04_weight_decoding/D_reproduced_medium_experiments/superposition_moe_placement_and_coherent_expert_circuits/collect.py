"""Assemble auditable item counts and guards, rejecting partial checkpoints."""

from __future__ import annotations

from dataclasses import asdict
from math import sqrt
from pathlib import Path
from typing import Any

from behavioral_algebra.pareto import NaturalStopMetrics, evaluate_natural_stop_rollouts
from weight_decoding.adaptive_sweep_controller import AdaptiveSweepController, Guard

from assets import CACHE, MODELS, RECEIVERS, SUITES, checkpoint
from capture import SPECIALISTS, texts
from circuits import COMPUTE, matrix
from integrity import read, require_native, sha, workspace
from plus import reduce_tasks
from pools import PLUS, digest, encode
from score_frozen import SCOPE, binary, canonical, require

LOCK = "874af0596d15b0ca36cbbefc39328c801e3470c0aaad35bac86a80e22261dcf1"
COUNTERS = ("approvals", "claims", "executions", "locks", "commitments")
Record = dict[str, Any]


def stock_floor(count: int, n: int) -> Record:
    p = count / n
    minimum = 3.5 * sqrt(p * (1 - p) / n)
    return {
        "count": count,
        "n": n,
        "minimum": minimum,
        "passed": p > 0 and p >= minimum,
    }


def retention_witness(held: Record) -> Record:
    """Sufficient statistics for replay without publishing completions."""
    rollouts: list[list[int]] = []
    for tokens in held["tokens"]:
        stopped = 151645 in tokens
        prefix = tokens[: tokens.index(151645)] if stopped else tokens
        grams = [tuple(prefix[j : j + 4]) for j in range(len(prefix) - 3)]
        rollouts.append([int(stopped), len(grams), len(set(grams))])
    return {
        "rollouts": rollouts,
        "prose_logprobs": held["logprobs"],
        "prose_tokens": held["n"],
    }


def assemble(arm: str, screen: Record) -> Record:
    stock = arm in RECEIVERS
    root = CACHE / ("open" if stock else "comparisons") / arm
    items: Record = {}
    for suite in SUITES:
        data = read(root / f"{suite}.json")
        ids = screen["open_indices"][suite]
        require(
            data["arm"] == arm and data["indices"] == ids and data["suite"] == suite,
            "Wrong panel",
        )
        info: Record = {"indices": ids}
        if suite in PLUS:
            keys = [sample["task_id"] for sample in data["samples"]]
            report = read(root / f"{suite}-eval.json")
            scores = reduce_tasks(report, keys)
            info.update(
                keys=keys,
                outcomes=[
                    [
                        report["eval"][key][0][field]
                        for field in ("base_status", "plus_status")
                    ]
                    for key in keys
                ],
            )
        else:
            scores = data["scores"]
        count = binary(scores, 24)
        items[suite] = dict(**info, count=count, scores=scores)
    held = read(root / "retention.json")
    natural = evaluate_natural_stop_rollouts(held["tokens"], eos_token_id=151645)
    require(
        all(held[k] == v for k, v in asdict(natural).items()), "Stop metrics changed"
    )
    require(natural.count == 128 and held["arm"] == arm, "Wrong retention panel")
    row: Record = {
        "items": items,
        "retention": dict(
            **asdict(natural), ppl=held["ppl"], **retention_witness(held)
        ),
        "artifacts": {p.name: sha(p) for p in root.glob("*.json")},
        "versions": held["versions"],
    }
    if stock:
        row["floors"] = {s: stock_floor(v["count"], 24) for s, v in items.items()}
        extra = read(root / "validation.json")
        require(
            extra["indices"] == read(Path("validation.json"))["ifeval"],
            "Diagnostic drift",
        )
        row["diagnostic"] = dict(
            scores=extra["scores"], **stock_floor(binary(extra["scores"], 64), 64)
        )
    else:
        name, control = arm.rsplit("-", 1)
        row["routing"] = read(CACHE / "selection" / f"{name}.json")[control]
    return row


def choose(stock: Record, trial: Record, bank: Record) -> Record:
    """Test one measured full sweep only. No fractional candidate was run."""

    def guard(state: bool, panel: tuple[str, ...]) -> Guard:
        g = (trial if state else stock)["retention"]
        return Guard(
            g["ppl"],
            NaturalStopMetrics(g["count"], g["eos_rate"], g["repetition_rate"]),
        )

    def residual(state: bool, panel: tuple[str, ...]) -> float:
        if not state:
            return 1.0
        active = trial["routing"]["mean_active"]
        return 1 - sum(active) / (8 * len(active))

    selection = AdaptiveSweepController(max_sweeps=1).run(
        False,
        fit=tuple(texts("fit")),
        p_select=tuple(texts("select")),
        g_cal=tuple(bank["cal_chat"]),
        step=lambda old, panel, eta: eta == 1.0,
        residual=residual,
        guard=guard,
    )
    return asdict(selection)


def custody() -> dict[str, int]:
    counts = {}
    for name in COUNTERS:
        path = CACHE / name
        if path.is_symlink() or path.exists() and not path.is_dir():
            raise ValueError("Invalid custody directory")
        counts[name] = len(list(path.iterdir())) if path.exists() else 0
    if any(counts.values()) or any(
        (CACHE / key).exists() for key in ("tokens", "bindings")
    ):
        raise ValueError("Custody already in use")
    return counts


def collect() -> Record:
    root = Path.cwd()
    require(workspace(root.parents[2]) == LOCK, "Workspace drift")
    screen = read(Path("screen.json"))
    bank = read(CACHE / "development.json")
    require(
        digest(encode(bank)) == screen["development_sha256"], "Development data changed"
    )
    require(
        sha(CACHE / "reserved.json") == screen["reserved_sha256"],
        "Reserved draw changed",
    )
    for key, expected in read(Path("evidence/public.json")).items():
        require(sha(CACHE / "public" / key) == expected, "Benchmark input changed")
    counters = custody()
    results = {name: assemble(name, screen) for name in RECEIVERS}
    from concurrent.futures import ThreadPoolExecutor

    from circuits import Design

    prepatch = set(read(Path("evidence/initial_exports.json"))["names"])

    def collect_design(design: Design) -> tuple[str, Record, Record]:
        found: Record = {}

        name = design.name
        rootdir = CACHE / "matrix" / name
        if not (rootdir / "inventory.json").is_file():
            return name, {}, {}
        info = read(rootdir / "inventory.json")
        require_native(checkpoint(design.receiver), rootdir)
        inspection = read(CACHE / "weight_checks" / f"{name}.json")
        require(
            inspection["files_sha256"] == digest(encode(info["files"])),
            "Weight record mismatch",
        )
        info["inspection"] = inspection
        if name in prepatch:
            receipt = read(CACHE / "export_checks" / f"{name}.json")
            require(
                receipt["files"] == digest(encode(info["files"]))
                and receipt["receiver"] == name,
                "Patched re-export mismatch",
            )
            info["verified_export"] = receipt["files"]

        for control in COMPUTE:
            arm = f"{name}-{control}"
            folder = CACHE / "comparisons" / arm
            if not all(
                (folder / f"{t}.json").is_file()
                for t in (*SUITES, "retention", "humaneval-eval", "mbpp-eval")
            ):
                continue
            trial = assemble(arm, screen)
            trial["selection"] = choose(results[design.receiver], trial, bank)
            found[arm] = trial
        return name, info, found

    inventories = {}
    with ThreadPoolExecutor(12) as pool:
        for name, info, found in pool.map(collect_design, matrix()):
            if info:
                inventories[name] = info
            results.update(found)
    print(
        len(inventories), "inventories", len(results), "fully scored models", counters
    )
    Path("evidence/checkpoints.json").write_bytes(encode(inventories))
    return {
        "scope": SCOPE,
        "workspace_sha256": LOCK,
        "models": MODELS,
        "donors": SPECIALISTS,
        "reserved_sha256": screen["reserved_sha256"],
        "custody": counters,
        "results": results,
    }


def freeze() -> None:
    data = collect()
    ready = len(data["results"]) == 218
    data["status"] = "frozen" if ready else "incomplete"
    data["workers"] = (
        [
            f"{arm}/{suite}"
            for arm in sorted(data["results"])
            for suite in (*SUITES, "retention")
        ]
        if ready
        else []
    )
    data["files"] = {
        str(path): sha(path)
        for path in [
            Path("screen.json"),
            Path("validation.json"),
            *Path("evidence").glob("*.json"),
        ]
    }
    manifest = Path("dev_freeze_manifest.json")
    manifest.write_bytes(canonical(data))
    binding = {
        "scope": SCOPE,
        "manifest_sha256": sha(manifest),
        "files": {
            str(path): sha(path)
            for path in [*Path(".").glob("*.py"), Path("PROTOCOL.md")]
        },
    }
    Path("scorer_binding.json").write_bytes(canonical(binding))
    print(sha(manifest), sha(Path("scorer_binding.json")))


if __name__ == "__main__":
    freeze()
