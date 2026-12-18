"""Replay a content-addressed study directory with Python's standard library."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
SCOPE = "superposition_moe_placement_and_coherent_expert_circuits_stage2"
SUITES = ("math_500", "gsm8k", "arc_challenge", "ifeval", "humaneval", "mbpp")
Record = dict[str, Any]


def canonical(obj: object) -> bytes:
    return (
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def require(check: bool, message: str) -> None:
    if not check:
        raise ValueError(message)


def read(path: Path) -> Record:
    require(not path.is_symlink() and path.is_file(), "Missing or linked artifact")
    raw = path.read_bytes()
    data = json.loads(raw)
    require(type(data) is dict and canonical(data) == raw, "Noncanonical record")
    return dict(data)


def files(root: Path, expected: dict[str, str]) -> None:
    for name, value in expected.items():
        path = root / name
        require(
            path.resolve(strict=True) == path
            and path.is_relative_to(root)
            and path.is_file(),
            "Unsafe file",
        )
        require(sha(path.read_bytes()) == value, f"Changed file {name}")


def binary(scores: list[int], n: int) -> int:
    require(
        len(scores) == n and all(type(x) is int and x in (0, 1) for x in scores),
        "Invalid item scores",
    )
    return sum(scores)


def canaries(data: Record) -> bool:
    require(
        data["claims"] == 0 and set(data["suites"]) == set(SUITES),
        "Incomplete screening",
    )
    clean = True
    for pair in data["suites"].values():

        def tail(tokens: list[float]) -> float:
            require(
                bool(tokens) and all(math.isfinite(x) and x <= 0 for x in tokens),
                "Bad log probabilities",
            )
            n = max(1, len(tokens) // 5)
            return math.fsum(sorted(tokens)[:n]) / n

        gap = tail(pair["original"]) - tail(pair["twin"])
        require(
            abs(gap - pair["gap"]) < 1e-10 and pair["eligible"] is (gap <= 2),
            "Eligibility mismatch",
        )
        clean = clean and gap <= 2
    return clean


LOCK = "874af0596d15b0ca36cbbefc39328c801e3470c0aaad35bac86a80e22261dcf1"
STOCK = ("1.5B", "3B")
CONTROLS = ("sink", "fixed", "random")


def verify_designs(root: Path, data: Record) -> None:
    require(data["workspace_sha256"] == LOCK, "Workspace changed")
    require(
        all(re.fullmatch("[0-9a-f]{40}", rev) for _, rev in data["models"].values()),
        "Unpinned revision",
    )
    plans: dict[str, Record] = {
        f"{scale}-{width}-{place}-{policy}": {
            "receiver": scale,
            "width": width,
            "placement": place,
            "policy": policy,
        }
        for scale, width, place, policy in itertools.product(
            STOCK,
            (256, 512),
            ("high", "uniform", "low", "4401", "4402", "4403"),
            ("independent", "live", "momentum"),
        )
    }
    checkpoints = read(root / "evidence/checkpoints.json")
    initial = set(read(root / "evidence/initial_exports.json")["names"])
    require(set(checkpoints) == set(plans) and initial <= set(plans), "Wrong inventory")
    expected = {f"{plan}-{ctl}" for plan in plans for ctl in CONTROLS} | set(STOCK)
    require(set(data["results"]) <= expected, "Unexpected condition")
    if data["status"] == "frozen":
        require(set(data["results"]) == expected, "Lost condition")
        require(
            data["workers"]
            == [
                f"{arm}/{suite}"
                for arm in sorted(expected)
                for suite in (*SUITES, "retention")
            ],
            "Changed worker plan",
        )
    for key, info in checkpoints.items():
        plan = plans[key]
        require(info["plan"] == plan, "Checkpoint plan changed")
        n = {"1.5B": 28, "3B": 36}[plan["receiver"]]
        depths = info["depths"]
        place = plan["placement"]
        require(
            len(info["loads"]) == n
            and len(depths) == (n if place == "uniform" else n // 2)
            and depths == sorted(set(depths))
            and 0 <= min(depths) <= max(depths) < n,
            "Incorrect depth mask",
        )
        if place in ("high", "low"):
            order = sorted(
                range(n), key=info["loads"].__getitem__, reverse=place == "high"
            )
            require(depths == sorted(order[: n // 2]), "Incorrect load ranking")
        inventory = info["files"]
        require(
            {"config.json", "generation_config.json", "tokenizer.json"}
            <= set(inventory)
            and any(k.endswith(".safetensors") for k in inventory)
            and all(re.fullmatch("[a-f0-9]{64}", v) for v in inventory.values()),
            "Missing weights",
        )
        inspection = info["inspection"]
        hidden = {"1.5B": 1536, "3B": 2048}[plan["receiver"]]
        require(
            inspection["files_sha256"] == sha(canonical(inventory))
            and inspection["expert_bytes"] == n * 24 * plan["width"] * hidden * 6
            and len(inspection["nonzero_experts"]) == len(depths)
            and all(
                v == (16 if place == "uniform" else 40)
                for v in inspection["nonzero_experts"]
            )
            and inspection["receiver_tensors"] == 12 * n + 2
            and info["fit"]["mean_active"] == [8] * len(depths),
            "Native inspection mismatch",
        )
        if key in initial:
            require(
                info["verified_export"] == sha(canonical(inventory)), "Export mismatch"
            )


def verify_routing(route: Record, info: Record) -> None:
    n = len(info["depths"])
    # H(left) + H(right) - H(pair) can cancel just below zero in float64.
    cap = math.log(17 if info["plan"]["placement"] == "uniform" else 41)
    rounding = 16 * math.ulp(cap)
    require(
        -rounding <= route["mi_nats"] <= cap + rounding and 0 <= route["churn"] <= 1,
        "Bad trajectory metric",
    )
    for series, field in [
        ("active_hist", "active_expert_flops"),
        ("dialogue_hist", "dialogue_active_flops"),
    ]:
        hist = route[series]
        require(
            len(hist) == n
            and all(
                len(row) == 9
                and sum(row) > 0
                and all(type(x) is int and x >= 0 for x in row)
                for row in hist
            ),
            "Malformed active counts",
        )
        means = [sum(i * v for i, v in enumerate(row)) / sum(row) for row in hist]
        if series == "active_hist":
            require(
                all(sum(row) == 128 for row in hist)
                and means == route["mean_active"]
                and [row[0] / 128 for row in hist] == route["skip_rate"],
                "Inconsistent activity",
            )
        dim = {"1.5B": 1536, "3B": 2048}[info["plan"]["receiver"]]
        require(
            math.isclose(
                route[field], sum(means) * 6 * dim * info["plan"]["width"], rel_tol=1e-6
            ),
            "Inconsistent FLOPs",
        )


def verify_fixed(sink: Record, fixed: Record) -> None:
    """Reproduce the integer allocation from paired dialogue frequencies."""
    means = [
        sum(i * v for i, v in enumerate(row)) / sum(row)
        for row in sink["dialogue_hist"]
    ]
    target = [math.floor(value) for value in means]
    order = sorted(range(len(target)), key=lambda j: target[j] - means[j])
    for index in order[: round(sum(means)) - sum(target)]:
        target[index] += 1
    for hist in (fixed["active_hist"], fixed["dialogue_hist"]):
        require(
            len(hist) == len(target)
            and all(
                row[k] == sum(row) > 0 for k, row in zip(target, hist, strict=True)
            ),
            "Fixed control budget changed",
        )


def verify_floor(cell: Record, count: int, n: int) -> None:
    p = count / n
    minimum = 3.5 * math.sqrt(p * (1 - p) / n)
    require(
        cell["count"] == count
        and cell["n"] == n
        and cell["minimum"] == minimum
        and cell["passed"] is (p > 0 and p >= minimum),
        "Incorrect stock floor",
    )


def verify_retention(summary: Record) -> None:
    n = summary["count"]
    stats = summary["rollouts"]
    require(
        n == len(stats) == 128
        and all(
            len(v) == 3
            and all(type(x) is int for x in v)
            and v[0] in (0, 1)
            and 0 <= v[2] <= v[1] <= 509
            for v in stats
        ),
        "Invalid natural stops",
    )
    stops = sum(v[0] for v in stats) / n
    repet = (
        math.fsum(
            (total - unique) / total if total else 0.0 for _, total, unique in stats
        )
        / n
    )
    logs = summary["prose_logprobs"]
    tokens = summary["prose_tokens"]
    require(
        len(logs) == 128
        and type(tokens) is int
        and tokens > 0
        and all(math.isfinite(v) and v <= 0 for v in logs),
        "Bad likelihoods",
    )
    require(
        stops == summary["eos_rate"]
        and repet == summary["repetition_rate"]
        and math.isclose(
            math.exp(-math.fsum(logs) / tokens), summary["ppl"], rel_tol=1e-12
        ),
        "Inconsistent calibration metrics",
    )


def check_open(root: Path, data: Record) -> None:
    verify_designs(root, data)
    inventory = read(root / "evidence/checkpoints.json")
    screen = read(root / "screen.json")
    require(
        max(max(v) for v in screen["ceilings"].values()) < 0.50
        and max(screen["cross_ceilings"]) < 0.85,
        "Contamination limit exceeded",
    )
    require(
        screen["reserved_n"] == 64 and set(screen["open_indices"]) == set(SUITES),
        "Wrong split",
    )
    require(data["reserved_sha256"] == screen["reserved_sha256"], "Changed reservation")
    require(
        data["custody"]
        == dict.fromkeys(
            ("approvals", "claims", "executions", "locks", "commitments"), 0
        ),
        "Development custody is not empty",
    )
    validation = read(root / "validation.json")["ifeval"]
    require(
        len(set(validation)) == 64
        and not set(validation).intersection(screen["open_indices"]["ifeval"]),
        "Validation leakage",
    )
    for name in data["donors"]:
        donor = read(root / "evidence" / f"mink-{name}.json")
        require(
            donor["donor"] == name and donor["revision"] == data["models"][name][1],
            "Wrong donor checkpoint",
        )
        require(
            canaries(read(root / "evidence" / f"mink-{name}.json")), "Unclean donor"
        )
    require(
        set(data["donors"]) == {"math7", "code1", "deduction1", "instruction3"},
        "Wrong donor set",
    )
    for arm, row in data["results"].items():
        require(set(row["items"]) == set(SUITES), "Missing suite")
        require(
            row["versions"]
            == {
                "vllm": "0.13.0",
                "transformers": "4.57.6",
                "lighteval": "0.13.0",
                "lm_eval": "0.4.13",
                "evalplus": "0.3.1",
                "weight-decoding": "1.0.0rc4",
            },
            "Inconsistent evaluation runtime",
        )
        for suite, items in row["items"].items():
            ids = screen["open_indices"][suite]
            require(
                items["indices"] == ids and len(set(ids)) == 24, "Open split changed"
            )
            wins = binary(items["scores"], len(ids))
            if suite in ("humaneval", "mbpp"):
                keys = items["keys"]
                require(
                    len(set(keys)) == len(keys) == 24
                    and keys == data["results"]["1.5B"]["items"][suite]["keys"],
                    "Code tasks are not paired",
                )
                statuses = items["outcomes"]
                require(
                    len(statuses) == len(ids)
                    and all(
                        len(entry) == 2
                        and all(s in ("pass", "fail", "timeout") for s in entry)
                        for entry in statuses
                    ),
                    "Invalid EvalPlus outcomes",
                )
                require(
                    items["scores"] == [int(r == ["pass", "pass"]) for r in statuses],
                    "Code counts disagree",
                )
            require(wins == items["count"], "Count mismatch")
            if arm in STOCK:
                verify_floor(row["floors"][suite], wins, len(ids))
        if arm in STOCK:
            extra = row["diagnostic"]
            verify_floor(extra, binary(extra["scores"], 64), 64)
        else:
            name, policy = arm.rsplit("-", 1)
            verify_routing(row["routing"], inventory[name])
            if policy == "fixed" and name + "-sink" in data["results"]:
                verify_fixed(data["results"][name + "-sink"]["routing"], row["routing"])
        retention = row["retention"]
        verify_retention(retention)
        require(
            retention["count"] == 128
            and 0 <= retention["eos_rate"] <= 1
            and 0 <= retention["repetition_rate"] <= 1
            and retention["ppl"] > 0,
            "Bad retention data",
        )
    require({"1.5B", "3B"} <= set(data["results"]), "Missing reference")


def verify(root: Path) -> tuple[Record, str, str]:
    manifest = root / "dev_freeze_manifest.json"
    binding = root / "scorer_binding.json"
    dev = read(manifest)
    meta = read(binding)
    freeze = sha(manifest.read_bytes())
    require(
        meta["manifest_sha256"] == freeze and meta["scope"] == dev["scope"],
        "Incorrect scorer binding",
    )
    require(
        meta["files"].get("score_frozen.py")
        == sha((root / "score_frozen.py").read_bytes()),
        "Wrong scorer",
    )
    files(root, meta["files"])
    files(root, dev["files"])
    if dev["scope"] == SCOPE:
        check_open(root, dev)
        if dev["status"] == "frozen":
            require(
                len(dev["results"]) == 218 and len(dev["workers"]) > 0,
                "Incomplete factorial",
            )
        else:
            require(
                dev["status"] == "incomplete" and not dev["workers"],
                "Invalid development status",
            )
    else:
        require(
            dev["scope"] == "synthetic"
            and dev["workers"] == ["fixture/a", "fixture/b"]
            and dev["status"] == "test"
            and dev["files"] == {},
            "Unknown scope",
        )
    return dev, freeze, sha(binding.read_bytes())


def replay(root: Path) -> str:
    dev, freeze, scorer = verify(root)
    held = root / "heldout.json"
    require(not held.is_symlink(), "Linked export")
    if not held.exists():
        if dev["status"] == "incomplete":
            return "Partial development evidence verified. Stage 2 remains sealed."
        return "Development freeze verified. Stage 2 remains sealed."
    require(dev["status"] in {"test", "frozen"}, "Incomplete study cannot be scored")
    report = read(held)
    require(
        report["manifest"] == freeze
        and report["scorer"] == scorer
        and report["scope"] == dev["scope"]
        and report["execution"] != "",
        "Unbound export",
    )
    require(
        [row["worker"] for row in report["results"]] == dev["workers"],
        "Incomplete worker inventory",
    )
    for row in report["results"]:
        require(row["sha256"] == sha(canonical(row["payload"])), "Changed result")
        require(row["payload"]["worker"] == row["worker"], "Worker mismatch")
        payload = row["payload"]
        require(payload["execution"] == report["execution"], "Wrong worker execution")
        binary(payload["scores"], 64)
        if dev["scope"] == SCOPE:
            suite = row["worker"].split("/")[1]
            if suite == "retention":
                require(
                    len(payload["tokens"]) == 64
                    and payload["scores"]
                    == [int(151645 in ids) for ids in payload["tokens"]],
                    "Bad natural stop scores",
                )
            else:
                indices = payload["indices"]
                opened = read(root / "screen.json")["open_indices"][suite]
                require(
                    len(set(indices)) == len(indices) == 64
                    and not set(indices).intersection(opened),
                    "Invalid held-out IDs",
                )
                if suite in {"humaneval", "mbpp"}:
                    keys = [entry["task_id"] for entry in payload["samples"]]
                    require(
                        len(keys) == len(set(keys)) == 64
                        and set(keys) == set(payload["outcomes"]),
                        "Code inventory changed",
                    )
                    status = [payload["outcomes"][key] for key in keys]
                    require(
                        all(len(x) == 1 for x in status)
                        and payload["scores"]
                        == [
                            int(x[0]["base_status"] == x[0]["plus_status"] == "pass")
                            for x in status
                        ],
                        "Incorrect code outcomes",
                    )
    require(
        sha(held.read_bytes()) == (root / "heldout.sha256").read_text().strip(),
        "Changed export",
    )
    return "Held-out replay verified."


if __name__ == "__main__":
    print(replay(ROOT))
