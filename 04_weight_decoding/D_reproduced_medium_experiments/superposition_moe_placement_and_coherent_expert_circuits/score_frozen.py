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


def stock_floor(count: int, n: int) -> Record:
    p = count / n
    minimum = 3.5 * math.sqrt(p * (1 - p) / n)
    return {
        "count": count,
        "n": n,
        "minimum": minimum,
        "passed": p > 0 and p >= minimum,
    }


def verify_floor(cell: Record, count: int, n: int) -> None:
    require(
        canonical(cell) == canonical(stock_floor(count, n)), "Incorrect stock floor"
    )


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


def stock_minimum(n: int) -> int:
    """Smallest positive k with k/n >= 3.5 times its own binomial SE."""
    return math.ceil(49 * n / (4 * n + 49))


def finite(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def verify_retention(summary: Record, expected: int = 128) -> None:
    require(
        all(finite(summary.get(k)) for k in ("eos_rate", "repetition_rate", "ppl")),
        "Missing or nonfinite retention metric",
    )
    n = summary["count"]
    stats = summary["rollouts"]
    require(
        type(n) is int
        and n == len(stats) == expected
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
        isinstance(logs, list)
        and len(logs) == expected
        and type(tokens) is int
        and tokens >= expected
        and all(finite(v) and v <= 0 for v in logs),
        "Bad likelihoods",
    )
    require(
        summary["ppl"] >= 1
        and stops == summary["eos_rate"]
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
    require(
        data["reserved_sha256"] == screen["reserved_sha256"]
        and data["panels"] == screen["panels"]
        and set(data["panels"]) == {*SUITES, "retention"},
        "Changed reservation",
    )
    require(
        data["stock_minimum"] == dict.fromkeys(SUITES, stock_minimum(64)),
        "Changed stock floor",
    )
    require(
        all(
            max(screen["audit"][name]) < 0.50
            for name in ("public", "development", "combined")
        )
        and screen["audit"]["retention_collisions"]
        == screen["audit"]["benchmark_collisions"]
        == 0
        and screen["tokenizers"] == ["1.5B", "deduction", "instruction3", "encoder"],
        "Retention contamination limit exceeded",
    )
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
            verify_floor(
                {k: v for k, v in extra.items() if k != "scores"},
                binary(extra["scores"], 64),
                64,
            )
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


def verify_panel_ids(ids: Any, panel: Record) -> None:
    require(
        isinstance(ids, list)
        and len(ids) == 64
        and all(type(i) is int and i >= 0 for i in ids)
        and len(set(ids)) == 64
        and sha(canonical(ids)) == panel["indices_sha256"],
        "Invalid held-out IDs",
    )


def verify_panel(suite: str, payload: Record, panel: Record) -> None:
    verify_panel_ids(payload.get("indices"), panel)
    if suite not in ("humaneval", "mbpp"):
        return
    keys = [entry["task_id"] for entry in payload["samples"]]
    outcomes = payload["outcomes"]
    require(
        len(keys) == len(set(keys)) == 64
        and set(keys) == set(outcomes)
        and sha(canonical(keys)) == panel["keys_sha256"],
        "Code inventory changed",
    )
    scores = []
    for key in keys:
        entries = outcomes[key]
        require(
            isinstance(entries, list)
            and len(entries) == 1
            and isinstance(entries[0], dict)
            and entries[0].get("task_id") == key,
            "Wrong code outcome",
        )
        statuses = [entries[0].get(k) for k in ("base_status", "plus_status")]
        require(
            all(s in ("pass", "fail", "timeout") for s in statuses),
            "Invalid EvalPlus outcomes",
        )
        scores.append(int(statuses == ["pass", "pass"]))
    require(payload["scores"] == scores, "Incorrect code outcomes")


def verify_held_retention(payload: Record, panel: Record) -> None:
    tokens = payload.get("tokens")
    require(
        isinstance(tokens, list)
        and len(tokens) == 64
        and all(
            isinstance(row, list)
            and 0 < len(row) <= 512
            and all(type(i) is int and i >= 0 for i in row)
            and 151645 not in row[:-1]
            and (row[-1] == 151645 or len(row) == 512)
            for row in tokens
        ),
        "Invalid retention rollouts",
    )
    require(
        payload["scores"] == [int(151645 in row) for row in payload["tokens"]]
        and type(payload.get("eos_count")) is int
        and payload["eos_count"] == sum(payload["scores"])
        and payload.get("n") == panel["prose_tokens"]
        and payload.get("forced_post_eos_repetition", False) is None
        and {"count", "logprobs"} <= payload.keys(),
        "Incomplete retention statistics",
    )
    verify_retention({**payload, **retention_witness(payload)}, 64)


def verify_payload(dev: Record, worker: str, payload: Record) -> None:
    wins = binary(payload["scores"], 64)
    if dev["scope"] == "synthetic":
        return
    arm, suite = worker.split("/")
    panel = dev["panels"][suite]
    if suite == "retention":
        verify_held_retention(payload, panel)
    else:
        verify_panel(suite, payload, panel)
        if arm in STOCK:
            verify_floor(payload["floor"], wins, 64)
            require(
                payload["floor"]["passed"] is (wins >= dev["stock_minimum"][suite]),
                "Inconsistent stock diagnostic",
            )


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
        verify_payload(dev, row["worker"], payload)
    require(
        sha(held.read_bytes()) == (root / "heldout.sha256").read_text().strip(),
        "Changed export",
    )
    return "Held-out replay verified."


if __name__ == "__main__":
    print(replay(ROOT))
