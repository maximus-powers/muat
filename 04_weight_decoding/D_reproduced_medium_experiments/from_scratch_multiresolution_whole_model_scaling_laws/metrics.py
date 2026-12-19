"""Replay the control and trained panels. Missing evaluations have no score."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any

from layout import shapes

Row = dict[str, Any]
DEPTHS = (16, 24, 32, 48, 64, 80, 96)
SUITES = (
    "mmlu_pro",
    "leaderboard_bbh",
    "minerva_math",
    "gsm8k",
    "ifeval",
    "math_500",
    "humaneval",
    "mbpp",
)
ARMS = (
    [f"{kind}-{depth}" for kind in ("dense", "circuit") for depth in DEPTHS]
    + ["mamba-1.4b", "mamba-2.8b"]
    + ["condition-" + s for s in ("code", "math", "pareto", "mean")]
)
IMAGES = {
    "lm_eval": "im-fQI58kak3cVLYMdxRjll02",
    "lighteval": "im-islwb6nRREovzjrKoq9ha8",
    "evalplus": "im-89rmc2z7trTzf4dV9Z9B30",
}
PINS = {"lm_eval": "0.4.13", "lighteval": "0.13.0", "evalplus": "0.3.1"}
LOCKED = "f1bd44a319b01f58d2fbcd9c763aa14a184bfb394c546b588a2853c2972a5f75"


INSTALLATIONS = {
    "lm_eval": (
        15589,
        "8f74e153b2c6212fe48432eb96813189b0b3553953c7702740ed0cd6d83df2bc",
    ),
    "lighteval": (
        284,
        "41607947692bb37931f16a3efdba1b17511e98c0580f8e0c25fff4028148cefe",
    ),
    "evalplus": (
        52,
        "badca71adfa703bd49f38a26058d9117e0e262eea1eecafbfe923f18270b2852",
    ),
}


def check(flag: bool, message: str) -> None:
    if not flag:
        raise ValueError(message)


def canonical(data: Any) -> bytes:
    return json.dumps(
        data, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def routes(atlas: Row) -> dict[str, int]:
    check(
        atlas["splits"] == {"fit": 115060, "val": 22390, "heldout": 22550},
        "Atlas partition",
    )
    check(
        atlas["geometries"] == 0 and sum(atlas["tiers"].values()) == 160000,
        "Geometry coverage",
    )
    bank = atlas["candidates"]
    check(
        len(bank) == 48 and len({d["component"] for d in bank.values()}) == 20,
        "Donor inventory",
    )
    result = {}
    for task in SUITES:
        accepted = [d for d in bank.values() if task in d["screens"]]
        check(
            sorted(d["identity"] for d in accepted) == atlas["routes"][task],
            "Eligibility drift",
        )
        result[task] = len({d["component"] for d in accepted})
    return result


def grams(row: Row) -> tuple[int, int]:
    ids = row["token_ids"]
    eos = {151645, 151643}
    check(
        isinstance(ids, list)
        and 0 < len(ids) <= 512
        and all(type(i) is int and 0 <= i < 152064 for i in ids),
        "Token bounds",
    )
    check(not eos.intersection(ids[:-1]), "Early EOS")
    check(
        (
            row["stopped_on_eos"] is True
            and row["finish_reason"] == "stop"
            and ids[-1] in eos
        )
        or (
            row["stopped_on_eos"] is False
            and row["finish_reason"] == "length"
            and len(ids) == 512
        ),
        "EOS boundary",
    )
    core = ids[:-1] if ids[-1] in eos else ids
    n = max(0, len(core) - 3)
    unique = len({tuple(core[i : i + 4]) for i in range(n)})
    check(
        type(row["total_4grams"]) is int
        and type(row["unique_4grams"]) is int
        and (n, unique) == (row["total_4grams"], row["unique_4grams"]),
        "Four-gram drift",
    )
    return n, unique


def retention(rows: list[Row], ids: list[int]) -> Row:
    check(
        len(set(ids)) == len(ids) == 128 and [w["id"] for w in rows] == ids,
        "Passage coverage",
    )
    logs = []
    repeat = []
    for row in rows:
        total, unique = grams(row)
        repeat.append(1 - unique / total if total else 0.0)
        p = row["prose_logprobs"]
        check(
            bool(p) and all(math.isfinite(x) and x <= 0 for x in p),
            "Invalid log likelihood",
        )
        logs.extend(p)
    return dict(
        ppl=math.exp(-math.fsum(logs) / len(logs)),
        tokens=len(logs),
        eos_count=sum(w["stopped_on_eos"] for w in rows),
        passages=len(rows),
        repetition=math.fsum(repeat) / len(rows),
    )


def validate_print(name: str, row: Row, atlas: Row) -> Row:
    check(name in ARMS and row["name"] == name, "Unexpected print")
    kind, arg = name.split("-")
    depth = int(arg) if kind in ("dense", "circuit") else 16
    cfg = row["config"]
    dense = kind == "dense"
    expected = shapes(depth, dense)
    state = row["stored"]
    check(
        expected == state["shapes"]
        and sum(math.prod(s) for s in expected.values()) == row["parameters"],
        "Tensor layout",
    )
    config = state["config"]
    check(
        config["architectures"]
        == ["Qwen2ForCausalLM" if dense else "UltraCircuitForCausalLM"]
        and config["torch_dtype"] == "bfloat16"
        and config["rope_theta"] == 10000
        and all(
            config[k] == cfg[k]
            for k in (
                "hidden_size",
                "num_hidden_layers",
                "num_attention_heads",
                "num_key_value_heads",
                "vocab_size",
            )
        ),
        "Saved configuration",
    )
    if not dense:
        check(all(config[k] == v for k, v in cfg.items()), "Circuit layout")
    check(
        row["depth"] == cfg["num_hidden_layers"] == depth
        and cfg["hidden_size"] == 1024
        and cfg["vocab_size"] == 152064,
        "Geometry",
    )
    check(
        cfg["mlp_only_layers"] == list(range(0, depth, 1 if kind == "dense" else 2)),
        "Sparse layout",
    )
    check(
        row["base_checkpoint"] is None
        and row["sgd_tokens"] == 0
        and not row["donors"]
        and row["trained_hypernetwork"] is False,
        "Unsupported training or retrieval",
    )
    check(
        all(
            len(v) == 64 and len(bytes.fromhex(v)) == 32 for v in row["sha256"].values()
        ),
        "Tensor identity",
    )
    summary = dict(
        parameters=row["parameters"], checkpoint=row["sha256"]["model.safetensors"]
    )
    if kind == "mamba":
        check(row["mode"] == "cross_species_blind_holdout", "Wrong recurrent control")
        source = row["target"]
        key = f"state-spaces/mamba-{arg}-hf"
        ref = atlas["targets"][key]
        check(
            source["repo"] == key
            and source["component"] == ref["component"]
            and source["revision"] == ref["revision"]
            and source["attention_tensors"] == 0
            and all(source["files"][k] == v for k, v in ref["shards"].items()),
            "Recurrent origin",
        )
        a, b = source["entropy"], row["printer_entropy"]
        check(
            len(a) == len(b) == 128 and all(math.isfinite(x) and x >= 0 for x in a + b),
            "Entropy coverage",
        )
        summary.update(
            target_entropy=math.fsum(a) / 128,
            print_entropy=math.fsum(b) / 128,
            entropy_mae=math.fsum(abs(x - y) for x, y in zip(a, b, strict=True)) / 128,
        )
    elif kind == "condition":
        check(
            row["mode"]
            == (
                "constant_mean_fingerprint"
                if arg == "mean"
                else "pure_neural_bottleneck"
            ),
            "Fingerprint control",
        )
        v = row["contrast"]["vectors"]
        check(
            all(len(v[k]) == 128 for k in ("code", "math", "pareto", "mean"))
            and v["pareto"]
            == [(a + b) / 2 for a, b in zip(v["code"], v["math"], strict=True)],
            "Contrast geometry",
        )
    else:
        check(row["mode"] == "blank_init_floor", "Blank control")
    return summary


def benchmark(task: str, rec: Row, split: Row) -> Row:
    check(task in SUITES, "Unexpected task")
    expected = (
        "evalplus"
        if task in ("humaneval", "mbpp")
        else "lighteval"
        if task == "math_500"
        else "lm_eval"
    )
    check(
        rec["package"] == expected
        and rec["version"] == PINS[expected]
        and rec["image"] == IMAGES[expected],
        "Evaluator drift",
    )
    scores = rec["scores"]
    check(
        set(scores) == set(map(str, split["open"][task]))
        and len(scores) == (14 if task == "minerva_math" else 12),
        "Item coverage",
    )
    check(
        all(v in (0, 1) for v in scores.values()) and bool(rec["artifacts"]),
        "Upstream records",
    )
    return dict(correct=int(sum(scores.values())), n=len(scores))


def induction_inputs() -> list[tuple[int, list[int], int]]:
    rng = random.Random(51)
    rows = []
    for offset in (64, 128, 256, 512, 1024, 2048, 4096, 8192):
        for _ in range(4):
            ids = rng.sample(range(1000, 140000), offset)
            rows.append((offset, ids + ids[:2], ids[2]))
    return rows


def induction(rows: list[Row]) -> dict[str, int]:
    scores: dict[str, int] = {}
    for row, (offset, ids, answer) in zip(rows, induction_inputs(), strict=True):
        check(
            row["offset"] == offset
            and row["prompt"] == sha(canonical(ids))
            and row["target"] == answer,
            "Induction drift",
        )
        guess = row["prediction"]
        check(type(guess) is int and 0 <= guess < 152064, "Invalid prediction")
        scores[str(offset)] = scores.get(str(offset), 0) + int(guess == answer)
    return scores


def replay_controls(dev: Row, split: Row) -> Row:
    check(
        dev["status"] == "incomplete"
        and dev["certificates"] == []
        and "fitted" not in dev,
        "Unsupported completion claim",
    )
    atlas = dev["atlas"]
    counts = routes(atlas)
    prints = dev["prints"]
    check(set(prints) == set(ARMS), "Print roster")
    summary = {arm: validate_print(arm, row, atlas) for arm, row in prints.items()}
    check(
        len({r["checkpoint"] for r in summary.values()}) == len(summary),
        "Duplicate weights",
    )
    check(
        len({sha(canonical(p["contrast"])) for p in prints.values() if "contrast" in p})
        <= 1,
        "Fingerprint drift",
    )
    installations = dev["installations"]
    check(set(installations) == set(PINS), "Evaluator coverage")
    for package, install in installations.items():
        check(
            (install["package"], install["version"], install["image"])
            == (package, PINS[package], IMAGES[package])
            and (install["verified_files"], install["installed_sha256"])
            == INSTALLATIONS[package],
            "Installation drift",
        )
    check(set(dev["measurements"]) == set(prints), "Missing model measurements")
    for arm, items in dev["measurements"].items():
        tasks = set(SUITES) if prints[arm]["depth"] == 16 else {"leaderboard_bbh"}
        check(
            set(items) == tasks | {"retention", "induction"},
            "Missing diagnostics or upstream measurements",
        )
        for task, rec in items.items():
            check(
                (rec["arm"], rec["task"], rec["checkpoint"], rec["vllm"])
                == (arm, task, summary[arm]["checkpoint"], "0.10.1.1"),
                "Unpaired measurement",
            )
            check(
                rec["packages"]
                == installations[rec.get("package", "lm_eval")]["packages"],
                "Package environment drift",
            )
            if task == "induction":
                check(rec["image"] == IMAGES["lm_eval"], "Engine image")
                summary[arm][task] = induction(rec["trials"])
            elif task == "retention":
                check(rec["image"] == IMAGES["lm_eval"], "Retention image")
                summary[arm][task] = retention(rec["witnesses"], split["passages"])
            else:
                summary[arm][task] = benchmark(task, rec, split)
    expected = {(name, "print") for name in prints} | {
        (name, task) for name, items in dev["measurements"].items() for task in items
    }
    logs = dev["logs"]
    trace = []
    for key, entry in logs.items():
        prefix, name, task, filename = key.split("/")
        check(
            prefix == "logs"
            and filename.endswith(".log")
            and len(entry["sha256"]) == 64
            and entry["start"] < entry["finish"],
            "Invalid execution log",
        )
        expected.remove((name, task))
        trace.extend([(entry["start"], 1), (entry["finish"], -1)])
    check(not expected, "Missing execution log")
    peak = 0
    running = 0
    for _, step in sorted(trace):
        running += step
        peak = max(peak, running)
    lex = dev["lexical"]
    check(lex["checkpoint"] == summary["dense-16"]["checkpoint"], "Lexical model")
    prev = 0
    for limit, x in zip((256, 4096, 65536, 262144, 1048576), lex["rows"], strict=True):
        check(
            x["tokens"] == limit
            and prev < x["distinct"] <= min(152064, limit)
            and x["sketch_bytes"] == 8396800
            and 1 <= x["participation_ratio"] <= 1024,
            "Sketch drift",
        )
        prev = x["distinct"]
    return dict(
        status="incomplete",
        eligible_lineages=counts,
        models=summary,
        lexical=lex["rows"],
        peak_overlapping_jobs=peak,
    )


def replay(dev: Row, split: Row, root: Path | None = None) -> Row:
    from validation import replay_fitted, provenance, contrasts, origin_checks
    from design import RETRIEVAL

    check(
        dev.get("status") == "frozen" and "fitted" in dev,
        "Unsupported completion claim",
    )
    original = {k: v for k, v in dev.items() if k not in {"fitted", "full1536"}}
    original["status"] = "incomplete"
    result = replay_controls(original, split)
    fitted = replay_fitted(dev, split, result["models"])
    active = provenance(dev["fitted"], dev["atlas"])
    result["models"].update(fitted)
    conflicts = origin_checks(dev)
    eligible = (
        not conflicts
        and all(
            m["audit"].get("certificate") and m["audit"]["below_limit"]
            for m in fitted.values()
        )
        and all(len(fitted[n]["audit"].get("shares", {})) >= 10 for n in RETRIEVAL)
    )
    board = dict(
        result,
        status="frozen",
        eligible=eligible,
        target_conflicts=conflicts,
        development_peak=active,
        **contrasts(fitted),
    )
    if "full1536" in dev:
        from full_replay import replay_full

        full = replay_full(dev, split, root or Path(__file__).resolve().parent)
        board["full1536"] = full
        board["eligible"] = eligible and full["eligible"]
    return board
