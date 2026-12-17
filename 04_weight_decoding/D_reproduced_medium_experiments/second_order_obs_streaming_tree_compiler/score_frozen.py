"""Verify an immutable open record or authenticate a separately exported result."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "results/dev_freeze_manifest.json"
BINDING = ROOT / "stage2_scorer/scorer_binding.json"
KEY = ROOT.name + ":upstream_v2:stage2"
Row = dict[str, Any]
RECEIPT = ROOT / "results/heldout_receipt.json"
COMMITMENT = ROOT / "results/heldout_commitment.sha256"
SOURCE = ROOT / "source.json"
PRIOR = ROOT / "splits_v1.json"
ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
ENCODER_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
SIZES = {
    "open": {"arc_challenge": 144, "arc_easy": 288, "dialogue": 64},
    "reserved": {"arc_challenge": 38, "arc_easy": 160, "dialogue": 64},
}


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def sha(path: Path) -> str:
    require(path.is_file() and not path.is_symlink(), "Missing or indirect artifact")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> Row:
    obj = json.loads(path.read_bytes())
    require(isinstance(obj, dict), "Expected object")
    return dict(obj)


def canonical(row: Row) -> bytes:
    return (
        json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def commit(row: Row) -> str:
    return hashlib.sha256(canonical(row)).hexdigest()


def packages(repo: Path) -> dict[str, Path]:
    decoding = repo / "04_weight_decoding/weight-decoding/src"
    return {
        "weight_decoding": decoding / "weight_decoding",
        "weight_editing": decoding / "weight_editing",
        "behavioral_algebra": repo
        / "03_behavioral_algebra/behavioral-algebra/src/behavioral_algebra",
        "behavioral_fingerprinting": repo
        / "02_behavioral_fingerprinting/behavioral-fingerprinting/src/behavioral_fingerprinting",
    }


def runtime_hashes(shared: Path, sources: dict[str, Path]) -> dict[str, str]:
    return {
        name + "/" + str(path.relative_to(directory)): sha(path)
        for name, directory in {"upstream": shared, **sources}.items()
        for path in sorted(directory.rglob("*.py"))
    }


def verify_runtime(expected: dict[str, str]) -> None:
    repo = ROOT.parents[2]
    sources = packages(repo)
    shared = (
        repo
        / "03_behavioral_algebra/E_empirical_large_experiments/generalist_manifold_denoising_and_fusion/upstream"
    )
    if repo == Path("/study"):
        sources = {name: Path("/packages") / name for name in sources}
        shared = Path("/common")
    require(runtime_hashes(shared, sources) == expected, "Runtime drift")


def arc_floor(scores: Row) -> float:
    mean = math.fsum(scores.values()) / 2
    return max(
        0.0,
        mean - 3.5 * math.sqrt(mean * (1 - mean) / SIZES["reserved"]["arc_challenge"]),
    )


def check_stock(model: str, row: Row) -> None:
    scores = row["scores"]
    require(model == "HuggingFaceTB/SmolLM2-135M-Instruct", "Stock identity")
    require(set(scores) == {"arc_easy", "arc_challenge"}, "Stock tasks")
    for value in scores.values():
        require(type(value) in (int, float) and 0 < value <= 1, "Stock collapse")
    reference = read(ROOT / "results/development.json")["arms"]["stock"]["scores"]
    floor = arc_floor(reference)
    require(0 < floor <= math.fsum(scores.values()) / 2, "Stock sanity")


def check_panels(spec: Row) -> None:
    require(
        sha(PRIOR)
        == "0fb078fbf9bf28718f0364118f6c72aac9258282bb6010d31ffccf02427c048e",
        "Prior split drift",
    )
    old = read(PRIOR)
    for key in ("model", "revision", "arc", "dialogue"):
        require(spec[key] == old[key], "Source drift")
    panels = spec["splits"]
    require(set(panels) == set(old["splits"]), "Panel coverage")
    for phase in ("fit", "cal"):
        require(panels[phase] == old["splits"][phase], "Fit or calibration drift")
    other = read(ROOT / "other_panel_ids.json")
    used = {
        (task, i)
        for panel in old["splits"].values()
        for task, ids in panel["ids"].items()
        for i in ids
    }
    history = ROOT / "earlier_open.json"
    require(
        sha(history)
        == "fee9d03b54285e13853780ce1c06ac807a9a05bfc732e57ca2db120454ae5cda",
        "Earlier exposure drift",
    )
    for phase, sizes in SIZES.items():
        if phase == "reserved":
            used.update(
                (task, i) for task, rows in read(history)["ids"].items() for i in rows
            )
        ids = panels[phase]["ids"]
        require(set(ids) == set(sizes), "Panel tasks")
        exclusions = other["all" if phase == "reserved" else "reserved"]
        for task, n in sizes.items():
            rows = ids[task]
            require(
                len(rows) == n
                and all(type(i) is int and i >= 0 for i in rows)
                and rows == sorted(set(rows)),
                "Panel size or order",
            )
            keys = {(task, i) for i in rows}
            require(
                used.isdisjoint(keys) and set(rows).isdisjoint(exclusions[task]),
                "Panel overlap",
            )
            used.update(keys)
    require(
        commit(panels["open"])
        == "5e8db39155523d79641bc2bffe1038cdfe481cb06e684fa4284c528998c9c714"
        and panels["open"] == read(ROOT / "measured_open.json"),
        "Development panel drift",
    )
    require(
        spec["encoder"] == ENCODER and spec["encoder_revision"] == ENCODER_REVISION,
        "MiniLM identity",
    )
    original = {"v1_fit", "v1_cal", "v1_open", "v1_reserved"}
    require(
        set(spec["open_minilm"]) == original
        and set(spec["minilm"]) == original | {"earlier_open", "measured_open"},
        "MiniLM reference coverage",
    )
    for bank, maximum in spec["minilm"].items():
        limit = 0.50 if bank in {"v1_fit", "v1_cal"} else 0.85
        require(type(maximum) is float and -1 <= maximum < limit, "MiniLM overlap")


def code_rate(statuses: Row) -> float:
    require(set(statuses) == {f"HumanEval/{i}" for i in range(164)}, "Code tasks")
    return sum(item == [["pass", "pass"]] for item in statuses.values()) / 164


def check_code(dev: Row) -> None:
    data = read(ROOT / "results/transfer.json")["humaneval"]
    require(set(data) == set(dev["arms"]), "Code coverage")
    for arm, item in data.items():
        generation, grade = item["generation"], item["grade"]
        require(
            generation["fc_id"] == dev["fc_id"]
            and generation["arm"] == arm
            and generation["source_call"] == dev["export"]["source_call"]
            and generation["checkpoints"]
            == {
                p.split("/", 1)[1]: h
                for p, h in dev["checkpoints"].items()
                if p.startswith(arm + "/")
            }
            and grade["version"] == "0.3.1"
            and generation["record"]["files"]["samples.jsonl"] == grade["samples"],
            "Code provenance",
        )
        rate = code_rate(grade["statuses"])
        if arm == "stock":
            require(
                rate > 0.02 and rate - 3.5 * math.sqrt(rate * (1 - rate) / 164) >= 0.02,
                "Code stock collapse",
            )


def validate(arms: Row, phase: str) -> None:
    spec = read(ROOT / "splits.json")
    tasks = spec["splits"][phase]["ids"]
    require("stock" in arms and len(arms) > 1, "Missing comparison")
    check_stock(spec["model"], arms["stock"])
    destinations: set[str] = set()
    for arm, row in arms.items():
        require(
            set(row["scores"]) == set(tasks) - {"dialogue"} == set(row["receipts"]),
            "Task coverage",
        )
        for task, value in row["scores"].items():
            require(type(value) in (float, int) and 0 <= value <= 1, "Invalid score")
            receipt = row["receipts"][task]["process"]
            args = receipt["cli_argv"]
            dest = args[args.index("--output_path") + 1]
            require(
                dest not in destinations and Path(dest).parent.name == task,
                "Overlapping output",
            )
            destinations.add(dest)
            require(
                args[args.index("--model_args") + 1].split(",")[0]
                == "pretrained=/tmp/exports/" + arm,
                "Checkpoint substitution",
            )
            require(
                receipt["upstream_package"] == "lm_eval"
                and receipt["upstream_version"] == "0.4.13",
                "Harness",
            )
            require(
                args[args.index("--tasks") + 1] == task
                and json.loads(args[args.index("--samples") + 1])
                == {task: tasks[task]},
                "Sample selection",
            )
            require(
                "max_gen_toks=1536" in args
                and ("--apply_chat_template" in args) == ("Instruct" in spec["model"]),
                "Generation policy",
            )
            require(
                args[args.index("--num_fewshot") + 1]
                == ("0" if "dialogue" in tasks else "5"),
                "Shots",
            )
            require(
                bool(row["receipts"][task]["raw"])
                and len(receipt["raw_output_sha256"]) == 64,
                "Missing evidence",
            )
        if "dialogue" in tasks:
            for bank in ("cal", "panel"):
                metrics = row[bank]["metrics"]
                require(
                    metrics["count"] >= 64
                    and all(
                        0 <= metrics[k] <= 1 for k in ("eos_rate", "repetition_rate")
                    ),
                    "Retention",
                )
                require(
                    math.isfinite(row[bank]["ppl"]) and row[bank]["ppl"] > 0,
                    "Perplexity",
                )
            if arm != "stock":
                require(type(row["veto"]) is bool, "Missing veto")
                veto = False
                for bank, cap, drift in (("cal", 1.005, 0.0), ("panel", 1.010, 0.005)):
                    base = arms["stock"][bank]
                    candidate = row[bank]
                    metrics = candidate["metrics"]
                    reference = base["metrics"]
                    require(
                        metrics["count"]
                        == reference["count"]
                        == len(
                            spec["splits"]["cal" if bank == "cal" else phase]["ids"][
                                "dialogue"
                            ]
                        ),
                        "Rollout count",
                    )
                    veto |= (
                        reference["eos_rate"] < 0.50
                        or metrics["eos_rate"] < max(0.50, reference["eos_rate"] - 0.01)
                        or metrics["repetition_rate"]
                        > reference["repetition_rate"] + drift
                        or candidate["ppl"] / base["ppl"] > cap
                    )
                require(row["veto"] == veto, "Retention veto drift")


def verify() -> Row:
    binding = read(BINDING)
    require(
        binding
        == {
            "key": KEY,
            "manifest": sha(MANIFEST),
            "retries": 0,
            "max_containers": 1,
            "single_use_containers": True,
        },
        "Binding",
    )
    m = read(MANIFEST)
    verify_runtime(m["runtime"])
    require(
        m["key"] == KEY and m["preflight"] == {"claims": 0, "locks": 0, "outputs": 0},
        "Custody",
    )
    require(
        {
            "score_frozen.py",
            "stage2_cli.py",
            "export_model.py",
            "inputs.json",
            "splits.json",
            "results/development.json",
            "results/compute.json",
            "stage1.py",
            "runtime.py",
            "open_panel.py",
            "freeze_study.py",
            "panels.py",
            "source.json",
            "other_panel_ids.json",
            "splits_v1.json",
            "earlier_open.json",
            "measured_open.json",
            "protocol.md",
            "results/transfer.json",
        }
        <= m["files"].keys(),
        "Incomplete manifest",
    )
    for name, value in m["files"].items():
        require((ROOT / name).resolve().is_relative_to(ROOT), "Outside study")
        require(sha(ROOT / name) == value, "Changed " + name)
    dev = read(ROOT / "results/development.json")
    require(
        dev["study"] == ROOT.name
        and dev["fc_id"].startswith("fc-")
        and dev["checkpoints"] == m["checkpoints"]
        and bool(dev["checkpoints"]),
        "Checkpoint identity",
    )
    spec = read(ROOT / "splits.json")
    check_panels(spec)
    check_code(dev)
    require(
        sha(SOURCE)
        == "61a2a125fa29887db319ad6dd24a6cc50fb3f20fc5eb6c6c4eee05048df65f8a",
        "Source inventory",
    )
    source = read(SOURCE)
    require(
        dev["checkpoints"] == source["checkpoints"]
        and m["model_call"] == source["fc_id"]
        and dev["export"] == {**source["export"], "source_call": source["fc_id"]},
        "Replaced weights",
    )
    require(
        m["arc_floor"] == arc_floor(dev["arms"]["stock"]["scores"]), "Stock floor drift"
    )
    require(
        spec["revision"] == m["revision"]
        and len(bytes.fromhex(spec["revision"])) == 20
        and spec["model"] == m["model"]
        and m["model_call"] == dev["export"].get("source_call", dev["fc_id"])
        and m["open_screen"] == spec["open_screen"]
        and m["screen"] == spec["screen"]
        and all(
            m[k] == spec[k]
            for k in ("encoder", "encoder_revision", "open_minilm", "minilm")
        ),
        "Model or split identity",
    )
    for prefix in ("open_", ""):
        audit = spec[prefix + "screen"]
        require(
            spec["claims"] == spec[prefix + "token_8gram_overlap"] == 0
            and audit["exact_overlap_count"]
            == audit["ngram_overlap_count"]
            == audit["verbatim50_overlap_count"]
            == audit["ast_overlap_count"]
            == 0
            and audit["max_sim"] < audit["tau_decontam"] == 0.50,
            "Split screening",
        )
    require(
        set(dev["arms"])
        == {p.split("/", 1)[0] for p in m["checkpoints"] if p.endswith("/config.json")},
        "Missing checkpoint arm",
    )
    if spec["model"].endswith("135M-Instruct"):
        require(
            dev["export"]["trajectories"] >= 256,
            "Stock sanity",
        )
    validate(dev["arms"], "open")
    return m


def replay(path: Path, expected: str) -> None:
    require(path.is_file() and not path.is_symlink(), "Invalid receipt")
    row = read(path)
    require(
        path.read_bytes() == canonical(row) and commit(row) == expected,
        "Claim commitment",
    )
    claim = row["claim"]
    from uuid import UUID

    uid = UUID(claim["approval"].removeprefix("human:"))
    require(uid.version == 4 and claim["approval"] == "human:" + str(uid), "Approval")
    require(
        claim["binding"] == sha(BINDING)
        and claim["key"] == KEY
        and claim["call"].startswith("fc-")
        and claim["input"].startswith("in-"),
        "Claim identity",
    )
    require(
        set(row["arms"]) == set(read(ROOT / "results/development.json")["arms"]),
        "Arm roster",
    )
    validate(row["arms"], "reserved")


def main() -> None:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--claim-commitment")
    args = parser.parse_args()
    verify()
    files = set((ROOT / "results").glob("heldout*"))
    if files or args.claim_commitment is not None:
        require(
            RECEIPT in files and files <= {RECEIPT, COMMITMENT},
            "Expected one authenticated export",
        )
        expected = args.claim_commitment
        if COMMITMENT in files:
            require(
                COMMITMENT.is_file() and not COMMITMENT.is_symlink(),
                "Invalid commitment file",
            )
            stored = COMMITMENT.read_text(encoding="ascii").removesuffix("\n")
            require(expected is None or expected == stored, "Conflicting commitments")
            expected = stored
        if expected is None or not re.fullmatch("[0-9a-f]{64}", expected):
            raise ValueError("Missing or invalid claim commitment")
        replay(RECEIPT, expected)
        print("Held-out replay verified.")
    else:
        print("Development freeze verified. Stage 2 remains sealed.")


if __name__ == "__main__":
    main()
