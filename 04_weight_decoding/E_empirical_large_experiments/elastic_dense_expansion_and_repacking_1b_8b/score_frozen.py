"""Verify an immutable open record or authenticate a separately exported result."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "results/dev_freeze_manifest.json"
BINDING = ROOT / "stage2_scorer/scorer_binding.json"
KEY = ROOT.name + ":upstream_v1:stage2"
Row = dict[str, Any]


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


def validate(arms: Row, phase: str) -> None:
    spec = read(ROOT / "splits.json")
    tasks = spec["splits"][phase]["ids"]
    require("stock" in arms and len(arms) > 1, "Missing comparison")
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
                for bank in ("cal", "panel"):
                    eos = row[bank]["metrics"]["eos_rate"]
                    base = arms["stock"][bank]["metrics"]["eos_rate"]
                    require(
                        row["veto"] or (base >= 0.50 and eos >= max(0.50, base - 0.01)),
                        "Invalid EOS admission",
                    )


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
    require(
        spec["revision"] == m["revision"]
        and len(bytes.fromhex(spec["revision"])) == 20
        and spec["model"] == m["model"]
        and m["model_call"] == dev["export"].get("source_call", dev["fc_id"])
        and m["screen"] == spec["screen"],
        "Model or split identity",
    )
    audit = spec["screen"]
    require(
        spec["claims"] == spec["token_8gram_overlap"] == 0
        and all(v == 0 for k, v in audit.items() if k.endswith("count"))
        and audit["max_sim"] < audit["tau_decontam"],
        "Split screening",
    )
    require(
        set(dev["arms"])
        == {p.split("/", 1)[0] for p in m["checkpoints"] if p.endswith("/config.json")},
        "Missing checkpoint arm",
    )
    if spec["model"].endswith("135M-Instruct"):
        require(
            dev["export"]["trajectories"] >= 256
            and math.fsum(dev["arms"]["stock"]["scores"].values()) / 2 >= 0.373,
            "Stock sanity",
        )
    validate(dev["arms"], "open")
    return m


def replay(path: Path, expected: str) -> None:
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
    files = list((ROOT / "results").glob("heldout*"))
    if files or args.claim_commitment:
        path = ROOT / "results/heldout_receipt.json"
        require(
            files == [path] and bool(args.claim_commitment),
            "Expected one authenticated export",
        )
        replay(path, args.claim_commitment)
        print("Held-out replay verified.")
    else:
        print("Development freeze verified. Stage 2 remains sealed.")


if __name__ == "__main__":
    main()
