"""Deterministic replay and single-use custody. Standard library only."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any
from uuid import UUID

Row = dict[str, Any]
HERE = Path(__file__).resolve().parents[1]
PACKAGES = (
    "04_weight_decoding/weight-decoding/src",
    "03_behavioral_algebra/behavioral-algebra/src",
    "02_behavioral_fingerprinting/behavioral-fingerprinting/src",
)
COMPILER = (
    "base",
    "fused",
    "parallel",
    "single",
    "greedy",
    "shallow",
    "cold",
    "global",
    "mamba",
    "ties",
    "dare_ties",
    "model_stock",
    "linear",
)
SEALED = {"claims": 0, "locks": 0, "outputs": 0}


def read(path: Path) -> Row:
    value: Row = json.loads(path.read_bytes())
    return value


def digest(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def encode(value: object) -> bytes:
    return (
        json.dumps(value, sort_keys=True, allow_nan=False, indent=2) + "\n"
    ).encode()


def commitment(value: object) -> str:
    return hashlib.sha256(encode(value)).hexdigest()


def require(condition: bool, why: str) -> None:
    if not condition:
        raise ValueError(why)


def layout(study: Path) -> dict[str, bool]:
    if study == HERE:
        return {f"{i}/{arm}": True for i in range(3) for arm in COMPILER}
    return {
        f"{i}/{arm}": bool(i % 2)
        for i in (2, 3, 4, 5)
        for arm in (("base",) if i % 2 else ("base", "cone"))
    }


def key(study: Path) -> str:
    return study.name + ":upstream_v1:stage2"


def state(study: Path) -> Path:
    return Path("/vol/refinement_state") / study.name / "upstream_v1"


def counts(study: Path, registry: Any) -> dict[str, int]:
    path = state(study)
    return {
        "claims": int(registry.contains(key(study))),
        "locks": int((path / "reservation.lock").exists()),
        "outputs": int((path / "heldout").exists())
        + len(list((study / "results").glob("heldout*"))),
    }


def sources(study: Path) -> dict[str, str]:
    root = study.parents[2]
    files = list(study.glob("*.py")) + [study / "splits.json", study / "models.json"]
    files.extend((HERE / "upstream").glob("*.py"))
    if study != HERE:
        files.append(study / "metadata.json")
    for package in PACKAGES:
        files.extend((root / package).rglob("*.py"))
    return {str(p.relative_to(root)): digest(p) for p in sorted(set(files))}


def floors(tasks: list[str]) -> dict[str, float]:
    # These are collapse thresholds on small open samples, not target accuracies.
    return {task: 0.1 if task == "gsm8k_cot" else 0.01 for task in tasks}


def failed_stock(study: Path) -> dict[str, list[str]]:
    failures = {}
    for path in sorted((study / "results").glob("stock_*.json")):
        scores = read(path)["scores"]
        failed = [
            task
            for task, floor in floors(sorted(scores)).items()
            if not floor <= scores[task]["score"] <= 1
        ]
        if failed:
            failures[path.name] = failed
    return failures


def verify_screen(study: Path) -> None:
    proof = read(study / "results/screen.json")
    require(
        proof["claims"] == 0
        and proof["device"] == "cpu"
        and proof["splits_sha256"] == digest(study / "splits.json"),
        "Invalid screening evidence",
    )
    panel = read(study / "splits.json")
    for split in ("reserved", "fit", "selection", "covariance", "calibration"):
        report = panel[split]["screen"]
        require(
            all(
                report[name] == 0
                for name in (
                    "exact_overlap_count",
                    "ngram_overlap_count",
                    "verbatim50_overlap_count",
                    "ast_overlap_count",
                )
            )
            and report["max_sim"] < report["tau_decontam"] <= 0.5,
            "Contaminated split",
        )
    for task, ids in panel["open"]["indices"].items():
        reserved = panel["reserved"]["indices"][task]
        require(
            len(set(ids)) == len(ids)
            and len(set(reserved)) == len(reserved)
            and set(ids).isdisjoint(reserved),
            "Duplicate benchmark item",
        )


def abort_record(study: Path) -> Row:
    verify_screen(study)
    failures = failed_stock(study)
    require(bool(failures), "No failed stock score")
    return {
        "key": key(study),
        "status": "stock_floor_failed",
        "stage2_eligible": False,
        "failed": failures,
        "evidence": {
            p.name: digest(p) for p in sorted((study / "results").glob("*.json"))
        },
        "sources": sources(study),
    }


def validate(study: Path, results: Row) -> None:
    require(set(results) == set(layout(study)), "Incomplete checkpoint matrix")
    tasks = set(read(study / "splits.json")["open"]["indices"])
    for label, row in results.items():
        require(set(row["scores"]) == tasks, "Incomplete task coverage")
        require(
            any(name.endswith(".safetensors") for name in row["files"])
            and "tokenizer.json" in row["files"],
            "Missing export",
        )
        for task, score in row["scores"].items():
            package, version = {
                "math_500": ("lighteval", "0.13.0"),
                "mbpp": ("evalplus", "0.3.1"),
            }.get(task, ("lm_eval", "0.4.13"))
            receipt = score["receipt"]
            require(
                score["task"] == task
                and receipt["upstream_package"] == package
                and receipt["upstream_version"] == version,
                "Unexpected scorer",
            )
            args = receipt["cli_argv"]
            if package == "lm_eval":
                require(
                    ("--apply_chat_template" in args) == layout(study)[label]
                    and "max_gen_toks=1536" in args
                    and (not layout(study)[label] or "until=[]" in args),
                    "Invalid generation settings",
                )
                requested = json.loads(args[args.index("--samples") + 1])
                expected = read(study / "splits.json")["open"]["indices"][task]
                require(
                    requested == {task: sorted(expected)}, "Invalid sample selection"
                )
            if package == "lighteval":
                chat = layout(study)[label]
                require(f"override_chat_template={chat}" in args[2], "Invalid template")
                if not chat:
                    require("selected_math_500|4" in args, "Missing demonstrations")
                if study != HERE:
                    proof = read(study / "results/reload.json")
                    require(
                        score["subset_sha256"] == proof["subset"][str(chat)]
                        and row["files"] == proof["files"][label],
                        "Open data or checkpoint changed",
                    )

            require(
                0 <= score["score"] <= 1
                and bool(
                    re.fullmatch("[0-9a-f]{64}", score["receipt"]["raw_output_sha256"])
                ),
                "Invalid upstream evidence",
            )
        if label.endswith("/base"):
            require(
                all(
                    row["scores"][t]["score"] >= floor
                    for t, floor in floors(sorted(tasks)).items()
                ),
                "Stock floor failed",
            )
        if study == HERE:
            cal = row["calibration"]
            require(
                cal["count"] >= 64
                and cal["ppl"] > 0
                and 0 <= cal["eos_rate"] <= 1
                and 0 <= cal["repetition_rate"] <= 1,
                "Invalid calibration",
            )
            base = results[label.split("/")[0] + "/base"]["calibration"]
            passed = (
                cal["ppl"] / base["ppl"] <= 1.005
                and cal["repetition_rate"] <= base["repetition_rate"]
                and cal["eos_rate"] >= max(0.5, base["eos_rate"] - 0.01)
                and base["eos_rate"] >= 0.5
            )
            require(row["admitted"] is passed, "Incorrect retention gate")
            if label.endswith("/base"):
                require(passed, "Stock completion floor")


def manifest(study: Path) -> Row:
    require(
        not failed_stock(study) and not (study / "stock_abort.json").exists(),
        "Stock floor failed. No candidate freeze.",
    )
    verify_screen(study)
    rows = {
        label: read(study / "results" / (label.replace("/", "_") + ".json"))
        for label in layout(study)
    }
    validate(study, rows)
    if study != HERE:
        for i in range(2, 14):
            record = read(study / "results" / f"capture_{i}.json")
            require(
                record["index"] == i
                and record["revision"]
                == json.loads((study / "models.json").read_bytes())[i]["revision"]
                and 0 < record["peak_active_bytes"] < 1_100_000_000
                and record["device"] == "NVIDIA L4"
                and bool(re.fullmatch("[0-9a-f]{64}", record["sha256"])),
                "Invalid capture",
            )
    evidence = {
        p.name: digest(p)
        for p in (study / "results").glob("*.json")
        if not p.name.startswith("heldout")
    }
    return {
        "key": key(study),
        "files": {label: r["files"] for label, r in rows.items()},
        "evidence": evidence,
        "sources": sources(study),
    }


def verify(study: Path) -> Row:
    m = manifest(study)
    require(
        (study / "dev_freeze_manifest.json").read_bytes() == encode(m),
        "Development freeze mismatch",
    )
    expected = {
        "key": key(study),
        "manifest_sha256": commitment(m),
        "claim_registry": "muat-refinement-unseal-claims",
    }
    require(
        (study / "scorer_binding.json").read_bytes() == encode(expected),
        "Scorer binding mismatch",
    )
    return m


def verify_claim(study: Path, claim: Row, binding: str) -> None:
    require(claim["key"] == key(study) and claim["binding"] == binding, "Wrong claim")
    for name, prefix in [("call", "fc-"), ("input", "in-"), ("task", "ta-")]:
        require(
            bool(
                re.fullmatch(prefix + r"[A-Za-z0-9]+(?::[0-9]+-[0-9]+)?", claim[name])
            ),
            "Invalid worker",
        )
    auth = claim["authorization"]
    require(
        auth.startswith("human:")
        and str(UUID(auth[6:])) == auth[6:]
        and UUID(auth[6:]).int != 0,
        "Invalid authorization",
    )


def reserve(study: Path, registry: Any, vol: Any, claim: Row, binding: str) -> None:
    verify_claim(study, claim, binding)
    k = key(study)
    approval = {"binding": binding, "authorization": claim["authorization"]}
    require(
        counts(study, registry) == SEALED and registry.get(k + ":approval") == approval,
        "Missing approval or spent",
    )
    require(registry.put(k, claim, skip_if_exists=True), "Spent")
    lock = state(study) / "reservation.lock"
    with lock.open("xb") as f:
        f.write(encode(claim))
    vol.commit()
    vol.reload()
    require(
        registry.get(k) == claim
        and registry.get(k + ":approval") == approval
        and lock.read_bytes() == encode(claim),
        "Lock reload mismatch",
    )


def replay(study: Path, authority: str | None) -> None:
    if (study / "stock_abort.json").exists():
        require(
            not any(
                (study / file).exists()
                for file in ("dev_freeze_manifest.json", "scorer_binding.json")
            )
            and not list((study / "results").glob("heldout*")),
            "Unexpected freeze or reserved output",
        )
        require(
            encode(abort_record(study)) == (study / "stock_abort.json").read_bytes(),
            "Changed stock evidence",
        )
        print("Stock failure verified. No candidate freeze. Stage 2 remains sealed.")
        return
    verify(study)
    exports = list((study / "results").glob("heldout*"))
    if not exports:
        print("Development freeze verified. Stage 2 remains sealed.")
        return
    require(exports == [study / "results/heldout.json"], "Unexpected export")
    export = read(exports[0])
    verify_claim(study, export["claim"], digest(study / "scorer_binding.json"))
    require(
        authority is not None and commitment(export) == authority,
        "Missing or incorrect independent registry commitment",
    )
    require(set(export["scores"]) == set(layout(study)), "Missing reserved results")
