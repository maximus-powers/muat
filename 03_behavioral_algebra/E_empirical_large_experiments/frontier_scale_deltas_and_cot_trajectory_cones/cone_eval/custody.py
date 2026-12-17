"""Deterministic replay and single-use custody. Standard library only."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

Row = dict[str, Any]
HERE = Path(__file__).resolve().parents[1]
PACKAGES = (
    "03_behavioral_algebra/behavioral-algebra/src",
    "02_behavioral_fingerprinting/behavioral-fingerprinting/src",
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
        "locks": sum(
            int((path / name).exists()) for name in ("lock.json", "reservation.lock")
        ),
        "outputs": int((path / "heldout").exists())
        + len(list((study / "results").glob("heldout*"))),
    }


def sources(study: Path) -> dict[str, str]:
    root = study.parents[2]
    files = list(study.glob("*.py")) + [study / "splits.json", study / "models.json"]
    files.extend((study / "cone_eval").rglob("*.py"))
    files.extend(study / name for name in ("metadata.json", "README.md", "mypy.ini"))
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
                # The two archived zero-shot references set the budget on the
                # task itself. Only these exact receipts may omit the CLI flag.
                archived = (
                    chat
                    and args[3] == "selected_math_500"
                    and digest(study / "results" / (label.replace("/", "_") + ".json"))
                    in {
                        "72de64694c2786f2f8d5aa1c4026b9635c3bc770c18e6dcec67e8929a8b106bc",
                        "9ef9b822a7e47f027c33358467af1574f512074e369031eaccb0162763acaee1",
                    }
                )
                require(
                    (
                        archived
                        or (
                            args[3] == f"selected_math_500|{0 if chat else 4}"
                            and "max_new_tokens:1536" in args[2]
                        )
                    )
                    and all("stop_sequence" not in arg for arg in args),
                    "Unexpected math configuration",
                )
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


def screening(study: Path) -> tuple[bool, dict[str, dict[str, str]]]:
    from .evidence import mink_decisions, semantic_passed

    semantic = semantic_passed(
        read(study / "results/semantic.json"), digest(study / "splits.json")
    )
    decisions = mink_decisions(
        read(study / "results/mink.json"), digest(study / "models.json")
    )
    tasks = set(read(study / "splits.json")["reserved"]["indices"])
    require(
        set(decisions) == set(layout(study))
        and all(set(row) == tasks for row in decisions.values()),
        "Incomplete decision matrix",
    )
    has_contrast = any(
        "eligible" in row.values()
        for label, row in decisions.items()
        if label.endswith("/cone")
    )
    return semantic and has_contrast, decisions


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
    eligible, decisions = screening(study)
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
        "captures": {
            f"{i}.pt": read(study / "results" / f"capture_{i}.json")["sha256"]
            for i in range(2, 14)
        },
        "stage2_eligible": eligible,
        "decisions": decisions,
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
        isinstance(auth, str)
        and re.fullmatch(
            r"human:[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}",
            auth,
        )
        is not None
        and hashlib.sha256(auth.encode()).hexdigest() != binding,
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
    lock = state(study) / "lock.json"
    owner = {
        "owner_id": claim["input"],
        "binding_sha256": binding,
        "authorization_sha256": hashlib.sha256(
            claim["authorization"].encode()
        ).hexdigest(),
        "claim_sha256": commitment(claim),
    }
    with lock.open("xb") as f:
        f.write(encode(owner))
    vol.commit()
    vol.reload()
    require(
        registry.get(k) == claim
        and registry.get(k + ":approval") == approval
        and lock.is_file()
        and not lock.is_symlink()
        and lock.read_bytes() == encode(owner),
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
    frozen = verify(study)
    exports = list((study / "results").glob("heldout*"))
    if not exports:
        if not frozen["stage2_eligible"]:
            print("Screening failed. Reserved evaluation is ineligible.")
        print("Development freeze verified. Stage 2 remains sealed.")
        return
    require(frozen["stage2_eligible"], "Screening failed")
    require(exports == [study / "results/heldout.json"], "Unexpected export")
    export = read(exports[0])
    verify_claim(study, export["claim"], digest(study / "scorer_binding.json"))
    require(
        authority is not None and commitment(export) == authority,
        "Missing or incorrect independent registry commitment",
    )
    require(set(export["scores"]) == set(layout(study)), "Missing reserved results")
    require(export["decisions"] == frozen["decisions"], "Changed eligibility")
    for label, row in frozen["decisions"].items():
        require(
            set(export["scores"][label])
            == {t for t, status in row.items() if status == "eligible"},
            "Unexpected reserved coverage",
        )
