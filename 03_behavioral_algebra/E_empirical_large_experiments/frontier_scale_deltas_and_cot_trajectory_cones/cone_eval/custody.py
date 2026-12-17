"""Deterministic replay and single-use custody. Standard library only."""

from __future__ import annotations

import hashlib
import json
import math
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
    return study.name + ":upstream_v2:stage2"


def state(study: Path) -> Path:
    return Path("/vol/refinement_state") / study.name / "upstream_v2"


def archive(study: Path) -> Row:
    path = study / "upstream_v1/dev_freeze_manifest.json"
    require(
        digest(path)
        == "799f6b59bca15fae76ed232e9c588f48c3b8bc9c1632985ad94e8892e687cbd1",
        "Changed archived freeze",
    )
    return read(path)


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
    files.append(study / "protocol.md")
    files.extend((study / "upstream_v1").rglob("*.json"))
    files.extend((study / "cone_eval").rglob("*.py"))
    files.extend(study / name for name in ("metadata.json", "README.md", "mypy.ini"))
    for package in PACKAGES:
        files.extend((root / package).rglob("*.py"))
    return {str(p.relative_to(root)): digest(p) for p in sorted(set(files))}


def floors(tasks: list[str]) -> dict[str, float]:
    # These are collapse thresholds on small open samples, not target accuracies.
    return {task: 0.1 if task == "gsm8k_cot" else 0.01 for task in tasks}


def reserved_floor(task: str, score: float, n: int) -> float:
    """Descriptive collapse flag only. Never interrupt a reserved evaluation."""
    require(0 <= score <= 1 and n > 0, "Invalid calibration")
    se = math.sqrt(score * (1 - score) / n)
    return max(0.0, min(floors([task])[task], 0.65 * score, score - 3.5 * se))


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
    previous = study / "upstream_v1/splits.json"
    require(
        digest(previous)
        == "f9400da754252f47ce2ffaec2b659c8e62d163ea13aee92f46b7adbf59167c5c",
        "Changed archived split",
    )
    from .evidence import cross_version_passed

    verify_indices(panel, read(previous))
    require(
        panel["open"] == read(study / "results/before_cross_screen.json")["open"]
        and cross_version_passed(
            read(study / "results/cross_version.json"),
            digest(study / "splits.json"),
            digest(previous),
        ),
        "Cross-version contamination",
    )


def verify_indices(panel: Row, previous: Row) -> None:
    for split in ("fit", "selection", "calibration", "covariance"):
        require(
            panel[split]["indices"] == previous[split]["indices"]
            and panel[split]["prompts_sha256"] == previous[split]["prompts_sha256"],
            "Changed training bank",
        )
    for split in ("open", "reserved"):
        require(
            set(panel[split]["indices"]) == {"gsm8k_cot", "math_500"}, "Wrong tasks"
        )
    for task, ids in panel["open"]["indices"].items():
        reserved = panel["reserved"]["indices"][task]
        excluded = {
            i
            for split in ("open", "reserved")
            for i in previous[split]["indices"][task]
        }
        require(excluded.isdisjoint(ids + reserved), "Reused benchmark item")
        require(
            len(ids) == 16
            and len(reserved) == 32
            and all(
                type(i) is int and 0 <= i < (500 if task == "math_500" else 1319)
                for i in ids + reserved
            )
            and len(set(ids)) == len(ids)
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
    passed, decisions = screening(study)
    require(passed, "Screening failed")
    original = archive(study)
    for label, row in results.items():
        tasks = {t for t, status in decisions[label].items() if status == "eligible"}
        require(row["files"] == original["files"][label], "Changed checkpoint")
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
                bool(re.fullmatch("fc-[a-zA-Z0-9]+", score["call"]))
                and score["task"] == task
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
                require(
                    args[:2] == ["/opt/math/bin/lighteval", "vllm"]
                    and score["vllm"] == "0.10.1.1"
                    and args[3] == f"selected_math_500|{0 if chat else 4}"
                    and "max_new_tokens:1536" in args[2]
                    and "--save-details" in args
                    and all("stop_sequence" not in arg for arg in args)
                    and score["metric"] == "pass@k:k=1&n=1"
                    and score["subset_sha256"]
                    == read(study / "results/subsets.json")[str(chat)],
                    "Unexpected math configuration",
                )
            require(
                score["indices"] == read(study / "splits.json")["open"]["indices"][task]
                and score["samples"] == 16
                and all(
                    re.fullmatch("[0-9a-f]{64}", score[k])
                    for k in ("samples_sha256", "result_sha256")
                )
                and (
                    any(f"/upstream_v1/exports/{label}" in a for a in args)
                    if package == "lm_eval"
                    else score["source"].endswith(f"/upstream_v1/exports/{label}")
                    and args[2].startswith("model_name=/tmp/")
                    and f"/exports/{label}," in args[2]
                )
                and any("/upstream_v2/open/" in a for a in args),
                "Unexpected rows or checkpoint",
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
    certificate = read(study / "results/mink.json")
    require(
        certificate["device"] == "cpu"
        and certificate["canaries_sha256"] == digest(study / "cone_eval/canaries.py"),
        "Unbound canaries",
    )
    models_sha = digest(study / "models.json")
    decisions = mink_decisions(certificate, models_sha)
    prior = read(study / "results/mink_replay.json")
    original = study / "upstream_v1/results/mink.json"
    require(
        prior["source_sha256"]
        == digest(original)
        == archive(study)["evidence"]["mink.json"]
        and prior["pairs"] == read(original)["pairs"]
        and prior["splits_sha256"] == digest(study / "results/before_cross_screen.json")
        and prior["canaries_sha256"] == certificate["canaries_sha256"]
        and prior["device"] == "cpu"
        and mink_decisions(prior, models_sha) == decisions
        and all(
            cell["eligible"] == prior["matrix"][label][task]["eligible"]
            for label, row in certificate["matrix"].items()
            for task, cell in row.items()
        ),
        "Canary decisions disagree",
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
    reuse = read(study / "results/reuse.json")
    require(
        reuse["count"] == 78
        and reuse["bytes"] == 29_002_069_967
        and not any(reuse["upstream_v2"].values()),
        "Missing reload verification",
    )
    original = archive(study)
    for i in range(2, 14):
        record = read(study / "results" / f"capture_{i}.json")
        require(
            record["sha256"] == original["captures"][f"{i}.pt"]
            and record["index"] == i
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
        "stock_diagnostic_floors": {
            label: {
                task: reserved_floor(
                    task,
                    score["score"],
                    len(read(study / "splits.json")["reserved"]["indices"][task]),
                )
                for task, score in row["scores"].items()
            }
            for label, row in rows.items()
            if label.endswith("/base")
        },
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
    lock.parent.mkdir(parents=True, exist_ok=True)
    require(not lock.parent.is_symlink(), "Invalid lock directory")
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
    pins = [
        p
        for p in (
            study / "heldout_commitment.sha256",
            study / "results/heldout_commitment.sha256",
        )
        if p.exists() or p.is_symlink()
    ]
    exports = [p for p in (study / "results").glob("heldout*") if p not in pins]
    if not exports:
        require(authority is None and not pins, "Missing reserved export")
        if not frozen["stage2_eligible"]:
            print("Screening failed. Reserved evaluation is ineligible.")
        print("Development freeze verified. Stage 2 remains sealed.")
        return
    require(frozen["stage2_eligible"], "Screening failed")
    require(exports == [study / "results/heldout.json"], "Unexpected export")
    for pin in pins:
        require(pin.is_file() and not pin.is_symlink(), "Invalid registry commitment")
        stored = pin.read_text(encoding="ascii").strip()
        require(authority in (None, stored), "Conflicting registry commitment")
        authority = stored
    require(authority is not None, "Missing registry commitment")
    require(
        bool(re.fullmatch("[a-f0-9]{64}", authority or "")),
        "Malformed registry commitment",
    )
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
    print("Held-out replay verified.")
