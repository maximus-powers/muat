"""Deterministic replay and single-use custody. Standard library only."""

from __future__ import annotations

import hashlib
import json
import math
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
    "no_obs",
    "no_qr",
    "expanded",
    "della",
    "task_arithmetic",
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
    return {f"{i}/{arm}": True for arm in COMPILER for i in (1, 2)}


def key(study: Path) -> str:
    return study.name + ":isolated_l40s:stage2"


def state(study: Path) -> Path:
    return Path("/vol/refinement_state") / study.name / "isolated_l40s"


def development_state(study: Path) -> Path:
    return Path("/vol/refinement_state") / study.name / "upstream_v1"


def counts(study: Path, registry: Any) -> dict[str, int]:
    path = state(study)
    return {
        "claims": int(registry.contains(key(study))),
        "locks": sum(
            int((path / n).exists()) for n in ("reservation.lock", "lock.json")
        ),
        "outputs": int(registry.contains(key(study) + ":commitment"))
        + int((path / "heldout").exists())
        + int((path / "heldout.json").exists())
        + len(list((study / "results").glob("heldout*"))),
    }


def sources(study: Path) -> dict[str, str]:
    root = study.parents[2]
    files = list(study.glob("*.py")) + [study / "splits.json", study / "models.json"]
    files.extend(
        study / p
        for p in (
            "prose.txt",
            "reserved_prose.txt",
            "confirmation/screen.json",
            "confirmation/overlap.json",
            "confirmation/passages.txt",
            "historical/prior_confirmation/splits.json",
            "historical/prior_confirmation/reserved_prose.txt",
            "historical/splits.json",
            "historical/results/screen.json",
            "historical/development/prose.txt",
            "historical/development/splits.json",
            "historical/development/screen.json",
            "historical/development/overlap.json",
        )
    )
    files.extend((study / "qwen").glob("*.py"))
    files.extend((study / "upstream").glob("*.py"))
    return {str(p.relative_to(root)): digest(p) for p in sorted(set(files))}


def floors(tasks: list[str]) -> dict[str, float]:
    # These are collapse thresholds on small open samples, not target accuracies.
    limits = {
        "gsm8k_cot": 0.25,
        "math_500": 0.125,
        "ifeval": 0.1875,
        "arc_challenge": 0.25,
        "mbpp": 0.125,
    }
    return {task: limits[task] for task in tasks}


def reserved_floors(study: Path, row: Row) -> dict[str, float]:
    counts = read(study / "splits.json")["reserved"]["indices"]
    limits = {}
    for task, ids in counts.items():
        score = row["scores"][task]
        p = score["score"]
        n = len(ids)
        se = math.sqrt(p * (1 - p) / n)
        # A zero on a very sparse panel is compatible with the stock model.
        limits[task] = (
            0.0
            if sum(score["items"].values()) <= 2
            else min(0.65 * p, max(0.0, p - 3.5 * se))
        )
    return limits


def check_reserved_stock(scores: Row, limits: dict[str, float]) -> None:
    require(
        set(scores) == set(limits) and any(s["score"] > 0 for s in scores.values()),
        "Stock panel collapsed",
    )
    require(
        all(limits[t] <= s["score"] <= 1 for t, s in scores.items()),
        "Reserved stock floor failed",
    )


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
    proof = read(study / "confirmation/screen.json")
    spent = read(study / "results/screen.json")
    prior = study / "historical/prior_confirmation"
    archive = study / "historical"
    original = archive / "development"
    require(
        proof["claims"] == 0
        and proof["development_token_min"] == 10
        and proof["token_min"] == 8
        and proof["encoder"]
        == "sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
        and proof["device"] == "cpu"
        and proof["prior_splits_sha256"]
        == spent["splits_sha256"]
        == digest(prior / "splits.json")
        and proof["prior_prose_sha256"]
        == spent["prose_sha256"]
        == digest(prior / "reserved_prose.txt")
        and proof["splits_sha256"] == digest(study / "splits.json")
        and proof["prose_sha256"] == digest(study / "reserved_prose.txt")
        and proof["archive_prose_sha256"] == digest(original / "prose.txt")
        and proof["archive_sha256"]
        == digest(archive / "splits.json")
        == read(archive / "results/screen.json")["splits_sha256"]
        and proof["development_sha256"]
        == digest(original / "splits.json")
        == read(original / "screen.json")["splits_sha256"],
        "Invalid screening evidence",
    )
    panel = read(study / "splits.json")
    previous = read(original / "splits.json")
    historical = read(archive / "splits.json")
    require(
        dict(panel, reserved=previous["reserved"]) == previous,
        "Changed development panel",
    )
    audit = read(study / "confirmation/overlap.json")
    prior_panel = read(prior / "splits.json")
    require(
        dict(prior_panel, reserved=previous["reserved"]) == previous,
        "Changed prior development",
    )
    held = panel["reserved"]
    ids = held["indices"]
    rollouts = held["rollout_indices"]
    passages = (study / "reserved_prose.txt").read_text().splitlines()
    expected = {
        "math_500": 16,
        "gsm8k_cot": 16,
        "arc_challenge": 16,
        "ifeval": 16,
        "mbpp": 8,
    }
    require(
        set(panel["open"]["indices"]) == set(expected) == set(ids)
        and len(rollouts) == len(set(rollouts)) == 64
        and len(passages) == len(set(passages)) == 7
        and all(
            re.fullmatch("[a-f0-9]{64}", held[k])
            for k in ("rollout_sha256", "prompts_sha256")
        ),
        "Missing task or retention panel",
    )
    report = audit["reserved"]
    blocked: set[tuple[str, int]] = set()
    sizes = {
        "active/prose": 7,
        "archive/prose": 8,
        "prior/prose": 7,
        "prior/rollouts": 64,
    }
    blocked.update(("train", i) for i in prior_panel["reserved"]["rollout_indices"])
    for name, source in (
        ("active", previous),
        ("archive", historical),
        ("prior", {"reserved": prior_panel["reserved"]}),
    ):
        for split, bank in source.items():
            key_name = f"{name}/{split}"
            sizes[key_name] = sum(len(v) for v in bank["indices"].values())
            if split in {"fit", "selection"}:
                sizes[key_name + "_questions"] = sizes[key_name]
            for task, indices in bank["indices"].items():
                blocked.update((task, i) for i in indices)
    require(
        report["banks"] == sizes
        and report["token_min"] == 8
        and report["id_overlap_count"] == 0
        and report["max_lexical"] < 0.5
        and report["max_word_pairs"] < 0.5
        and report["max_dense_benchmark"] < 0.85
        and report["max_dense_development"] < 0.5
        and report["max_normalized_development"] < 0.5
        and report["max_prose_benchmark"] < 0.5
        and held["rollout_sources"] == {"gsm8k_train": 0, "math_prealgebra_train": 7473}
        and report["pool_sizes"]["train"] == 8678
        and report["pool_sizes"]["mbpp"] == 378
        and set(report["selection"]) == set(expected) | {"train"},
        "Invalid cross-version audit",
    )
    for task, limit in expected.items():
        opened = panel["open"]["indices"][task]
        require(len(opened) == len(set(opened)) == limit, "Invalid development size")
    for task, chosen in {**ids, "train": rollouts}.items():
        n = 64 if task == "train" else 16
        pool = report["pool_sizes"][task]
        detail = report["selection"][task]
        examined = detail["examined"]
        strict = detail["strict"]
        threshold = 0.50
        if task == "mbpp" and strict == 0:
            threshold = 0.85
        if task == "gsm8k_cot" and strict < n:
            threshold = 0.51
        require(
            0 < len(chosen) == len(set(chosen)) <= n
            and len(chosen) <= examined <= pool
            and (task == "mbpp" or len(chosen) == n)
            and (examined == pool or (strict >= n and task != "mbpp"))
            and 0 <= strict <= detail["eligible"] <= examined
            and (threshold > 0.50 or strict == detail["eligible"])
            and len(chosen) == min(n, detail["eligible"])
            and detail["max_benchmark"] < detail["benchmark_threshold"] == threshold
            and all(
                type(i) is int and 0 <= i < pool and (task, i) not in blocked
                for i in chosen
            ),
            "Duplicate item or incomplete draw",
        )
    require(report["selection"] == held["selection"], "Changed selection audit")
    maximum = max(d["benchmark_threshold"] for d in held["selection"].values())
    for split, n in {
        "reserved": sum(len(v) for v in ids.values()) + len(rollouts) + len(passages),
        "fit": 256,
        "selection": 16,
        "covariance": 8,
        "calibration": 64,
        "prose": 7,
    }.items():
        report = audit[split]
        require(
            report["count"] == n and report["token_overlap_counts"] == [0] * 4,
            "Invalid cross-panel audit",
        )
        if split == "reserved":
            require(
                all(report[k] == v for k, v in held["screen"].items()),
                "Different screen results",
            )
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
            and report["max_sim"]
            < report["tau_decontam"]
            == (maximum if split == "reserved" else 0.5),
            "Contaminated split",
        )


def validate(study: Path, results: Row) -> None:
    require(set(results) == set(layout(study)), "Incomplete checkpoint matrix")
    tasks = set(read(study / "splits.json")["open"]["indices"])
    stock_time = max(results[f"{i}/base"]["evaluated_at_utc"] for i in (1, 2))
    for label, row in results.items():
        require(row["started_at_utc"] < row["evaluated_at_utc"], "Invalid timeline")
        if not label.endswith("/base"):
            require(row["started_at_utc"] > stock_time, "Stock must finish first")
        require(set(row["scores"]) == tasks, "Incomplete task coverage")
        require(
            any(name.endswith(".safetensors") for name in row["files"])
            and "tokenizer.json" in row["files"],
            "Missing export",
        )
        receiver = results[label.split("/")[0] + "/base"]["files"]
        for file in ("tokenizer.json", "chat_template.jinja", "generation_config.json"):
            require(row["files"][file] == receiver[file], "Different native metadata")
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
            items = score["items"]
            expected_ids = read(study / "splits.json")["open"]["indices"][task]
            require(
                set(items) == set(map(str, expected_ids))
                and all(type(v) is int and v in (0, 1) for v in items.values())
                and abs(sum(items.values()) / len(items) - score["score"]) < 1e-6
                and bool(re.fullmatch("[0-9a-f]{64}", score["samples_sha256"])),
                "Invalid upstream item evidence",
            )
            if package == "lm_eval":
                require(
                    ("--apply_chat_template" in args) == layout(study)[label]
                    and "--log_samples" in args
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
                    "--save-details" in args and "max_new_tokens:1536" in args[2],
                    "Missing LightEval details or generation budget",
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
        arm = label.split("/")[1]
        if arm in COMPILER[-6:]:
            merge = row["compilation"]
            index = label.split("/")[0]
            config = study / "mergekit" / (label + ".yaml")
            spec = read(config)
            require(
                digest(config) == merge["yaml_sha256"]
                and spec["merge_method"] == arm
                and spec["dtype"] == "bfloat16",
                "Changed merge recipe",
            )
            inputs = [Path(entry["model"]) for entry in spec["models"]]
            require(
                [p.name for p in inputs] == ["single", "fused"]
                and inputs[0].parent == inputs[1].parent
                and inputs[0].parent.name == index,
                "Unexpected merge inputs",
            )
            if arm != "linear":
                require(
                    Path(spec["base_model"]) == inputs[0].parent / "expanded",
                    "Changed merge base",
                )
            require(
                merge["cli_argv"][3:] == ["--cuda", "--random-seed", "132971"],
                "Changed merge settings",
            )
            require(
                merge["upstream_package"] == "mergekit"
                and merge["upstream_version"] == "0.1.4"
                and merge["cli_argv"][0] == "mergekit-yaml"
                and bool(re.fullmatch("[0-9a-f]{64}", merge["yaml_sha256"])),
                "Invalid merge evidence",
            )
        elif arm not in {"base", "expanded"}:
            proof = row["compilation"]
            require(
                proof["zero_edit"] == 0
                and 0 <= proof["fp32_split_max_abs"] < 1e-6
                and 0 <= proof["fp32_output_max_abs"] < 1e-6,
                "Gauge failed",
            )
            require(
                bool(proof["donors"])
                and all(
                    not c["quarantine"] and c["gap"] <= 2 and c["tokens"] > 0
                    for c in proof["donors"].values()
                ),
                "Donor screen failed",
            )
        if study == HERE:
            cal = row["calibration"]
            require(
                row["prose_sha256"] == digest(study / "prose.txt"),
                "Wrong perplexity corpus",
            )
            if "initial_ppl" in row:
                corrected = read(
                    study / "results" / ("prose_" + label.replace("/", "_") + ".json")
                )
                require(
                    arm == "base"
                    and corrected["files"] == row["files"]
                    and corrected["ppl"] == cal["ppl"]
                    and corrected["prose_sha256"] == row["prose_sha256"]
                    and corrected["evaluated_at_utc"] <= row["evaluated_at_utc"],
                    "Unbound prose measurement",
                )
            require(
                cal["count"] >= 64
                and cal["ppl"] > 0
                and 0 <= cal["eos_rate"] <= 1
                and 0 <= cal["repetition_rate"] <= 1,
                "Invalid calibration",
            )
            base = results[label.split("/")[0] + "/base"]["calibration"]
            passed = (
                cal["ppl"] / base["ppl"] <= 1.010
                and cal["repetition_rate"] <= base["repetition_rate"] + 0.01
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
    evidence = {
        p.name: digest(p)
        for p in (study / "results").glob("*.json")
        if not p.name.startswith("heldout")
    }
    return {
        "key": key(study),
        "stock_evaluated_at_utc": max(
            rows[f"{i}/base"]["evaluated_at_utc"] for i in (1, 2)
        ),
        "reserved_stock_floors": {
            k: reserved_floors(study, v) for k, v in rows.items() if k.endswith("/base")
        },
        "packages": package_inventory(study),
        "nested_modules": package_inventory(study, nested=True),
        "paired": comparisons(rows),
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
    auth = claim["authorization_sha256"]
    owner = UUID(claim["owner_id"])
    require(
        owner.version == 4
        and str(owner) == claim["owner_id"]
        and claim["binding_sha256"] == binding
        and "authorization" not in claim,
        "Invalid custody fields",
    )
    require(
        bool(re.fullmatch("[a-f0-9]{64}", auth)) and auth != "0" * 64,
        "Invalid authorization",
    )


def reserve(study: Path, registry: Any, vol: Any, claim: Row, binding: str) -> None:
    verify_claim(study, claim, binding)
    k = key(study)
    approval = {
        "key": k,
        "binding_sha256": binding,
        "authorization_sha256": claim["authorization_sha256"],
    }
    require(
        registry.get(k + ":approval") == approval and counts(study, registry) == SEALED,
        "Missing approval or spent",
    )
    require(registry.put(k, claim, skip_if_exists=True), "Spent")
    lock = state(study) / "lock.json"
    lock.parent.mkdir(parents=True, exist_ok=True)
    locked = dict(claim, claim_sha256=commitment(claim))
    with lock.open("xb") as f:
        f.write(encode(locked))
    vol.commit()
    vol.reload()
    require(
        registry.get(k) == claim
        and registry.get(k + ":approval") == approval
        and lock.read_bytes() == encode(locked),
        "Lock reload mismatch",
    )


def active_claim(
    study: Path, registry: Any, vol: Any, call: str, claim_sha256: str
) -> Row:
    """Authenticate a durable, unfinished reservation before any panel read."""
    vol.reload()
    k = key(study)
    root = state(study)
    claim = registry.get(k)
    lock = root / "lock.json"
    require(
        isinstance(claim, dict)
        and claim.get("call") == call
        and commitment(claim) == claim_sha256
        and lock.is_file()
        and lock.read_bytes() == encode(dict(claim, claim_sha256=claim_sha256))
        and not (root / "heldout" / "heldout.json").exists()
        and not (root / "heldout.json").exists()
        and not registry.contains(k + ":commitment"),
        "Missing or inactive reservation",
    )
    verify_claim(study, claim, digest(study / "scorer_binding.json"))
    require(
        registry.get(k + ":approval")
        == {
            field: claim[field]
            for field in ("key", "binding_sha256", "authorization_sha256")
        },
        "Approval mismatch",
    )
    return dict(claim)


def replay(study: Path, authority: str | None) -> None:
    m = verify(study)
    sidecars = [
        p
        for p in (
            study / "heldout_commitment.sha256",
            study / "results/heldout_commitment.sha256",
        )
        if p.exists()
    ]
    exports = [p for p in (study / "results").glob("heldout*") if p not in sidecars]
    if sidecars:
        require(len(sidecars) == 1 and bool(exports), "Ambiguous or orphan commitment")
        saved = sidecars[0].read_text(encoding="ascii").strip()
        require(
            authority is None or saved == authority, "Conflicting registry commitment"
        )
        authority = saved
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
    require(
        export["lock"]
        == dict(export["claim"], claim_sha256=commitment(export["claim"])),
        "Incorrect lock",
    )
    verify_export(study, m, export)
    print("Held-out replay verified.")


def verify_export(study: Path, m: Row, export: Row) -> None:
    authorizations = export["claim"].get("arm_authorizations", {})
    require(
        set(authorizations) == set(layout(study))
        and len(set(authorizations.values())) == len(authorizations)
        and all(re.fullmatch("[a-f0-9]{64}", sha) for sha in authorizations.values()),
        "Invalid arm authorizations",
    )
    calls = export.get("worker_calls", {})
    require(
        set(calls) == set(layout(study))
        and len(set(calls.values())) == len(calls)
        and export["claim"]["call"] not in calls.values()
        and all(re.fullmatch(r"fc-[A-Za-z0-9]+", call) for call in calls.values()),
        "Missing or reused worker calls",
    )
    require(set(export["scores"]) == set(layout(study)), "Missing reserved results")
    from .evidence import validate_retention

    panel = read(study / "splits.json")["reserved"]
    indices = panel["indices"]
    prose = (study / "reserved_prose.txt").read_text().splitlines()
    require(
        set(export.get("retention", {})) == set(layout(study)),
        "Missing reserved retention",
    )
    for label, scores in export["scores"].items():
        validate_retention(export["retention"][label], panel["rollout_indices"], prose)
        require(set(scores) == set(indices), "Missing reserved task")
        for task, score in scores.items():
            items = score["items"]
            require(
                set(items) == set(map(str, indices[task]))
                and all(type(v) is int and v in (0, 1) for v in items.values())
                and abs(sum(items.values()) / len(items) - score["score"]) < 1e-6,
                "Bad reserved item vector",
            )
        if label.endswith("/base"):
            check_reserved_stock(scores, m["reserved_stock_floors"][label])
    require(
        export.get("paired") == paired_results(export["scores"]), "Unpaired results"
    )


def paired_results(scores: Row) -> Row:
    return comparisons({label: {"scores": row} for label, row in scores.items()})


def package_inventory(study: Path, *, nested: bool = False) -> dict[str, str]:
    root = study.parents[2]
    inventory = {
        str(p.relative_to(root)): digest(p)
        for folder in PACKAGES
        for p in (root / folder).rglob("*.py")
        if (len(p.relative_to(root / folder).parts) > 2) == nested
    }
    require(len(inventory) == (9 if nested else 93), "Incomplete package inventory")
    return inventory


def paired_stats(stock: dict[str, int], arm: dict[str, int]) -> Row:
    import math
    import random

    require(stock.keys() == arm.keys() and bool(stock), "Unpaired questions")
    delta = [arm[k] - stock[k] for k in sorted(stock)]
    n = len(delta)
    wins = delta.count(1)
    losses = delta.count(-1)
    m = wins + losses
    p = min(1.0, 2 * sum(math.comb(m, j) for j in range(min(wins, losses) + 1)) / 2**m)
    rng = random.Random(132971)
    draws = sorted(sum(rng.choices(delta, k=n)) / n for _ in range(10000))
    return {
        "n": n,
        "delta": sum(delta) / n,
        "lower_99": draws[99],
        "two_sided_exact_sign_p": p,
    }


def comparisons(rows: Row) -> Row:
    return {
        label: {
            task: paired_stats(
                rows[label.split("/")[0] + "/base"]["scores"][task]["items"],
                score["items"],
            )
            for task, score in row["scores"].items()
        }
        for label, row in rows.items()
        if not label.endswith("/base")
    }
