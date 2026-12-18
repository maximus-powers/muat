"""Read-only replay, standard library only. Run with python -S."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

STUDY = "flagship_architecture_shootout_dense_nonuniform_circuit_moe"
SPOOL = "stage2_v2"
SCOPE = STUDY + "_" + SPOOL
FROZEN_PATH = "stage1/frozen_v2"
DIRECTIVE = "88988207-ed6b-428e-923a-8d3985c20ef1"
OPEN_HASH = "56ae7f5219af9c19e9b6a46960845ae175bfff3772829664040fb94433e0c6a4"
PACKAGES = "874af0596d15b0ca36cbbefc39328c801e3470c0aaad35bac86a80e22261dcf1"
ARMS = [
    tier + suffix
    for tier in ("3B", "7B")
    for suffix in (
        "",
        "-A",
        "-B1",
        "-B2",
        "-B3",
        "-C64x256",
        "-C64x512",
        "-C1024x256",
        "-ties",
        "-slerp",
        "-model_stock",
        "-dare_ties",
        "-della",
        "-moe",
    )
]
GROUPS = {
    "math": ("aime24", "aime25", "math_500"),
    "generation": ("ifeval", "minerva_math", "mmlu_pro"),
    "likelihood": ("leaderboard_bbh", "leaderboard_musr"),
    "plus": ("mbpp", "humaneval"),
    "live": ("livecodebench",),
    "hard": ("bigcodebench",),
    "retention": ("G_heldout",),
}
TASKS = sorted(t for group in GROUPS.values() for t in group if t != "G_heldout")


def canonical(value: object) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verified(root: Path, name: str) -> bytes:
    require(
        Path(name).as_posix() == name
        and not Path(name).is_absolute()
        and ".." not in Path(name).parts,
        "Invalid name",
    )
    p = root
    for part in Path(name).parts:
        p = p / part
        require(not p.is_symlink(), "Symlink in evidence")
    require(p.is_file(), "Missing evidence")
    return p.read_bytes()


def file_sha(root: Path, name: str) -> str:
    return sha(verified(root, name))


def plan(arms: list[str]) -> tuple[str, ...]:
    return tuple(f"{arm}/{group}" for arm in sorted(arms) for group in sorted(GROUPS))


def inspect(
    root: Path, *, synthetic: bool = False
) -> tuple[dict[str, Any], dict[str, str]]:
    raw = verified(root, "dev_freeze_manifest.json")
    manifest = json.loads(raw)
    binding = verified(root, "scorer_binding.json")
    hashes = {"freeze_manifest_sha256": sha(raw), "scorer_binding_sha256": sha(binding)}
    require(
        manifest["study"] == STUDY and manifest["synthetic"] is synthetic,
        "Invalid study",
    )
    require(
        manifest["stage2"] == "sealed" and set(manifest["panels"]) == set(TASKS),
        "Invalid stage or tasks",
    )
    require(
        json.loads(binding)
        == {
            "study": STUDY,
            "scope": SCOPE,
            "manifest": sha(raw),
            "scorer": file_sha(root, "score_frozen.py"),
            "workers": list(plan(manifest["arms"])),
        },
        "Scorer drift",
    )
    files = manifest["files"]
    require("score_frozen.py" in files and len(files) > 0, "Unbound scorer")
    for key, expected in files.items():
        require(file_sha(root, key) == expected, "Changed " + key)
    covered = {
        **files,
        "dev_freeze_manifest.json": sha(raw),
        "scorer_binding.json": sha(binding),
    }
    require(
        verified(root, "SHA256SUMS")
        == "".join(f"{covered[k]}  {k}\n" for k in sorted(covered)).encode(),
        "Invalid inventory",
    )
    for task, split in manifest["panels"].items():
        opened, heldout = split["open"], split["heldout"]
        require(
            len(set(opened + heldout)) == len(opened) + len(heldout)
            and all(type(i) is int and i >= 0 for i in opened + heldout),
            "Overlapping question IDs",
        )
        if not synthetic:
            floor = {
                "leaderboard_bbh": 96,
                "mmlu_pro": 112,
                "livecodebench": 45,
                "leaderboard_musr": 48,
                "bigcodebench": 48,
            }.get(task, 64)
            if task.startswith("aime"):
                require(
                    len(opened) == 10
                    and len(heldout) == 20
                    and set(opened + heldout) == set(range(30)),
                    "Incomplete AIME",
                )
            else:
                require(
                    len(opened) >= 16 and len(heldout) >= floor, "Insufficient panel"
                )
    if not synthetic:
        development(root, manifest)
    return manifest, hashes


FLOORS = {
    "leaderboard_bbh": 0.25,
    "math_500": 0.20,
    "minerva_math": 0.10,
    "mmlu_pro": 0.15,
    "leaderboard_musr": 0.15,
    "ifeval": 0.15,
    "mbpp": 0.15,
    "humaneval": 0.15,
}
INFERENCE = (
    "rope_theta",
    "max_position_embeddings",
    "sliding_window",
    "use_sliding_window",
    "max_window_layers",
    "rms_norm_eps",
    "eos_token_id",
    "bos_token_id",
)


def code_score(states: list[str], *, hard: bool) -> int:
    require(
        isinstance(states, list)
        and len(states) == (1 if hard else 2)
        and all(s in ("pass", "fail", "timeout") for s in states),
        "Unrecognized result",
    )
    return int(all(s == "pass" for s in states))


def validate_open(rows: dict[str, Any], panels: dict[str, Any]) -> None:
    require(set(rows) == set(ARMS), "Missing architecture")
    for arm in ARMS:
        entry = rows[arm]
        stock = rows[arm.split("-")[0]]
        scores = entry["scores"]
        require(set(scores) == set(TASKS), "Incomplete open evaluation for " + arm)
        for key, outcomes in scores.items():
            require(
                len(outcomes) == len(panels[key]["open"])
                and all(type(v) is int and v in (0, 1) for v in outcomes),
                "Invalid item score",
            )
            if arm in ("3B", "7B"):
                require(
                    sum(outcomes) >= FLOORS.get(key, 0.0) * len(outcomes),
                    "Stock sanity floor failed on " + key,
                )
        guard = entry["retention"]
        require(
            len(guard["eos"]) == len(guard["repetition"]) == 128
            and all(type(v) is int and v in (0, 1) for v in guard["eos"])
            and all(0 <= v <= 1 for v in guard["repetition"])
            and 0 < guard["perplexity"] < float("inf")
            and guard["nll_count"] > 0,
            "Invalid natural retention",
        )
        config = entry["config"]
        require(
            config["rope_theta"] == 1_000_000
            and all(config[k] == stock["config"][k] for k in INFERENCE),
            "Receiver settings changed",
        )
        inventory = entry["checkpoint"]
        require(
            inventory["generation_config.json"]
            == stock["checkpoint"]["generation_config.json"]
            and any(n.endswith(".safetensors") for n in inventory)
            and all(re.fullmatch("[a-f0-9]{64}", h) for h in inventory.values()),
            "Invalid checkpoint inventory",
        )
        require(
            entry["resources"]["active_flops"] > 0
            and entry["resources"]["parameter_bytes"]
            == 2 * entry["resources"]["parameters"]
            > 0,
            "Missing resource accounting",
        )
        if "-C" in arm:
            count, width = map(int, arm.split("-C")[1].split("x"))
            require(
                config["num_experts"] == count + 8
                and config["num_experts_per_tok"] == 8
                and config["moe_intermediate_size"] == width
                and len(entry["circuit"]["layers"]) == 2,
                "Changed circuit",
            )
        if arm.endswith("-A"):
            require(entry["resources"] == stock["resources"], "Same-shape arm grew")


def stock_floors(
    rows: dict[str, Any], panels: dict[str, Any]
) -> dict[str, dict[str, float]]:
    limits: dict[str, dict[str, float]] = {}
    for arm in ("3B", "7B"):
        limits[arm] = {}
        for name in TASKS:
            items = rows[arm]["scores"][name]
            p = sum(items) / len(items)
            error = math.sqrt(p * (1 - p) / len(panels[name]["heldout"]))
            limits[arm][name] = (
                0.0 if sum(items) <= 4 else max(0, min(0.65 * p, p - 3.5 * error))
            )
    return limits


def development(root: Path, manifest: dict[str, Any]) -> None:
    def bound(name: str) -> Any:
        require(name in manifest["files"], "Unbound data")
        return json.loads(verified(root, name))

    require(
        manifest["status"] == "complete" and manifest["arms"] == ARMS,
        "Incomplete development study",
    )
    lock = manifest["packages"]
    require(
        len(lock) == 108
        and sha(canonical(lock)) == PACKAGES
        and manifest["package_sha256"] == PACKAGES,
        "Package drift",
    )
    split = bound("split.json")
    require(manifest["panels"] == split["panels"], "Question drift")
    opened = {k: v["open"] for k, v in split["panels"].items()}
    require(
        sha(json.dumps(opened, sort_keys=True).encode()) == OPEN_HASH,
        "Open panel changed",
    )
    canaries = bound("renames.json")
    for task, panel in split["panels"].items():
        audit = split["audit"][task]
        require(
            0 <= audit["max_tfidf"] < 0.50
            and -1.0001 <= audit["max_bank_cosine"] < 0.50
            and -1.0001 <= audit["max_cosine"] < 0.85
            and len(panel["heldout"])
            <= sum(audit["survivors"].values())
            <= audit["candidate_count"]
            and canaries[task][0] not in panel["heldout"],
            "Invalid confirmation panel",
        )
    index = bound("confirmation_inputs.json")
    require(
        set(index)
        == {
            "open_ids.json",
            "code_ids.json",
            "row_map.json",
            "language.zip",
            "mbpp-open.jsonl",
            "humaneval-open.jsonl",
            "bigcodebench-open.jsonl",
            "livecodebench-open.jsonl",
        }
        and all(re.fullmatch("[a-f0-9]{64}", digest) for digest in index.values()),
        "Incomplete confirmation inputs",
    )
    screen = bound("screen.json")
    require(
        screen["counts"]
        == {
            "X_fit": 256,
            "P_guard": 64,
            "P_select": 64,
            "P_cal": 64,
            "G_cal": 128,
            "G_heldout": 64,
        }
        and screen["max_tfidf"] < 0.5
        and screen["max_minilm"] < 0.5
        and screen["exact_or_span_or_syntax_hits"] == 0,
        "Contaminated bank",
    )
    eligibility = bound("eligibility.json")
    require(
        set(eligibility["gaps"]) == set(bound("models.json")) - {"3B", "7B"},
        "Missing donor",
    )
    for donor, gaps in eligibility["gaps"].items():
        require(
            set(gaps) == set(TASKS)
            and all(-float("inf") < v < float("inf") for v in gaps.values())
            and (donor in eligibility["admitted"]) == all(v < 2 for v in gaps.values()),
            "Incorrect donor screen",
        )
    require(
        set(eligibility["admitted"])
        == {"tiny", "reason-3B", "dra-3B", "math-7B", "llama", "mistral", "sft-7B"},
        "Donor roster changed",
    )
    for family in ("3B", "llama", "mistral"):
        evidence = bound(f"results/headroom-512-{family}.json")
        require(
            evidence["revision"] == bound("models.json")[family]["revision"]
            and len(evidence["delta_z"]) == 64
            and evidence["base"]["natural"]["count"] == 128,
            "Missing family data",
        )
    rows = {a: bound(f"results/{a}.json") for a in ARMS}
    validate_open(rows, manifest["panels"])
    require(
        stock_floors(rows, manifest["panels"]) == manifest["stock_floors"],
        "Stock floor drift",
    )


def replay(root: Path, *, synthetic: bool = False) -> str:
    manifest, binding = inspect(root, synthetic=synthetic)
    target = root / "heldout"
    if not target.exists() and not target.is_symlink():
        return "Development freeze verified. Stage 2 remains sealed."
    require(
        not target.is_symlink()
        and {p.name for p in target.iterdir()}
        == {"claim.json", "scores.json", "commitment.sha256"},
        "Partial export",
    )
    claim = verified(target, "claim.json")
    scores = verified(target, "scores.json")
    require(
        verified(target, "commitment.sha256") == (sha(claim + scores) + "\n").encode(),
        "Commitment mismatch",
    )
    record = json.loads(claim)
    require(
        record["binding"] == binding
        and record["scope"] == SCOPE
        and record["synthetic"] is synthetic,
        "Wrong claim",
    )
    require(
        record["status"] == "independent-pass"
        and re.fullmatch("[0-9a-f]{64}", record["audit_sha256"]) is not None,
        "Missing audit",
    )
    proof = {
        "scope": SCOPE,
        "status": "independent-pass",
        "binding": binding,
        "synthetic": synthetic,
    }
    require(
        claim == canonical({**proof, "audit_sha256": sha(canonical(proof))}),
        "Inconsistent audit receipt",
    )
    outcomes = json.loads(scores)
    require(set(outcomes) == set(plan(manifest["arms"])), "Missing workers")
    for worker, row in outcomes.items():
        group = worker.split("/")[1]
        require(set(row) == set(GROUPS[group]), "Wrong task group")
        for task, items in row.items():
            if task == "G_heldout" and not synthetic:
                require(
                    len(items["eos"]) == len(items["repetition"]) == 64
                    and all(type(v) is int and v in (0, 1) for v in items["eos"])
                    and all(0 <= v <= 1 for v in items["repetition"])
                    and 0 < items["perplexity"] < float("inf")
                    and items["nll_count"] > 0,
                    "Incomplete confirmation retention",
                )
                continue
            expected = (
                range(64)
                if task == "G_heldout"
                else manifest["panels"][task]["heldout"]
            )
            require(set(items) == {str(i) for i in expected}, "Unpaired scores")
            if group in ("plus", "hard"):
                items = {
                    i: code_score(v, hard=group == "hard") for i, v in items.items()
                }
            require(
                all(type(v) is int and v in (0, 1) for v in items.values()),
                "Invalid item outcomes",
            )
            arm = worker.split("/")[0]
            if not synthetic and arm in ("3B", "7B"):
                require(
                    sum(items.values()) / len(items)
                    >= manifest["stock_floors"][arm][task],
                    "Confirmation stock floor failed",
                )
    return "Held-out replay verified."


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    print(replay(here, synthetic=(here / "SYNTHETIC").is_file()))
