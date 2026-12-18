"""Standard library replay of an externally pinned study or isolated smoke fixture."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SUITES = ("math", "gsm8k", "arc", "ifeval", "humaneval", "mbpp")
RESERVED = dict(math=64, gsm8k=64, arc=64, ifeval=64, humaneval=36, mbpp=48)
REFERENCE = dict(
    math=0.552, gsm8k=0.732, arc=0.4676, ifeval=0.425, humaneval=0.616, mbpp=0.632
)
SCOPE = "atomic_micro_expert_factorization_and_zero_sgd_routers_stage2_v2"
V1_PANELS = "941365f7278d9aa1e7ee9aa8b1ead663648274c9167906ce1e0b95d7653f0fad"
ZERO = dict.fromkeys(("approvals", "claims", "executions", "locks", "commitments"), 0)
Record = dict[str, Any]


def canonical(value: object) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def require(valid: bool, label: str) -> None:
    if not valid:
        raise ValueError(label)


def read(path: Path) -> Record:
    data = json.loads(path.read_bytes())
    require(isinstance(data, dict), "Expected an object")
    return dict(data)


def digest(path: Path) -> str:
    require(path.is_file() and not path.is_symlink(), "Missing file")
    return sha(path.read_bytes())


def reserved_plan(root: Path) -> Record:
    minimum = {
        s: math.ceil(
            n * REFERENCE[s] - 3.5 * math.sqrt(n * REFERENCE[s] * (1 - REFERENCE[s]))
        )
        for s, n in RESERVED.items()
    }
    return dict(
        panels_sha256=digest(root / "panels.json"),
        counts=RESERVED,
        stock_min_correct=minimum,
    )


def verify_screen(receipt: Record, data: Record) -> None:
    auxiliary = dict(fit=128, select=64, cal=128, held=64, prose=128, prose_held=64)
    auxiliary["prose_reserved"] = 64
    counts = dict(
        auxiliary, open=144, canaries=96, twins=96, previous=256, retained_code=84
    )
    screen = receipt["reserved_screen"]
    require(
        data["banks.json"] == receipt["bank_sha256"]
        and data["canaries.json"] == receipt["canaries_sha256"]
        and set(screen) == set(counts),
        "Incomplete reference banks",
    )
    for part, n in counts.items():
        row = screen[part]
        require(
            row["prompts"] == n
            and row["hard_conflicts"] == 0
            and 0 <= row["max_tfidf"] < 0.50
            and 0 <= row["max_minilm"] < (0.50 if part in auxiliary else 0.85),
            "Reserved prompt conflict: " + part,
        )

    retained = receipt["retention"]
    indices = retained["prose_indices"]
    require(
        len(indices) == len(set(indices)) == 64
        and all(type(i) is int and 1100 <= i < 1400 for i in indices),
        "Invalid retention IDs",
    )
    previous = dict(fit=128, select=64, cal=128, prose=128)
    require(set(retained["screen"]) == {"held", "prose_reserved"}, "Retention panels")
    for name, audit in retained["screen"].items():
        require(set(audit) == set(previous), "Retention references")
        for key, count in previous.items():
            row = audit[key]
            require(
                row["prompts"] == count
                and row["hard_conflicts"] == 0
                and 0 <= row["max_tfidf"] < 0.5
                and 0 <= row["max_minilm"] < 0.5,
                "Retention conflict: " + name + "/" + key,
            )


def validate_diagnostics(item: Record, suite: str, n: int) -> None:
    rows = item["diagnostics"]
    require(len(rows) == n, "Diagnostic count")
    caps = dict(math=1536, gsm8k=1536, ifeval=1280, humaneval=768, mbpp=768, guard=256)
    if suite in ("math", "gsm8k"):
        require(item["max_new_tokens"] == caps[suite], "Incorrect reasoning cap")
    for row in rows:
        size = row["generated_tokens"]
        prediction = row["extracted_prediction"]
        checksum = row["completion_sha256"]
        reason = row["finish_reason"]
        require(type(size) is int, "Invalid generation length")
        if suite == "arc":
            require(
                size == 0
                and checksum is None
                and reason == "likelihood"
                and type(prediction) is int
                and prediction >= 0,
                "Invalid ARC decision",
            )
            continue
        require(
            0 <= size <= caps[suite]
            and reason in ("stop", "length")
            and isinstance(checksum, str)
            and bool(re.fullmatch("[0-9a-f]{64}", checksum)),
            "Invalid completion metadata",
        )
        if suite in ("math", "gsm8k"):
            require(
                isinstance(prediction, list)
                and all(isinstance(x, str) for x in prediction),
                "Invalid extraction",
            )
        elif suite in ("humaneval", "mbpp"):
            require(isinstance(prediction, str), "Invalid program")
        else:
            require(prediction is None, "Unexpected extraction")


def separate_transcripts(item: Record, suite: str, n: int) -> list[str]:
    validate_diagnostics(item, suite, n)
    texts = item.pop("transcripts")
    require(
        isinstance(texts, list) and len(texts) == (0 if suite == "arc" else n),
        "Transcript count",
    )
    for i, text in enumerate(texts):
        require(
            isinstance(text, str)
            and sha(text.encode()) == item["diagnostics"][i]["completion_sha256"],
            "Transcript digest mismatch",
        )
    return [str(t) for t in texts]


def validate(item: Record, suite: str, indices: list[int], n: int) -> None:
    if suite == "guard":
        require(item["count"] == n, "Rollout count")
        for k in ("eos_rate", "repetition_rate", "ppl"):
            x = item[k]
            require(
                type(x) in (float, int)
                and math.isfinite(x)
                and (0 < x if k == "ppl" else 0 <= x <= 1),
                "Invalid guard measurement",
            )
    else:
        scores = item["scores"]
        require(
            item["indices"] == indices
            and len(scores) == len(indices)
            and all(type(i) is int and i in (0, 1) for i in scores),
            "Invalid paired items",
        )
        if suite in ("humaneval", "mbpp"):
            for field in ("base", "plus"):
                statuses = item.get(field)
                require(
                    isinstance(statuses, list)
                    and len(statuses) == len(indices)
                    and all(
                        isinstance(v, str) and v in ("pass", "fail", "timeout")
                        for v in statuses
                    ),
                    f"Invalid EvalPlus {field} status",
                )
            require(
                scores
                == [
                    int(u == v == "pass")
                    for u, v in zip(item["base"], item["plus"], strict=True)
                ],
                "Inconsistent EvalPlus outcomes",
            )


def jobs(m: Record) -> list[str]:
    return [name + "/" + s for name in m["finalists"] for s in (*SUITES, "guard")]


def verify(root: Path = HERE, *, fixture: bool = False) -> Record:
    m = read(root / "dev_freeze_manifest.json")
    b = read(root / "scorer_binding.json")
    require(
        m["scope"] == SCOPE and m["synthetic"] is fixture and m["custody"] == ZERO,
        "Wrong scope, evidence type or seal",
    )
    require(
        b["manifest"] == digest(root / "dev_freeze_manifest.json"),
        "Development manifest drift",
    )
    require(
        "score_frozen.py" in b["files"] and "panels.json" in b["files"],
        "Missing scorer inputs",
    )
    for file, value in b["files"].items():
        require(
            Path(file).name == file and digest(root / file) == value, "Dependency drift"
        )
    expected = {
        **b["files"],
        "dev_freeze_manifest.json": b["manifest"],
        "scorer_binding.json": digest(root / "scorer_binding.json"),
    }
    require(
        (root / "SHA256SUMS").read_text()
        == "".join(f"{v}  {k}\n" for k, v in sorted(expected.items())),
        "Checksum inventory drift",
    )
    require(
        len(set(m["finalists"])) == len(m["finalists"]) >= 2
        and "stock" in m["finalists"],
        "Invalid finalists",
    )
    receipt = read(root / "panels.json")
    panels = receipt["panels"]
    for s, n in RESERVED.items():
        a, h = panels["open"][s], panels["held"][s]
        canaries = [] if fixture else receipt["canaries"][s]
        require(
            len(a) == 24
            and len(h) == n
            and len(canaries) == (0 if fixture else 16)
            and all(type(i) is int and i >= 0 for i in a + h + canaries)
            and len(set(a + h + canaries)) == 24 + n + len(canaries),
            "Invalid split",
        )
    if not fixture:
        prior = root / "panels_v1.json"
        require(digest(prior) == V1_PANELS, "Historical panel drift")
        original = read(prior)
        require(
            panels["open"] == original["panels"]["open"]
            and receipt["canaries"] == original["canaries"],
            "Development panel drift",
        )
        for s in SUITES:
            old = original["panels"]["held"][s]
            new = panels["held"][s]
            require(
                new == old if s in ("humaneval", "mbpp") else set(new).isdisjoint(old),
                "Reserved reuse: " + s,
            )
        verify_screen(receipt, m["data_sha256"])
        require(
            m["reserved"] == reserved_plan(root), "Reserved panel or stock floor drift"
        )
        require(
            b["scope"] == SCOPE
            and all(
                name in b["files"]
                for name in (
                    "panels_v1.json",
                    "paired.py",
                    "stage2.py",
                    "custody.py",
                    "harness.py",
                    "code_scores.py",
                    "packages.json",
                    "eligibility.json",
                    "sources.json",
                    "PROTOCOL.md",
                )
            ),
            "Scoring dependencies",
        )
        require(
            m["workspace"]
            == "874af0596d15b0ca36cbbefc39328c801e3470c0aaad35bac86a80e22261dcf1",
            "Unrecognized workspace",
        )
        require(
            len(m["adaptive"]) == 36 and m["primary"] in m["finalists"],
            "Incomplete selection",
        )
        for family, trajectory in m["adaptive"].items():
            require(
                trajectory["selected"] in m["results"]
                and 0 <= len(trajectory["schedule"]) <= 8
                and all(v in (1.0, 0.7, 0.5, 0.25) for v in trajectory["schedule"]),
                "Invalid sweep",
            )
            require(
                all(family + "_" + k in m["results"] for k in ("1", "4", "8")),
                "Missing fixed sweep",
            )
        require(
            len(m["checkpoints"]) == len(m["results"])
            and set(m["finalists"]) <= set(m["results"]),
            "Incomplete inventory",
        )
        require(
            len(read(root / "packages.json")) == 108
            and m["workspace"] == digest(root / "packages.json"),
            "Package drift",
        )
        for name, r in m["results"].items():
            for s in SUITES:
                validate(r[s], s, panels["open"][s], 128)
            validate_diagnostics(r["gsm8k"], "gsm8k", 24)
            validate(r["guard"], "guard", [], 128)
            require(
                abs(r["macro"] - sum(sum(r[s]["scores"]) for s in SUITES) / 144)
                < 1e-12,
                "Invalid macro accuracy",
            )
            files = m["checkpoints"][name]["files"]
            require(
                "config.json" in files
                and "generation_config.json" in files
                and any(k.endswith(".safetensors") for k in files)
                and all(re.fullmatch("[a-f0-9]{64}", h) for h in files.values()),
                "Incomplete checkpoint",
            )
        candidates = [
            n
            for n in m["results"]
            if n.startswith("aligned_") and "_shuffled_" not in n
        ]
        chosen = min(
            candidates,
            key=lambda n: (
                -m["results"][n]["macro"],
                m["results"][n]["guard"]["ppl"],
                m["results"][n]["cost"]["resident_expert_bytes"],
                n,
            ),
        )
        require(m["primary"] == chosen, "Selection drift")
    return m


def replay(root: Path, export: Path, commitment: str, *, fixture: bool = False) -> None:
    m = verify(root, fixture=fixture)
    require(digest(export) == commitment, "Export commitment mismatch")
    data = read(export)
    require(
        data["manifest"] == digest(root / "dev_freeze_manifest.json")
        and data["binding"] == digest(root / "scorer_binding.json")
        and data["synthetic"] is fixture,
        "Wrong export binding",
    )
    panels = read(root / "panels.json")["panels"]["held"]
    require(set(data["outcomes"]) == set(jobs(m)), "Missing or unexpected worker")
    for key, item in data["outcomes"].items():
        suite = key.split("/")[1]
        validate(item, suite, panels.get(suite, []), 64)
        validate_diagnostics(item, suite, RESERVED.get(suite, 64))
    if not fixture:
        require(
            bool(re.fullmatch("[0-9a-f]{64}", data["transcripts_sha256"])),
            "Unbound transcripts",
        )
        from paired import analyze

        for suite, minimum in m["reserved"]["stock_min_correct"].items():
            require(
                sum(data["outcomes"]["stock/" + suite]["scores"]) >= minimum,
                "Stock alarm: " + suite,
            )

        print(json.dumps(analyze(m, data["outcomes"], SUITES), sort_keys=True))


def main(argv: list[str]) -> None:
    fixture = argv[:1] == ["--synthetic"]
    if fixture:
        argv = argv[1:]
    if not argv and not fixture:
        verify()
        print("Development freeze verified. Stage 2 remains sealed.")
    elif len(argv) == 2:
        replay(HERE, Path(argv[0]), argv[1], fixture=fixture)
        print("Held-out replay verified.")
    else:
        raise ValueError("Expected an export path and trusted commitment")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (
        ValueError,
        TypeError,
        OSError,
        KeyError,
        IndexError,
        AttributeError,
    ) as exc:
        print(f"Rejected: {exc}", file=sys.stderr)
        sys.exit(1)
