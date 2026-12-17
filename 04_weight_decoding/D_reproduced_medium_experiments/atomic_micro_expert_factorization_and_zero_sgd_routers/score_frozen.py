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
SCOPE = "atomic_micro_expert_factorization_and_zero_sgd_routers_stage2"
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
    panels = read(root / "panels.json")["panels"]
    for s in SUITES:
        a, h = panels["open"][s], panels["held"][s]
        require(
            len(a) == 24 and len(h) == 64 and len(set(a + h)) == 88, "Invalid split"
        )
    if not fixture:
        require(
            b["scope"] == SCOPE
            and all(
                name in b["files"]
                for name in (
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
    if not fixture:
        from paired import analyze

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
