"""Pure standard library verification. Never opens the Volume."""

import argparse
import hashlib
import json
import math
import random
import re
from pathlib import Path
from statistics import fmean
from typing import Any

ROOT = Path(__file__).resolve().parent
SCORER = ROOT / "stage2_scorer"
RESULTS = ROOT / "results"
MANIFEST = RESULTS / "dev_freeze_manifest.json"
BINDING = SCORER / "scorer_binding.json"
CLAIM = "unstarved_chunked_hypernetwork_bakeoff:stage2_v1"
OUTPUTS = (
    "heldout_paired_vectors.json",
    "heldout_summary.json",
    "heldout_receipt.json",
)
Record = dict[str, Any]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(obj: object) -> str:
    return json.dumps(obj, allow_nan=False, sort_keys=True, indent=2) + "\n"


def inventory(scorer: bool) -> str:
    paths = []
    for p in ROOT.rglob("*"):
        parts = p.relative_to(ROOT).parts
        if any(k.startswith(".") or k == "__pycache__" for k in parts):
            continue
        if (parts[0] == "stage2_scorer") != scorer or not p.is_file():
            continue
        if p in (ROOT / "SHA256SUMS", SCORER / "SHA256SUMS_STAGE2"):
            continue
        if p.parent == RESULTS and p.name.startswith("heldout_"):
            continue
        if p.is_symlink():
            raise ValueError("Unexpected symlink")
        paths.append(p)
    return "".join(f"{digest(p)}  {p.relative_to(ROOT)}\n" for p in sorted(paths))


def binding() -> Record:
    return {
        "claim": CLAIM,
        "manifest": digest(MANIFEST),
        "development": digest(ROOT / "SHA256SUMS"),
        "evaluator": digest(SCORER / "evaluate_heldout.py"),
    }


def verify() -> Record:
    for stage, path in (
        (False, ROOT / "SHA256SUMS"),
        (True, SCORER / "SHA256SUMS_STAGE2"),
    ):
        if path.read_text() != inventory(stage):
            raise ValueError("Inventory drift")
    if json.loads(BINDING.read_text()) != binding():
        raise ValueError("Binding drift")
    manifest: Record = json.loads(MANIFEST.read_text())
    if manifest["stage2"] != "sealed":
        raise ValueError("Invalid development record")
    return manifest


def authorize(approved: str, human: str) -> Record:
    if not re.fullmatch(
        r"human:[A-Za-z0-9][A-Za-z0-9._/-]{2,127}", human
    ) or approved != digest(BINDING):
        raise PermissionError(
            "Require exact scorer digest and human authorization reference"
        )
    return verify()


def interval(values: list[float]) -> list[float]:
    rng = random.Random(181)
    boot = sorted(fmean(rng.choices(values, k=len(values))) for _ in range(10000))
    return [boot[249], boot[9749]]


def summarize(v: Record) -> Record:
    n = 16
    for k in ("kl", "mean", "shuffled", "agreement", "student_ce", "teacher_ce"):
        if len(v[k]) != n or not all(math.isfinite(x) and x >= -1e-6 for x in v[k]):
            raise ValueError("Invalid paired vectors")
    a = v["assignment"]
    matrix = a["cost"]
    perm = v["permutation"]
    if sorted(perm) != list(range(n)) or any(i == j for i, j in enumerate(perm)):
        raise ValueError("Invalid shuffle")
    if len(matrix) != n or any(
        len(row) != n or not all(math.isfinite(x) for x in row) for row in matrix
    ):
        raise ValueError("Invalid costs")
    if [r[j] for j, r in enumerate(matrix)] != v["kl"] or [
        r[j] for j, r in zip(perm, matrix, strict=True)
    ] != v["shuffled"]:
        raise ValueError("Unpaired costs")
    # Independently recover best and runner-up assignment costs by subset DP.
    states: dict[int, list[tuple[float, tuple[int, ...]]]] = {0: [(0.0, ())]}
    for row in matrix:
        nxt: dict[int, list[tuple[float, tuple[int, ...]]]] = {}
        for mask, choices in states.items():
            for i, cost in enumerate(row):
                if not mask & (1 << i):
                    key = mask | (1 << i)
                    nxt[key] = sorted(
                        nxt.get(key, []) + [(c + cost, m + (i,)) for c, m in choices]
                    )[:2]
        states = nxt
    first, second = states[(1 << n) - 1]
    unique = second[0] - first[0] > 1e-10
    if unique and list(first[1]) != a["matches"]:
        raise ValueError("Invalid assignment")
    hits = sum(i == j for i, j in enumerate(first[1]))
    der = [1, 0]
    for i in range(2, n + 1):
        der.append((i - 1) * (der[-2] + der[-1]))
    p = (
        sum(math.comb(n, i) * der[n - i] for i in range(hits, n + 1))
        / math.factorial(n)
        if unique
        else 1.0
    )
    if (
        a["unique"] != unique
        or a["p"] != p
        or (unique and (hits != a["correct"] or a["accuracy"] != hits / n))
    ):
        raise ValueError("Invalid assignment statistic")
    diff = [x - y for x, y in zip(v["kl"], v["shuffled"], strict=True)]
    return {
        **{
            k: fmean(v[k])
            for k in ("kl", "mean", "shuffled", "agreement", "student_ce", "teacher_ce")
        },
        "difference": fmean(diff),
        "interval": interval(diff),
        "assignment_accuracy": hits / n if unique else None,
        "p": p,
    }


def report(s: Record) -> str:
    return f"""# Held-out behavioral decoding

Mean forward KL was {s["kl"]:.7f} nats per token. Mean and shuffled fingerprints scored {s["mean"]:.7f} and {s["shuffled"]:.7f}.

The paired difference from shuffled was {s["difference"]:.7f} with descriptive 95% bootstrap interval {s["interval"]}. Teachers share three bases. Assignment accuracy was {s["assignment_accuracy"]} with permutation p = {s["p"]}. The random-label null requires exchangeability.
"""


def replay(folder: Path) -> str:
    verify()
    vectors, summary, receipt = [folder / name for name in OUTPUTS]
    r = json.loads(receipt.read_text())
    manifest = authorize(r["binding"], r["authorization"])
    if r["winner"] != manifest["winner"]:
        raise ValueError("Winner mismatch")
    if r["claim"] != CLAIM or r["files"] != {
        x.name: digest(x) for x in (vectors, summary)
    }:
        raise ValueError("Receipt mismatch")
    s = summarize(json.loads(vectors.read_text()))
    if encode(s) != summary.read_text():
        raise ValueError("Summary mismatch")
    return report(s)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", nargs="?", choices=["replay"])
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.mode:
        text = replay(RESULTS)
        path = RESULTS / "heldout_report.md"
        if args.verify:
            if path.read_text() != text:
                raise ValueError("Report mismatch")
        else:
            path.write_text(text)
        print("Held-out replay verified.")
    else:
        verify()
        print("Development freeze verified. Stage 2 remains sealed.")
