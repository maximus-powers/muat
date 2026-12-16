"""Standard-library paired analysis for validation and offline result replay."""

from collections import Counter
import json
import math
from pathlib import Path
from random import Random
from statistics import fmean
from typing import Any

Record = dict[str, Any]
NAMES = ("fixed", "repacked", "widening", "deepening", "cosine", "contrastive")
POLICY = {
    "selection": "Within dense and routed families maximize validation composition accuracy, then minimize forward KL, then lexical name.",
    "A": "Selected dense minus selected routed on compositions. Require positive accuracy difference and negative KL difference.",
    "B": "Selected dense minus repacked on all task items. Require positive accuracy difference and background mean NLL ratio <= 1.01 vs repacked.",
    "C": "Contrastive minus cosine background activation. Require a decrease and contrastive below 0.05.",
    "intervals": "Descriptive percentile 95%, 10000 paired resamples of ordered pairs and primitive skills within type, seed 3941. No population claim.",
    "counts": {"composition": 512, "primitive": 256, "background": 256},
    "retries": 0,
}


def encode(value: Record) -> bytes:
    return (
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()


def read(path: Path) -> Record:
    obj: Record = json.loads(path.read_bytes())
    if encode(obj) != path.read_bytes():
        raise ValueError(f"Noncanonical record {path.name}")
    return obj


def validate(data: Record) -> None:
    if set(data) != {"groups", "arms"} or set(data["arms"]) != set(NAMES):
        raise ValueError("Incomplete paired panel")
    groups = data["groups"]
    counts: Counter[str] = Counter(groups)
    for kind, n in POLICY_COUNTS.items():
        sizes = [size for g, size in counts.items() if g.startswith(kind + "/")]
        if sum(sizes) != n or (kind != "background" and set(sizes) != {32}):
            raise ValueError("Stratum mismatch")
    if len(groups) != 1024:
        raise ValueError("Wrong panel length")
    for name, rows in data["arms"].items():
        if len(rows) != len(groups):
            raise ValueError("Unpaired vectors")
        for correct, kl, nll, active in rows:
            if (
                type(correct) is not int
                or correct not in (0, 1)
                or type(active) is not int
                or active not in (0, 1)
            ):
                raise ValueError("Invalid indicator")
            if name in NAMES[:4] and active:
                raise ValueError("Dense arm fired")
            if not all(
                type(x) is float and math.isfinite(x) and x >= 0 for x in (kl, nll)
            ):
                raise ValueError("Invalid loss")


POLICY_COUNTS = {"composition": 512, "primitive": 256, "background": 256}


def metrics(data: Record) -> Record:
    validate(data)
    indices = {
        kind: [i for i, g in enumerate(data["groups"]) if g.startswith(kind + "/")]
        for kind in POLICY_COUNTS
    }
    indices["combined"] = indices["composition"] + indices["primitive"]
    return {
        name: {
            kind: {
                label: fmean(rows[i][j] for i in ids)
                for j, label in enumerate(("accuracy", "kl", "nll", "activation"))
            }
            for kind, ids in indices.items()
        }
        for name, rows in data["arms"].items()
    }


def select(scores: Record) -> dict[str, str]:
    def key(name: str) -> tuple[float, float, str]:
        m = scores[name]["composition"]
        return (-m["accuracy"], m["kl"], name)

    return {"dense": min(NAMES[2:4], key=key), "routed": min(NAMES[4:], key=key)}


def interval(data: Record, a: str, b: str, column: int, combined: bool) -> list[float]:
    groups = data["groups"]
    arms = data["arms"]
    strata = []
    for kind in ["composition", "primitive"] if combined else ["composition"]:
        strata.append(
            [
                fmean(
                    arms[a][i][column] - arms[b][i][column]
                    for i, label in enumerate(groups)
                    if label == group
                )
                for group in sorted(set(groups))
                if group.startswith(kind + "/")
            ]
        )
    rng = Random(3941)
    draws = sorted(
        fmean(v for s in strata for v in rng.choices(s, k=len(s))) for _ in range(10000)
    )
    return [draws[249], draws[9749]]


def summary(data: Record, choices: dict[str, str]) -> Record:
    scores = metrics(data)
    dense, routed = choices["dense"], choices["routed"]
    diff = {}
    for name, base, kind in [
        ("A", routed, "composition"),
        ("B", "repacked", "combined"),
    ]:
        row: Record = {}
        for j, label in enumerate(("accuracy", "kl")):
            row[label] = scores[dense][kind][label] - scores[base][kind][label]
            row[label + "_interval"] = interval(data, dense, base, j, name == "B")
        diff[name] = row
    ratio = scores[dense]["background"]["nll"] / scores["repacked"]["background"]["nll"]
    diff["A"]["passes"] = diff["A"]["accuracy"] > 0 and diff["A"]["kl"] < 0
    diff["B"].update(
        background_ratio=ratio, passes=diff["B"]["accuracy"] > 0 and ratio <= 1.01
    )
    rate = scores["contrastive"]["background"]["activation"]
    delta = rate - scores["cosine"]["background"]["activation"]
    diff["C"] = {
        "activation": delta,
        "below_five_percent": rate < 0.05,
        "passes": delta < 0 and rate < 0.05,
    }
    return {
        "selection": choices,
        "metrics": scores,
        "contrasts": diff,
        "counts": POLICY_COUNTS,
    }


def report(result: Record, title: str) -> bytes:
    lines = [
        f"# {title}",
        "",
        "Each row covers 256 primitive queries, 512 compositions and 256 technical log sequences. Losses are in nats.",
        "",
        "| Arm | Primitive accuracy | Composition accuracy | Composition KL | Combined accuracy | Background NLL | Background firing | Task firing |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in NAMES:
        m = result["metrics"][name]
        c = m["composition"]
        bg = m["background"]
        fired = f"{bg['activation']:.2%}" if name in NAMES[4:] else "-"
        tasks = f"{m['combined']['activation']:.2%}" if name in NAMES[4:] else "-"
        lines.append(
            f"| {name} | {m['primitive']['accuracy']:.2%} | {c['accuracy']:.2%} | {c['kl']:.6f} | {m['combined']['accuracy']:.2%} | {bg['nll']:.6f} | {fired} | {tasks} |"
        )
    pick = result["selection"]
    a, b, c = (result["contrasts"][key] for key in "ABC")
    lines.extend(
        [
            "",
            f"Validation selected {pick['dense']} and {pick['routed']}.",
            "",
            f"A. Dense minus routed changed composition accuracy by {100 * a['accuracy']:+.3f} percentage points and KL by {a['kl']:+.6f} nats.",
            "",
            f"B. Dense minus repacked changed combined accuracy by {100 * b['accuracy']:+.3f} percentage points. The background loss ratio was {b['background_ratio']:.6f} against a 1.01 cap.",
            "",
            f"C. Contrastive minus cosine changed background firing by {100 * c['activation']:+.3f} percentage points. The contrastive rate was {'below' if c['below_five_percent'] else 'at or above'} 5%.",
            "",
            "The JSON summary includes descriptive paired intervals. One training seed and templated inputs limit generalization.",
        ]
    )
    return ("\n".join(lines) + "\n").encode()
