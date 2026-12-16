"""Dependency-free whole-family inference and byte-for-byte receipt replay."""

import hashlib
import itertools
import json
import math
import random
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MANIFEST = RESULTS / "dev_freeze_manifest.json"
SCORER = ROOT / "stage2_scorer"
BINDING = SCORER / "scorer_binding.json"
N = 10000
Row = dict[str, Any]


def digest(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def encode(d: Any) -> str:
    return json.dumps(d, sort_keys=True, indent=2, allow_nan=False) + "\n"


def checks(files: list[Path]) -> str:
    return "".join(f"{digest(p)}  {p.relative_to(ROOT)}\n" for p in sorted(files))


def sources() -> list[Path]:
    return [
        *ROOT.glob("*.py"),
        ROOT / "README.md",
        *[
            p
            for p in RESULTS.glob("*")
            if p != MANIFEST and not p.name.startswith("heldout_")
        ],
    ]


def binding() -> Row:
    return {
        "manifest": digest(MANIFEST),
        "scorer": digest(SCORER / "evaluate_heldout.py"),
        "replay": digest(ROOT / "score_frozen.py"),
        "retries": 0,
        "claim": "clean_slate_dense_transformer_synthesis:stage2_v1",
    }


def verify() -> Row:
    m: Row = json.loads(MANIFEST.read_text())
    if (
        m["sources"] != {str(p.relative_to(ROOT)): digest(p) for p in sources()}
        or m["stage"] != "development"
    ):
        raise ValueError("source mismatch")
    if BINDING.read_text() != encode(binding()):
        raise ValueError("binding mismatch")
    local = [BINDING, *SCORER.glob("*.py")]
    sums = SCORER / "SHA256SUMS_STAGE2"
    if sums.read_text() != checks(local) or (ROOT / "SHA256SUMS").read_text() != checks(
        sources() + [MANIFEST, sums, *local]
    ):
        raise ValueError("checksum mismatch")
    return m


def avg(a: list[float]) -> float:
    return math.fsum(a) / len(a)


def families(a: list[float]) -> list[float]:
    if len(a) != 576 or not all(map(math.isfinite, a)):
        raise ValueError("invalid paired vector")
    return [avg(a[i : i + 8]) for i in range(0, len(a), 8)]


def sub(a: list[float], b: list[float]) -> list[float]:
    return [x - y for x, y in zip(a, b, strict=True)]


def assignment(cost: list[list[float]]) -> Row:
    perms = list(itertools.permutations(range(5)))
    losses = [math.fsum(cost[i][j] for i, j in enumerate(p)) for p in perms]
    if losses.count(min(losses)) != 1:
        return {"accuracy": None, "p": 1.0}
    hits = [sum(i == j for i, j in enumerate(p)) for p in perms]
    best = hits[losses.index(min(losses))]
    return {"accuracy": best / 5, "p": sum(h >= best for h in hits) / 120}


def law(row: Row) -> list[float]:
    return [1.0, math.log(row["phi"]), math.log(row["theta"]), math.log(row["budget"])]


def summarize(
    rows: list[Row], coefficients: list[float], adjusted: Row | None = None
) -> Row:
    grid = {(r["index"], r["budget"], r["method"]): r for r in rows}
    expected = set(itertools.product(range(3), (8, 24, 48), ("active", "random")))
    if len(rows) != 18 or set(grid) != expected or any(r["scale"] != 135 for r in rows):
        raise ValueError("grid mismatch")
    active = [grid[i, b, "active"] for i, b in itertools.product(range(3), (8, 24, 48))]
    primary = active[-1] | (adjusted or {})
    forecast = [
        math.exp(math.fsum(x * y for x, y in zip(law(r), coefficients, strict=True)))
        for r in active
    ]
    observed = [avg(r["paired"]) for r in active]
    sst = math.fsum((x - avg(observed)) ** 2 for x in observed)
    r2 = 1 - math.fsum(d * d for d in sub(observed, forecast)) / sst if sst else 0.0
    pairs = [
        sub(r["paired"], grid[r["index"], r["budget"], "random"]["paired"])
        for r in active
    ]
    delta = [math.fsum(col) / len(active) for col in zip(*pairs, strict=True)]
    generated = primary["super"]
    contrasts = (
        [sub(primary["paired"], primary[k]) for k in ("mean", "shuffle")]
        + [delta]
        + [sub(primary[k], generated) for k in ("linear", "editor")]
    )
    specialists = primary["teachers"]
    if len(specialists) not in (15, 20):
        raise ValueError("incomplete zoo")
    columns = list(map(families, contrasts + [sub(z, generated) for z in specialists]))
    rng = random.Random(87251)
    samples: list[list[float]] = [[] for _ in range(6)]
    for _ in range(N):
        draw = rng.choices(range(72), k=72)
        means = [math.fsum(map(c.__getitem__, draw)) / 72 for c in columns]
        for s, v in zip(samples, [*means[:5], max(means[5:])], strict=True):
            s.append(v)
    ci: Row = {}
    for name, dist, point in zip(
        ("mean", "shuffle", "active", "linear", "editor", "max_teacher"),
        samples,
        [*map(avg, contrasts), max(map(avg, columns[5:]))],
        strict=True,
    ):
        dist.sort()
        ci[name] = {
            "difference": round(point, 12),
            "lower": round(dist[249], 12),
            "upper": round(dist[9749], 12),
            "adjusted_upper": round(dist[9874], 12),
        }
    ratio = max(*primary["ratios"], primary["super_ratio"])

    def wins(k: str) -> bool:
        return bool(ci[k]["adjusted_upper"] < 0)

    gates = [
        ratio <= 1.01 and wins("mean") and wins("shuffle"),
        r2 > 0.50 and wins("active"),
        wins("linear") and wins("editor"),
        wins("max_teacher"),
    ]
    return {
        "gates": gates,
        "penalty": primary.get("penalty", 10.0),
        "accuracy_by_domain": {
            group: round(avg(generated[lo:hi]), 12)
            for group, lo, hi in [
                (name, i * 64, (i + 1) * 64)
                for i, name in enumerate(
                    ("Python", "SQL", "Math", "Clinical", "Logic", "Regex")
                )
            ]
            + [("two_hop", 384, 576)]
        },
        "contrasts": ci,
        "assignment": assignment(primary["cost"]),
        "ppl_ratio": round(ratio, 12),
        "super_ratio": round(primary["super_ratio"], 12),
        "r_squared": round(r2, 12),
        "accuracy": {
            k: round(avg(primary[k]), 12) for k in ("super", "linear", "editor")
        }
        | {"strongest": round(max(map(avg, specialists)), 12)},
        "curve": primary["curve"],
        "forecast": [round(z, 12) for z in forecast],
        "observed": [round(z, 12) for z in observed],
        "kl": round(avg(primary["paired"]), 12),
        "draws": N,
        "families": 72,
        "items": 576,
    }


def diagnostics(control: Row, confirmed: bool) -> Row:
    ladder = control["ladder"]
    transfer = control["foreign"]
    roll = control["rollouts"]
    expected = {"full", "pure", "prior"} | {
        s + str(d) for s in ("ABCD" if confirmed else "ABC") for d in range(5)
    }
    if set(roll) != expected or len(set(control["hashes"])) != 40:
        raise ValueError("incomplete diagnostic panel")
    contrasts = {}
    for arm, base in (
        ("full", "prior_true"),
        ("full", "shuffled_true"),
        ("pure", "pure_mean"),
        ("pure", "pure_shuffle"),
        ("foreign_pure", "mean_pure"),
        ("foreign_polished", "mean_polished"),
        ("foreign_polished", "mean_true_polish"),
    ):
        source = ladder if arm in ladder else transfer
        f = families(sub(source[arm], source[base]))
        rng = random.Random(87251)
        draws = sorted(math.fsum(rng.choices(f, k=72)) / 72 for _ in range(N))
        contrasts[arm + "_minus_" + base] = [
            round(avg(f), 12),
            round(draws[249], 12),
            round(draws[9749], 12),
        ]
    scores: Row = {}
    for name, r in sorted(roll.items()):
        if (
            len(r["exact"]) != 24
            or not set(r["exact"]) <= {0, 1}
            or len(r["generated_tokens"]) != 32
            or any(len(t) != 24 for t in r["generated_tokens"])
            or len(r["prose_nll"]) != 8
            or len(r["distinct_trigrams"]) != 8
        ):
            raise ValueError("bad rollout")
        scores[name] = {
            "solved": sum(r["exact"]),
            "prose_nll": round(avg(r["prose_nll"]), 10),
            "distinct_trigrams": round(avg(r["distinct_trigrams"]), 10),
            "by_domain": {
                d: sum(r["exact"][i * 8 : i * 8 + 8])
                for i, d in enumerate(("Python", "Math", "SQL"))
            },
        }
    return {
        "kl": {name: round(avg(v), 12) for name, v in (ladder | transfer).items()},
        "paired_kl": contrasts,
        "rollouts": scores,
    }


def diagnostic_report(s: Row) -> str:
    d = s["controls"]
    lines = [
        "",
        "## Neural trunk and foreign teacher controls",
        "",
        "Forward KL uses identical binary continuations. The exploratory intervals resample whole families.",
        "",
        "| Arm | Mean KL |",
        "| --- | --- |",
    ]
    lines.extend(f"| {k} | {v:.8f} |" for k, v in sorted(d["kl"].items()))
    lines += [
        "",
        "| Paired difference | Mean | 95% lower | 95% upper |",
        "| --- | --- | --- | --- |",
    ]
    lines.extend(
        f"| {k} | {v[0]:.8f} | {v[1]:.8f} | {v[2]:.8f} |"
        for k, v in sorted(d["paired_kl"].items())
    )
    lines += [
        "",
        "## Greedy continuation",
        "",
        "Every model produces 24 tokens per prefix. Distinct trigrams measure repetition only. NLL uses the real continuation text.",
        "",
        "| Model | Solved of 24 | Prose NLL | Distinct trigrams |",
        "| --- | --- | --- | --- |",
    ]
    lines.extend(
        f"| {k} | {v['solved']} | {v['prose_nll']:.5f} | {v['distinct_trigrams']:.4f} |"
        for k, v in sorted(d["rollouts"].items())
    )
    return "\n".join(lines) + "\n"


def report(s: Row, stage: str) -> str:
    return f"""# {stage} evaluation

The 72 family clusters contain 576 binary tasks. Each draw keeps all eight observations together. Negative differences favor the generator. Upper bounds use one-sided Bonferroni control across four conjunctive gates.

| Gate | Pass | Estimate | Adjusted upper bounds |
| --- | --- | --- | --- |
| Assignment | {s["gates"][0]} | KL {s["kl"]:.6f}, max PPL ratio {s["ppl_ratio"]:.6f} | mean {s["contrasts"]["mean"]["adjusted_upper"]:.6f}, shuffle {s["contrasts"]["shuffle"]["adjusted_upper"]:.6f} |
| Scaling | {s["gates"][1]} | R squared {s["r_squared"]:.6f} | active minus random {s["contrasts"]["active"]["adjusted_upper"]:.6f} |
| Comparators | {s["gates"][2]} | accuracy {s["accuracy"]["super"]:.6f} | linear {s["contrasts"]["linear"]["adjusted_upper"]:.6f}, editor {s["contrasts"]["editor"]["adjusted_upper"]:.6f} |
| Zoo | {s["gates"][3]} | strongest {s["accuracy"]["strongest"]:.6f} | max minus generated {s["contrasts"]["max_teacher"]["adjusted_upper"]:.6f} |

Exact assignment accuracy is {s["assignment"]["accuracy"]} with permutation p = {s["assignment"]["p"]}. The validation scaling fit uses the same development observations as its diagnostic. Only a separately authorized confirmation can assess out-of-sample forecasting.
""" + diagnostic_report(s)


def outputs(vectors: Row, manifest: Row) -> dict[str, str]:
    rows = vectors["grid"]
    if (
        vectors["binding"] != digest(BINDING)
        or not re.fullmatch(
            r"^human:[A-Za-z0-9][A-Za-z0-9._:/-]{2,127}$",
            vectors["human_authorization"],
        )
        or len(next(r for r in rows if "teachers" in r)["teachers"]) != 20
    ):
        raise ValueError("receipt mismatch")
    if vectors["adjusted"]["penalty"] != manifest["penalty"]:
        raise ValueError("penalty drift")
    summary = summarize(rows, manifest["coefficients"], vectors["adjusted"])
    summary["controls"] = diagnostics(vectors["controls"], True)
    out = {
        "heldout_paired_vectors.json": encode(vectors),
        "heldout_summary.json": encode(summary),
        "heldout_report.md": report(summary, "Held-out"),
    }
    out["heldout_receipt.json"] = encode(
        {
            "binding": digest(BINDING),
            "human_authorization": vectors["human_authorization"],
            "sha256": {
                k: hashlib.sha256(v.encode()).hexdigest() for k, v in out.items()
            },
        }
    )
    return out


def main() -> None:
    m = verify()
    found = {p.name for p in RESULTS.glob("heldout_*")}
    if sys.argv[1:] == ["replay", "--verify"]:
        out = outputs(
            json.loads((RESULTS / "heldout_paired_vectors.json").read_text()), m
        )
        if found != set(out) or any(
            (RESULTS / k).read_bytes() != v.encode() for k, v in out.items()
        ):
            raise ValueError("replay mismatch")
        print("Held-out replay verified.")
    elif len(sys.argv) == 1 and not found:
        print("Development freeze verified. Stage 2 remains sealed.")
    else:
        raise ValueError("invalid state or arguments")


if __name__ == "__main__":
    main()
