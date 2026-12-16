"""Dependency-free verification and paired inference from frozen observations."""

import hashlib
import json
import math
import random
import sys
from itertools import product
from pathlib import Path
from statistics import fmean
from typing import Any

ROOT = Path(__file__).resolve().parent
STAGE = ROOT / "stage2_scorer"
RESULTS = ROOT / "results"
OUTPUTS = ("heldout_paired_vectors.json", "heldout_summary.json", "heldout_report.md")
Row = dict[str, Any]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encoded(value: Any) -> str:
    return json.dumps(value, allow_nan=False, sort_keys=True, indent=2) + "\n"


def write(name: str, value: Any) -> None:
    (RESULTS / name).write_text(encoded(value))


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def checksums(root: Path, stage: bool = False) -> str:
    files = []
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if any(p.startswith(".") or p == "__pycache__" for p in rel.parts):
            continue
        if not stage and (
            rel.parts[0] == "stage2_scorer" or rel.match("results/heldout_*")
        ):
            continue
        if str(rel) == ("SHA256SUMS_STAGE2" if stage else "SHA256SUMS"):
            continue
        require(not path.is_symlink(), "Symlink in freeze")
        if path.is_file():
            files.append(f"{digest(path)}  {rel}\n")
    return "".join(files)


def verify() -> Row:
    require(
        checksums(ROOT) == (ROOT / "SHA256SUMS").read_text(),
        "Development checksum mismatch",
    )
    require(
        checksums(STAGE, True) == (STAGE / "SHA256SUMS_STAGE2").read_text(),
        "Scorer checksum mismatch",
    )
    binding = read(STAGE / "scorer_binding.json")
    for key, path in (
        ("manifest", RESULTS / "dev_freeze_manifest.json"),
        ("development_sums", ROOT / "SHA256SUMS"),
        ("scorer", STAGE / "evaluate_heldout.py"),
    ):
        require(binding[key + "_sha256"] == digest(path), key + " binding mismatch")
    manifest: Row = read(RESULTS / "dev_freeze_manifest.json")
    rows = read(RESULTS / "validation_paired_vectors.json")
    summary = summarize(rows, manifest["linear_choice"], False)
    require(summary == read(RESULTS / "validation_summary.json"), "Validation mismatch")
    require(
        report(summary, False) == (RESULTS / "validation.md").read_text(),
        "Validation report mismatch",
    )
    return manifest


def contrasts(row: Row, key: str) -> list[float]:
    scores = row["scores"]
    clean = scores["clean"]

    def avg(kind: str) -> float:
        return fmean(scores[f"delta_{kind}_{seed}"]["mse"] for seed in "ABC")

    return [
        clean["mse"] - scores[key]["mse"],
        clean["mse"] - (avg("tangled") + (avg("gate") + avg("up")) / 2) / 2,
        clean["task"] - min(scores["mean"]["task"], scores["shuffled"]["task"]),
        clean["task"] - scores["shuffled"]["task"],
    ]


def inference(pairs: list[list[float]]) -> Row:
    rng = random.Random(390)
    result: Row = {}
    for i, name in enumerate("ABC"):
        values = [p[i] for p in pairs[8 if i == 0 else 0 :]]
        observed = fmean(values)
        draws = sorted(
            fmean(
                values[j + rng.randrange(2)]
                for j in range(0, len(values), 2)
                for _ in range(2)
            )
            for _ in range(10000)
        )
        upper = draws[math.ceil(10000 * (1 - 0.05 / 3)) - 1]
        result[name] = dict(difference=observed, upper=upper, supported=upper < 0)
    result["exact_swap_p"] = exact_swaps(pairs)
    return result


def exact_swaps(pairs: list[list[float]]) -> float:
    diffs = [p[3] for p in pairs]
    actual = math.fsum(diffs)
    count = sum(
        math.fsum(v * sign for v, sign in zip(diffs, signs, strict=True)) <= actual
        for signs in product((-1, 1), repeat=len(diffs))
    )
    return count / (1 << len(diffs))


def summarize(rows: list[Row], choice: dict[str, str], heldout: bool) -> Row:
    count = 4 if heldout else 2
    require(len(rows) == 8 * count, "Cohort size")
    groups = {}
    diffs = []
    for j, r in enumerate(rows):
        cell = j // count
        m = 8 * 2 ** (cell // 2)
        seed = (60000 if heldout else 40000) + 1000 * cell + 10 * (j % count)
        require(
            (r["m"], r["s"], r["seed"], r["partner"])
            == (m, (0.02, 0.05)[cell % 2], seed, rows[j ^ 1]["seed"]),
            "Pair or stratum mismatch",
        )
        for score in r["scores"].values():
            require(
                all(math.isfinite(v) and v >= 0 for v in score.values()),
                "Invalid observation",
            )
            require(
                math.isclose(
                    score["mse"],
                    (score["task"] + score["background"]) / 2,
                    abs_tol=1e-10,
                ),
                "Invalid split loss",
            )
        key = choice[str(m)]
        ref = key[7:].rsplit("_", 1)[0]
        require(
            r["scores"][key]["probe_drift"] <= r["diagnostics"][ref]["cap"] + 1e-5,
            "Probe drift violation",
        )
        diffs.append(contrasts(r, key))
    for m in (8, 16, 32, 64):
        group = [r for r in rows if r["m"] == m]
        linear = choice[str(m)]
        ref = linear[7:].rsplit("_", 1)[0]
        arms = {
            "clean": ["clean"],
            "linear": [linear],
            "orthogonal": ["delta_orthogonal"],
            **{
                kind: [f"delta_{kind}_{k}" for k in "ABC"]
                for kind in ("tangled", "gate", "up")
            },
            **{
                k: [k]
                for k in (
                    "mean",
                    "shuffled",
                    "scratch_0",
                    "scratch_4",
                    "scratch_16",
                    "scratch_64",
                )
            },
        }
        metrics = {
            name: {
                metric: fmean(r["scores"][k][metric] for r in group for k in keys)
                for metric in ("mse", "task", "background", "kl", "drift")
            }
            for name, keys in arms.items()
        }
        groups[str(m / 16)] = dict(
            arms=metrics,
            selected=linear,
            clean_reference_drift=fmean(
                r["diagnostics"][ref]["clean_drift"] for r in group
            ),
            linear_probe_drift=fmean(r["scores"][linear]["probe_drift"] for r in group),
            cap=fmean(r["diagnostics"][ref]["cap"] for r in group),
            orientation={
                k: fmean(r["orientation"][k] for r in group)
                for k in group[0]["orientation"]
            },
        )
    result: Row = {"teachers": len(rows), "regimes": groups}
    pairs = [
        [fmean(v) for v in zip(diffs[i], diffs[i + 1], strict=True)]
        for i in range(0, len(rows), 2)
    ]
    if heldout:
        result["inference"] = inference(pairs)
    else:
        result["descriptive_swap_p"] = exact_swaps(pairs)
    return result


def report(summary: Row, heldout: bool) -> str:
    lines = [
        "# " + ("Confirmatory" if heldout else "Validation") + " results",
        "",
        f"Fresh-token MSE on {summary['teachers']} teachers. Lower is better. Each regime gives equal weight to both sparsities.",
        "",
        "| M/d | Clean | Linear | Delta orthogonal | Delta tangled | Delta gate | Delta up | Mean | Swapped |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for regime, group in summary["regimes"].items():
        lines.append(
            "| "
            + regime
            + " | "
            + " | ".join(
                f"{group['arms'][k]['mse']:.6f}"
                for k in (
                    "clean",
                    "linear",
                    "orthogonal",
                    "tangled",
                    "gate",
                    "up",
                    "mean",
                    "shuffled",
                )
            )
            + " |"
        )
    lines += [
        "",
        "## AdamW from scratch and fresh background drift",
        "",
        "| M/d | 0 steps | 4 | 16 | 64 | Clean drift | Linear drift | Selected edit |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for regime, group in summary["regimes"].items():
        a = group["arms"]
        lines.append(
            "| "
            + regime
            + " | "
            + " | ".join(f"{a['scratch_' + str(k)]['mse']:.6f}" for k in (0, 4, 16, 64))
            + f" | {group['clean_reference_drift']:.6f} | {a['linear']['drift']:.6f} | {group['selected']} |"
        )
    lines += [
        "",
        "Both drift columns use the selected retained base. The common drift ceiling applies on probes. Fresh drift can differ.",
        "",
    ]
    if heldout:
        lines += [
            "## Confirmatory contrasts",
            "",
            "Negative differences favor clean generation. The one-sided upper limits use 10,000 paired stratified bootstrap draws and Bonferroni correction.",
            "",
        ]
        for k in "ABC":
            v = summary["inference"][k]
            lines.append(
                f"- {k} has mean {v['difference']:.8f} and upper limit {v['upper']:.8f}. Supported = {v['supported']}."
            )
        lines += [
            "",
            f"Exact paired assignment p = {summary['inference']['exact_swap_p']:.8f}.",
            "",
        ]
    else:
        lines += [
            f"Exact within-pair assignment p = {summary['descriptive_swap_p']:.8f} for task MSE.",
            "",
            "These teachers selected the checkpoint and linear comparator. All comparisons are descriptive. Stage 2 remains sealed.",
            "",
        ]
    return "\n".join(lines)


def replay(manifest: Row) -> None:
    receipt = read(RESULTS / "heldout_receipt.json")
    require(
        receipt["retries"] == 0 and receipt["state_sha256"] == manifest["state_sha256"],
        "Receipt state",
    )
    require(
        len(bytes.fromhex(receipt["authorization_sha256"])) == 32,
        "Authorization digest",
    )
    require(
        receipt["binding_sha256"] == digest(STAGE / "scorer_binding.json"),
        "Receipt binding",
    )
    require(
        receipt["outputs"] == {name: digest(RESULTS / name) for name in OUTPUTS},
        "Receipt mismatch",
    )
    summary = summarize(read(RESULTS / OUTPUTS[0]), manifest["linear_choice"], True)
    require(encoded(summary) == (RESULTS / OUTPUTS[1]).read_text(), "Summary mismatch")
    require(
        report(summary, True) == (RESULTS / OUTPUTS[2]).read_text(), "Report mismatch"
    )


if __name__ == "__main__":
    manifest = verify()
    if sys.argv[1:] == ["replay", "--verify"]:
        replay(manifest)
        print("Held-out replay verified.")
    elif len(sys.argv) == 1:
        require(
            not any(RESULTS.glob("heldout_*")), "Use replay --verify for scored results"
        )
        print("Development freeze verified. Stage 2 remains sealed.")
    else:
        raise SystemExit("Expected no arguments or replay --verify")
