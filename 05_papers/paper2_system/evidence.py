"""Derive the manuscript's tables from the four frozen study summaries."""

import argparse
import json
from collections import defaultdict
from hashlib import sha256
from itertools import permutations
from pathlib import Path
from statistics import mean
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCES = {
    "03_weight_decoding/E_empirical_large_experiments/yoneda_decode/yoneda_decode_summary.json": "e4e189bc64a044e079b227085d25bd6d4f7066489b6ef63e6ea855b887e470fc",
    "spaces/atlas_xray/yoneda_atlas_summary.json": "fac2b664033eec7fb00c3fa37654e0c91ec076b2f6a74db473717651e1e6a8bf",
    "spaces/modality_transplant/yoneda_graft_summary.json": "cc69626519e54383e5f08700f7795fe8ff536ada275f8e2e95ac48573f06ece5",
    "spaces/surgical_editor/yoneda_edit_summary.json": "ee1680b7c10576a16eeefe67ff9fee11c1a35740c15c6f88bf6aa3ef119bb5bb",
}
N = 1000  # Ten CIFAR-100 classes with 100 test images each.


def read_summary(path: Path, digest: str) -> dict[str, Any]:
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Study summary changed: {path}")
    study: dict[str, Any] = json.loads(data)
    return study


def correct(accuracy: float, n: int) -> int:
    """Recover counts, allowing for float32 aggregation noise."""
    count = round(n * accuracy)
    if not 0 <= count <= n or abs(count / n - accuracy) > 1e-6:
        raise ValueError(f"Accuracy {accuracy} inconsistent with {n} examples")
    return count


def agreement_bounds(t: int, s: int, n: int) -> tuple[int, int]:
    """Sharp given two correct counts on the same examples and >= 3 classes."""
    if not (0 <= t <= n and 0 <= s <= n):
        raise ValueError("Impossible number of correct answers")
    return max(0, t + s - n), n - abs(t - s)


def rates(values: list[float]) -> str:
    return " & ".join(f"{100 * x:.2f}" for x in values)


def vision(v: dict[str, Any]) -> dict[str, str]:
    tasks = v["plan"]["tasks"][40:48]
    matrix = [[correct(x, N) for x in row] for row in v["assignment"]["matrix"]]
    if len(tasks) != 8 or len(matrix) != 8 or any(len(row) != 8 for row in matrix):
        raise ValueError("Expected eight test tasks and eight source codes")
    teachers = [correct(v["teachers"][f"vit_{i}"]["score"], N) for i in range(40, 48)]
    students = [row[i] for i, row in enumerate(matrix)]
    bounds = [
        agreement_bounds(t, s, N) for t, s in zip(teachers, students, strict=True)
    ]
    low, high = map(sum, zip(*bounds, strict=True))
    total = N * len(tasks)
    matched = sum(students)
    num = sum(
        sum(matrix[i][j] for i, j in enumerate(p)) >= matched
        for p in permutations(range(len(tasks)))
    )
    if (
        num / 40320 != v["assignment"]["exact_p"]
        or matched / total != v["assignment"]["matched"]
    ):
        raise ValueError("Assignment replay disagrees with the archive")
    aligned: dict[int, list[int]] = defaultdict(list)
    rows = []
    for i, row in enumerate(matrix):
        cells = []
        for j, count in enumerate(row):
            if i != j:
                overlap = sum(x == y for x, y in zip(tasks[i], tasks[j], strict=True))
                aligned[overlap].append(count)
            shade = round(100 * count / N)
            cells.append(rf"\scorecell{{{shade}}}{{{count / 10:.1f}}}")
        rows.append(
            f"{i + 1} & " + " & ".join(cells) + rf" & {teachers[i] / 10:.1f} \\"
        )
    off = [x for group in aligned.values() for x in group]
    direct = v["direct_kd"]
    return {
        "MatrixRows": "\n".join(rows),
        "SlotRows": "\n".join(
            rf"{k} & {len(vals)} & {mean(vals) / 10:.2f} \\"
            for k, vals in sorted(aligned.items())
        ),
        "StudentTotal": f"{matched:,}",
        "TeacherTotal": f"{sum(teachers):,}",
        "AgreeLow": f"{low:,}",
        "AgreeHigh": f"{high:,}",
        "Disagreements": f"{total - high:,}",
        "AgreementRange": rf"{100 * low / total:.2f}\%\text{{ to }}{100 * high / total:.2f}\%",
        "MeanTeacher": f"{100 * sum(teachers) / total:.2f}",
        "Matched": f"{100 * matched / total:.2f}",
        "WeakestMatch": f"{min(students) / 10:.1f}",
        "BestMismatch": f"{max(off) / 10:.1f}",
        "Cyclic": f"{100 * v['Task-Shuffled-ProbeCode']:.2f}",
        "Constant": f"{100 * v['Constant-Mean-ProbeCode']:.2f}",
        "WeightMean": f"{100 * v['Mean-ArchB-Weights']:.2f}",
        "SameArch": f"{100 * v['Yoneda-CoupledVJP-SameArch']:.2f}",
        "Window": f"{100 * v['Uncoupled-Window-Ablation']:.2f}",
        "WindowGain": f"{100 * (v['Uncoupled-Window-Ablation'] - matched / total):.2f}",
        "Direct": f"{100 * mean(run['direct']['100']['accuracy'] for run in direct):.2f}",
        "Emission": f"{mean(run['decode_ms'] for run in direct):.2f}",
    }


def companion_results(
    p: dict[str, Any],
    atlas: dict[str, Any],
    graft: dict[str, Any],
    edit: dict[str, Any],
) -> dict[str, str]:
    test = [w["accuracy"] for w in p["teachers"].values() if w["split"] == "test"]
    codes = ("Yoneda-CoupledVJP", "Task-Shuffled-ProbeCode", "Constant-Mean-ProbeCode")
    cap = atlas["metrics"]["capability"]
    audio = {
        r["arm"]: r
        for r in graft["results"]
        if r["source"] == "openai/whisper-small" and r["task"] == "speech_commands"
    }
    arms = edit["arms"]
    methods = {
        "AlphaEdit": "AlphaEdit",
        "Covariance cascade": "AlphaEdit-CascadeCov",
        "Every batch": "AlphaEdit-SpectralCascade",
        "Adaptive": "Yoneda-AdaptiveCascade",
    }
    edits = []
    for label, name in methods.items():
        last = arms[name]["curve"][-1]
        if last["edits"] != 3000:
            raise ValueError("Edit endpoints differ")
        edits.append(
            rf"{label} & {100 * last['early_retention']:.1f} & "
            rf"{last['harmonic_score']:.4f} & {last['anchor_ppl']:.2f} \\"
        )
    return {
        "RuleTeacher": f"{100 * mean(test):.2f}",
        "RuleBase": f"{100 * p['Base-Pythia-70M']:.2f}",
        "RuleRows": "\n".join(
            f"{rank} & " + rates([r[k] for k in codes]) + r" \\"
            for rank, r in p["ranks"].items()
        ),
        "Partial": f"{cap['partial_r2']:.3f}",
        "ExtraSSE": f"{-100 * cap['partial_r2']:.1f}",
        "Rho": f"{cap['rho']:.3f}",
        "SizeRho": f"{cap['size_rho']:.3f}",
        "AudioRows": "\n".join(
            f"{label} & {correct(audio[name]['r1'], 200)} & "
            rf"{correct(audio[name]['accuracy'], 200)} \\"
            for label, name in [
                ("Spectral", "Yoneda-SpectralGraft"),
                ("Ridge", "AnchorBridge-Ridge"),
                ("Permuted anchors", "Permuted-Anchor-Control"),
            ]
        ),
        "EditRows": "\n".join(edits),
        "Refreshes": str(arms["Yoneda-AdaptiveCascade"]["refresh_count"]),
    }


def render() -> str:
    decode, atlas, graft, edit = [read_summary(ROOT / p, h) for p, h in SOURCES.items()]
    values = vision(decode["vision"])
    values.update(companion_results(decode["pythia"], atlas, graft, edit))
    return "% Generated by evidence.py from hash-checked study summaries.\n" + "".join(
        rf"\newcommand{{\{key}}}{{{value}}}" + "\n" for key, value in values.items()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="fail if evidence.tex differs"
    )
    output = HERE / "evidence.tex"
    expected = render()
    if parser.parse_args().check:
        if output.read_text() != expected:
            raise SystemExit(
                "Stale evidence.tex. Run python evidence.py and review the diff."
            )
        print("Verified four source digests, 40,320 assignments and evidence.tex.")
    else:
        output.write_text(expected)
