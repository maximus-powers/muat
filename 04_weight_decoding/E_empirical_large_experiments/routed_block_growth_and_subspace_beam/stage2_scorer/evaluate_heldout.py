"""One-shot scoring after explicit authorization and durable preflight."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from torch import Tensor

from circuits import replay
from collect import PINS, RECEIVERS, capture, disk, metal
from evaluate import load, metrics, prose_table, target
from panel import CLAIM, STATE, keys, oracle, prompt
from seal import BINDING, MANIFEST, PLAN, report, sha, verify, write


def paired(difference: Tensor) -> dict[str, float]:
    # Draw entire paired differences inside each stratum.
    if difference.shape != (256,) or not torch.isfinite(difference).all():
        raise ValueError("invalid panel")
    g = torch.Generator().manual_seed(int(PLAN["seed"]))
    idx = torch.randint(64, (int(PLAN["draws"]), 4, 64), generator=g)
    samples = difference.view(4, 64)[torch.arange(4)[:, None], idx].mean((1, 2))
    return {
        "estimate": float(difference.mean()),
        "lower": float(torch.quantile(samples, float(PLAN["alpha"]))),
    }


def claim_once(path: Path, identity: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        f.write(identity + "\n")
        f.flush()
        os.fsync(f.fileno())
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def preflight(expected: str) -> dict[str, Any]:
    if not expected or sha(BINDING) != expected:
        raise PermissionError("Binding digest required")
    cfg = verify()
    if sha(BINDING) != expected:
        raise PermissionError("Changed binding")
    if disk() < 28.5:
        raise OSError("Insufficient space for the largest checkpoint and reserve")
    return cfg


def matched_contrast(
    routed: Tensor, iso: Tensor, routed_ratio: float, iso_ratio: float
) -> dict[str, Any]:
    delta = paired(routed - iso)
    eligible = routed_ratio <= 1.005 and iso_ratio <= 1.005
    return {
        **delta,
        "both_admissible": eligible,
        "survives_matching": eligible and delta["lower"] > 0,
    }


def evaluate(expected: str) -> None:
    cfg = preflight(expected)
    claim_once(CLAIM, expected)
    ids = keys("heldout")
    texts = [prompt(key) for key in ids]
    answers = torch.tensor([oracle(key) for key in ids])
    words = json.loads((STATE / "lexicon.json").read_text())
    captured = {}
    for name in PINS:
        with metal(name):
            captured[name] = capture(name, texts, words)
    y = target([captured[n]["task"] for n in ("coder", "math", "instruct")], [256])
    result: dict[str, Any] = {
        "binding": expected,
        "manifest": sha(MANIFEST),
        "prose_diagnostics": {},
        "routed_minus_iso": {},
    }
    for name in RECEIVERS:
        d = captured[name]
        chosen = cfg["selected"][name]
        rows = {row["id"]: row for row in report(name)["rows"]}
        ratios = {key: row["anchor_ppl_ratio"] for key, row in rows.items()}
        result["prose_diagnostics"][name] = prose_table(
            load(f"prose_{name}"), load(f"{name}/{chosen[0]}")
        )
        values = []
        for key in chosen:
            f = load_file(str(STATE / name / (key + ".safetensors")))
            values.append(metrics(replay(d["task"], f), d["head"], y, answers))
        result[name] = {
            key: {
                "rank": rows[key]["rank"],
                "floats": rows[key]["floats"],
                "kl": float(kl.mean()),
                "accuracy": float(acc.mean()),
                "anchor_ratio": ratios[key],
                "paired_kl": kl.tolist(),
                "paired_correct": acc.tolist(),
            }
            for key, (kl, acc) in zip(chosen, values, strict=True)
        }
        routed, merged, beam, greedy, _, iso = values
        result["routed_minus_iso"][name] = matched_contrast(
            routed[1], iso[1], ratios[chosen[0]], ratios[chosen[-1]]
        )
        if name == "smol":
            a = paired(routed[1] - merged[1])
            b = paired(greedy[0] - beam[0])
            result["A"] = {**a, "passes": a["lower"] > 0 and ratios[chosen[0]] <= 1.005}
            result["B"] = {
                **b,
                "passes": b["lower"] > 0,
                "accuracy_delta": float((beam[1] - greedy[1]).mean()),
            }
    write(STATE / "stage2_results.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--authorize-single-use-binding", required=True)
    evaluate(parser.parse_args().authorize_single_use_binding)
