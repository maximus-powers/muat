"""Reconstruct the confirmatory receivers on validation only."""

import json

from safetensors.torch import load_file

from analysis import selection, surface
from integrity import write
from protocol import ROOT, STATE, development
from stage2_scorer.evaluate_heldout import evaluate


def replay() -> None:
    selected = selection(surface())
    q, ratios = evaluate(development("val"), selected)
    records = {}
    for key, stem in zip(
        ("native", "prior", "small_base", "small_gate", "compact_base", "compact_gate"),
        (
            selected,
            "small_0_256_32",
            "small_5_0_0",
            "small_4_16384_64",
            "compact_5_0_0",
            "compact_4_16384_64",
        ),
        strict=True,
    ):
        expected = load_file(STATE / f"{stem}.safetensors")["validation"]
        delta = float((q[key] - expected).abs().max())
        flips = int((q[key].argmax(1) != expected.argmax(1)).sum())
        ratio = json.loads((ROOT / f"results/{stem}.json").read_text())["ratio"]
        if flips or delta > 1e-5 or abs(ratios[key] - ratio) > 1e-5:
            raise ValueError(key, delta, flips, ratios[key] - ratio)
        records[key] = {
            "max_probability_error": delta,
            "changed_answers": flips,
            "ratio": ratios[key],
        }
    print(records)
    write(ROOT / "results/validation_replay.json", records)


if __name__ == "__main__":
    replay()
