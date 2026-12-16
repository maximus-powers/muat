"""Reproduce validation or build content commitments from development vectors."""

import argparse
import platform
from pathlib import Path

import numpy
import torch
import weight_decoding  # type: ignore[import-untyped]
from weight_decoding import stability

from analysis import report, summarize
from measure import load, measure
from model import CHECKPOINT, fingerprint
from protocol import (
    ALPHA,
    BINDING,
    DRAWS,
    LOCK,
    QUERIES,
    RESULTS,
    ROOT,
    SCORER,
    SEED,
    Row,
    digest,
    encode,
    read,
    roster,
)
from score_frozen import DEV_FILES, STAGE_FILES, binding, checksums

VECTORS = RESULTS / "validation_vectors.json"


def runtime() -> Row:
    return {
        "python": platform.python_version(),
        "machine": platform.machine(),
        "torch": str(torch.__version__),
        "numpy": numpy.__version__,
        "weight_decoding": weight_decoding.__version__,
        "stability_sha256": digest(Path(stability.__file__)),
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "interop": torch.get_num_interop_threads(),
    }


def freeze() -> None:
    net, trace = load()
    summary = summarize(read(VECTORS))
    manifest = {
        "stage": 1,
        "fit_teachers": 64,
        "validation_teachers": 16,
        "fit_loss_every_100": trace,
        "generator_sha256": fingerprint(net),
        "checkpoint_sha256": digest(CHECKPOINT),
        "runtime": runtime(),
        "selection": summary["selection"],
        "validation_sha256": digest(VECTORS),
        "scoring": {
            "teachers": {"seen": 16, "unseen": 16},
            "queries_per_teacher": QUERIES,
            "bootstrap_draws": DRAWS,
            "seed": SEED,
            "one_sided_alpha_per_contrast": ALPHA,
            "unit": "teacher stratified by combination familiarity",
            "A": "selected minus raw MSE, median polish strictly below 50 ms",
            "B": "selected minus mean-response generator with identical polish MSE",
            "criterion": "nearest-rank upper bound strictly below zero",
            "retries": 0,
        },
    }
    for name, obj in [
        ("validation_summary.json", summary),
        ("dev_freeze_manifest.json", manifest),
    ]:
        (RESULTS / name).write_text(encode(obj))
    (RESULTS / "validation.md").write_text(report(summary))
    (ROOT / "SHA256SUMS").write_text(checksums(ROOT, DEV_FILES))
    BINDING.write_text(encode(binding()))
    (SCORER / "SHA256SUMS_STAGE2").write_text(checksums(SCORER, STAGE_FILES))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["validate", "freeze"])
    args = parser.parse_args()
    if LOCK.exists() or any(RESULTS.glob("heldout_*")):
        raise RuntimeError("Development closed")
    if args.action == "validate":
        generator, _ = load()
        rows = [measure(generator, *case) for case in roster(False)]
        if VECTORS.exists():
            previous = read(VECTORS)
            for row, old in zip(rows, previous, strict=True):
                for arm, values in row["arms"].items():
                    for key in ("mse", "kl", "gate"):
                        if values[key] != old["arms"][arm][key]:
                            raise ValueError("Validation differs")
            print(
                "Reproduced all validation losses and gate histories. Timings retained."
            )
        else:
            VECTORS.write_text(encode(rows))
    else:
        freeze()
