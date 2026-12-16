"""Bind portable observations, source, mount hashes and the single-use referee."""

import hashlib

from runtime import library_hashes, packages
from score_frozen import (
    BINDING,
    MANIFEST,
    RESULTS,
    ROOT,
    STAGE,
    binding,
    digest,
    dump,
    load,
    require,
    statistics,
    sums,
    verify,
)
from statistics_panel import report


def freeze() -> None:
    proof = load(RESULTS / "durability.json")
    events = proof["events"]
    require(
        len({e["input_id"] for e in events}) == 4
        and events[1]["sha256"] == hashlib.sha256(proof["nonce"].encode()).hexdigest()
        and events[3]["sha256"] == "absent",
        "durability failure",
    )
    summary = statistics(load(RESULTS / "validation_paired_vectors.json"), False)
    (RESULTS / "validation_summary.json").write_text(dump(summary))
    (RESULTS / "validation_report.md").write_text(
        report(summary, "Development validation")
    )
    files = [
        *ROOT.glob("*.py"),
        ROOT / "README.md",
        ROOT / "mypy.ini",
        ROOT / "checkpoints.json",
        *(
            RESULTS / name
            for name in (
                "calibration.json",
                "durability.json",
                "pilot.json",
                "snapshots.json",
                "validation_paired_vectors.json",
                "validation_summary.json",
                "validation_report.md",
            )
        ),
    ]
    scorer = list(STAGE.glob("*.py"))
    manifest = {
        "files": {str(p.relative_to(ROOT)): digest(p) for p in files + scorer},
        "packages": library_hashes(packages()),
        "runtime": {
            "python": "3.12",
            "torch": "2.8.0",
            "transformers": "4.57.6",
            "modal": "1.7.0",
            "gpu": "L40S",
        },
        "fit": 120,
        "validation": 40,
        "heldout": 0,
        "thresholds": {
            "r2_log2_min": 0.8,
            "gauge_max": 0,
            "relative_distance_strict_max": 0.05,
            "recall_min": 1,
            "seconds_max": 3,
        },
    }
    MANIFEST.write_text(dump(manifest))
    (ROOT / "SHA256SUMS").write_text(sums(files + [MANIFEST], ROOT))
    BINDING.write_text(dump(binding()))
    (STAGE / "SHA256SUMS_STAGE2").write_text(sums(scorer + [BINDING], STAGE))
    verify()


if __name__ == "__main__":
    freeze()
