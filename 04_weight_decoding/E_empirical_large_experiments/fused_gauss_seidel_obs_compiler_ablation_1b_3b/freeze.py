"""Build deterministic bindings from open results and the actual import closure."""

from __future__ import annotations

from pathlib import Path

from analysis import report
from runtime import CONFIG, HERE, KEY, ROOT, canonical, digest, read
from score_frozen import BIND, MANIFEST, RESULTS, verify
from worker import package_files


def hashes(paths: list[Path]) -> dict[str, str]:
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def freeze() -> None:
    validation = read(RESULTS / "validation.json")
    summary = report(validation["arms"], validation, sealed=False)
    (RESULTS / "summary.json").write_text(canonical(summary))
    development = [
        HERE / p
        for p in (
            "analysis.py",
            "cloud.py",
            "experiment.py",
            "freeze.py",
            "panel.py",
            "receiver.py",
            "readback.py",
            "runtime.py",
            "teachers.py",
            "teachers.json",
            "mypy.ini",
        )
    ]
    development.extend(
        [
            CONFIG,
            RESULTS / "readback.json",
            RESULTS / "validation.json",
            RESULTS / "summary.json",
        ]
    )
    packages = package_files()
    manifest = {
        "sources": hashes(development),
        "compiler": packages[
            "04_weight_decoding/weight-decoding/src/weight_decoding/fused_gauss_seidel_obs_compiler.py"
        ],
        "updates": validation["artifacts"],
        "models": read(CONFIG)["models"],
        "split": read(HERE / "teachers.json")["split"],
        "stage": 1,
    }
    MANIFEST.write_text(canonical(manifest))
    scorer = [
        HERE / p
        for p in (
            "stage2_scorer/evaluate_heldout.py",
            "score_frozen.py",
            "reservation.py",
            "worker.py",
        )
    ]
    BIND.write_text(
        canonical(
            {
                "key": KEY,
                "scorer": hashes(scorer),
                "packages": packages,
                "manifest": digest(MANIFEST),
            }
        )
    )
    verify()
    print(digest(MANIFEST), digest(BIND))


if __name__ == "__main__":
    freeze()
