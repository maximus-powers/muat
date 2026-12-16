"""Read-only, dependency-free verification and replay."""

import argparse
import json
import re
from pathlib import Path
from protocol import ROOT, Row, digest, dump, inference, report, summarize, validation

SCORER = ROOT / "stage2_scorer"
RESULTS = ROOT / "results"
MANIFEST = RESULTS / "dev_freeze_manifest.json"
BINDING = SCORER / "scorer_binding.json"
LOCK = Path(
    "/Users/max/muat/.local_agent_state/refinement_state/unseal_claims/active_boundary_probes_and_gauge_canonicalization.lock"
)
DEV = (
    "README.md",
    "evaluate.py",
    "experiment.py",
    "protocol.py",
    "pytest.ini",
    "score_frozen.py",
    "test_study.py",
    "results/dev_freeze_manifest.json",
    "results/validation.md",
    "results/validation_paired_vectors.json",
    "results/validation_summary.json",
)
STAGE = (
    "README.md",
    "__init__.py",
    "evaluate_heldout.py",
    "scorer_binding.json",
    "test_stage2_preflight.py",
)
OUTPUTS = (
    "heldout_paired_vectors.json",
    "heldout_summary.json",
    "heldout_report.md",
    "heldout_receipt.json",
)


def sums(base: Path, names: tuple[str, ...]) -> str:
    return "".join(f"{digest(base / name)}  {name}\n" for name in sorted(names))


def binding() -> Row:
    return dict(
        manifest_sha256=digest(MANIFEST),
        development_sums_sha256=digest(ROOT / "SHA256SUMS"),
        scorer_sha256=digest(SCORER / "evaluate_heldout.py"),
        support_sha256={
            name: digest(SCORER / name)
            for name in STAGE
            if name not in ("scorer_binding.json", "evaluate_heldout.py")
        },
        lock=str(LOCK),
        retries=0,
        minimum_free_bytes=16_106_127_360,
        runtime=json.loads(MANIFEST.read_text())["runtime"],
        outputs=OUTPUTS,
    )


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def verify() -> Row:
    for base, names, filename in (
        (ROOT, DEV, "SHA256SUMS"),
        (SCORER, STAGE, "SHA256SUMS_STAGE2"),
    ):
        require((base / filename).read_text() == sums(base, names), filename)
    require(BINDING.read_text() == dump(binding()), "binding mismatch")
    manifest: Row = json.loads(MANIFEST.read_text())
    rows = json.loads((RESULTS / "validation_paired_vectors.json").read_text())
    summary, expected = validation(rows, manifest["runtime"], manifest["panels"])
    require(MANIFEST.read_text() == dump(expected), "invalid freeze")
    require(
        (RESULTS / "validation_summary.json").read_text() == dump(summary),
        "validation summary",
    )
    require(
        (RESULTS / "validation.md").read_text()
        == report(summary, "Stage 1 validation"),
        "validation report",
    )
    return manifest


def authorization(ref: str) -> None:
    require(
        bool(re.fullmatch(r"human:[A-Za-z0-9][A-Za-z0-9._-]{2,127}", ref)),
        "expected human authorization reference",
    )


def artifacts(rows: list[Row], chosen: str, ref: str) -> dict[str, str]:
    authorization(ref)
    matrix = summarize(rows, tuple(range(32)))
    summary = dict(
        count=32, chosen=chosen, matrix=matrix, contrasts=inference(rows, chosen)
    )
    return {
        OUTPUTS[0]: dump(rows),
        OUTPUTS[1]: dump(summary),
        OUTPUTS[2]: report(summary, "Stage 2 paired evaluation"),
    }


def receipt(ref: str, files: dict[str, str]) -> str:
    import hashlib

    return dump(
        dict(
            human_authorization=ref,
            binding_sha256=digest(BINDING),
            manifest_sha256=digest(MANIFEST),
            scorer_sha256=digest(SCORER / "evaluate_heldout.py"),
            claim=str(LOCK),
            retries=0,
            sha256={
                k: hashlib.sha256(v.encode()).hexdigest() for k, v in files.items()
            },
        )
    )


def replay(manifest: Row) -> None:
    ref = json.loads((RESULTS / OUTPUTS[3]).read_text())["human_authorization"]
    files = artifacts(
        json.loads((RESULTS / OUTPUTS[0]).read_text()), manifest["chosen"], ref
    )
    files[OUTPUTS[3]] = receipt(ref, files)
    for name, content in files.items():
        require(
            (RESULTS / name).read_bytes() == content.encode(),
            f"replay mismatch for {name}",
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["replay"], nargs="?")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    manifest = verify()
    print("Stage 1 freeze and scorer verified.")
    if args.mode:
        require(args.verify, "replay requires --verify")
        replay(manifest)
        print("Paired vectors, summary, receipt and report verified.")
    elif not any((RESULTS / name).exists() for name in OUTPUTS) and not LOCK.exists():
        print("Stage 2 remains sealed.")
    else:
        print("Claim or output present. Use replay --verify for complete outputs.")


if __name__ == "__main__":
    main()
