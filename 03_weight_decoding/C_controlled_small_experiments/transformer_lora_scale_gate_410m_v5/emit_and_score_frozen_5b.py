"""Post-approval only. Commit emissions and the start receipt between stages."""

import argparse
import subprocess

from design import FREEZE, OUT, ROOT, configure, read, sha, write
from hardware import load_model, session
from seal import verify

START = OUT / "unseal_5b_emit_start.json"
RECEIPT = OUT / "emissions_5b_manifest.json"
SCORE = OUT / "unseal_5b_score_start.json"
RESULT = OUT / "results_5b.json"


def committed(*paths):
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    for path in paths:
        blob = subprocess.check_output(
            ["git", "show", f"{commit}:{path.relative_to(ROOT)}"], cwd=ROOT
        )
        if blob != path.read_bytes():
            raise ValueError(f"Uncommitted input {path.name}")
    return commit


def execute(mode, model, files, backend):
    frozen = verify()
    if files != frozen["files"]:
        raise ValueError("Model or tokenizer changed")
    seal = sha(FREEZE)
    if mode == "emit":
        commit = committed(FREEZE)
        if any(p.exists() for p in (RECEIPT, SCORE, RESULT)):
            raise FileExistsError("Stage already opened")
        start = write(START, {"freeze_sha256": seal, "freeze_commit": commit})
        rows = backend.emit(model, frozen)
        if frozen != verify() or sha(FREEZE) != seal or sha(START) != start:
            raise ValueError("Inputs changed during emission")
        write(
            RECEIPT,
            {
                "freeze_sha256": seal,
                "start_sha256": start,
                "rows": rows,
                "held_out_answers_opened": False,
            },
        )
        return
    if mode != "score":
        raise ValueError("Unknown stage")
    if RESULT.exists() or SCORE.exists():
        raise FileExistsError("Score already opened")
    commit = committed(FREEZE, START, RECEIPT)
    receipt = read(RECEIPT)
    if (
        receipt["freeze_sha256"] != seal
        or read(START)["freeze_sha256"] != seal
        or receipt["start_sha256"] != sha(START)
        or receipt["held_out_answers_opened"] is not False
    ):
        raise ValueError("Broken emission chain")
    restored = backend.materialize(model, frozen, receipt["rows"])
    if (
        frozen != verify()
        or receipt != read(RECEIPT)
        or commit != committed(FREEZE, START, RECEIPT)
    ):
        raise ValueError("Inputs changed before scoring")
    start = write(
        SCORE,
        {
            "freeze_sha256": seal,
            "emissions_sha256": sha(RECEIPT),
            "emission_commit": commit,
        },
    )
    result = backend.score(model, restored)
    write(
        RESULT,
        dict(
            **result,
            score_start_sha256=start,
            emission_commit=commit,
            emissions_sha256=sha(RECEIPT),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--emit-only", action="store_true")
    modes.add_argument("--score-committed-emissions", action="store_true")
    args = parser.parse_args()
    configure()
    with session():
        import torch
        import transformers

        import paired_evaluation

        frozen = verify()
        if (str(torch.__version__), transformers.__version__) != (
            frozen["torch"],
            frozen["transformers"],
        ):
            raise ValueError("Runtime version mismatch")
        model, _, files = load_model()
        execute("emit" if args.emit_only else "score", model, files, paired_evaluation)


if __name__ == "__main__":
    main()
