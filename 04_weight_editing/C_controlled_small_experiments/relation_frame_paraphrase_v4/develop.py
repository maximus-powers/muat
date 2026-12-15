"""Run only the 12 development edits. Do not import the mixed panel module."""

import json
import sys
from dataclasses import replace

import dev_panels
from experiment import (
    PREFIX,
    calibrate,
    check_invariance,
    fit,
    make_panels,
    token_check,
)
from frame_screen import screen
from runtime_v4 import HERE, OLD_GRID, RESULTS, prior, run_models, sha, write

DEV = RESULTS / "dev_4d_results.json"
CHECKS = RESULTS / "dev_4d_invariance_checks.json"


def sources() -> dict:
    return {
        file: sha(HERE / file)
        for file in (
            "develop.py",
            "runtime_v4.py",
            "experiment.py",
            "frame_screen.py",
            "dev_panels.py",
        )
    }


def main() -> dict:
    if (
        any(RESULTS.glob("eval_*"))
        or (RESULTS / "unseal_4d_start_receipt.json").exists()
    ):
        raise RuntimeError("Development closed")
    report = screen()
    print(report, flush=True)
    sys.modules["panels"] = dev_panels
    code = sources()
    checks = {"study_version": "0.5.2", "screen": report, "models": {}}
    dev = {"study_version": "0.5.2", "development_code": code, "models": {}}
    historical = json.loads(OLD_GRID.read_text())["models"]

    def run(lm, repo, spec, cfg):
        from edits import ppl

        reference = historical[repo]["arms"]["early_opt"]
        rows = dev_panels.associations(True)
        panels = make_panels(
            lm, rows, cfg, dev_panels.anchors(True), prior.DEV_UNEDITED_CONTROLS
        )
        base = panels[PREFIX]
        assert (len(rows), len(base.paras), len(base.anchors), len(base.controls)) == (
            12,
            24,
            32,
            16,
        )
        items = [
            token_check(lm, row, cfg["prefixes"], label)
            for row, label in zip(rows, reference["labels"], strict=True)
        ]
        placeholders = [
            token_check(
                lm,
                replace(rows[0], subject=name),
                cfg["prefixes"],
                reference["labels"][0],
            )
            for name in ("Sample Entity", "Example Multi Word", "Generic Test Object")
        ]
        check = check_invariance(panels, spec)
        checks["models"][repo] = {**check, "items": items, "placeholders": placeholders}
        print(repo, check, flush=True)
        metrics = calibrate(lm, spec, base.keys)
        arms = fit(panels, spec, metrics, check, 124)
        control = arms[PREFIX]
        assert (
            sum(control["causal"]),
            control["para_count"],
            control["controls"]["preserved"],
            control["cross"]["count"],
        ) == (12, 15 if len(lm.layers) == 6 else 12, 16, 0)
        # The attribution API returns tuples, stored as arrays in the reference.
        replay = json.loads(json.dumps(control, allow_nan=False))
        different = [key for key in reference if replay[key] != reference[key]]
        assert not different, different
        dev["models"][repo] = {
            "arms": arms,
            "base_loss": base.base_loss,
            "base_ppl": ppl(base.base_loss),
            "matches_4c_early_opt": True,
        }

    run_models(run)
    assert code == sources()
    write(CHECKS, checks)
    write(DEV, dev)
    return checks


if __name__ == "__main__":
    main()
