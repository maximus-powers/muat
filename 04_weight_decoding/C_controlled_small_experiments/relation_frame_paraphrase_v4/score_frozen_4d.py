"""Single-use entry point. Evaluation inputs are accessible only after authorization."""

import argparse
import json
import subprocess

from experiment import (
    ARMS,
    DIVERSE,
    PREFIX,
    calibrate,
    check_invariance,
    fit,
    make_panels,
)
from freeze_v4 import DRAWS, MANIFEST, RECEIPT, SEED, SIZES, authorize, verify
from runtime_v4 import HISTORY, PRIOR, RESULTS, ROOT, prior, run_models, write


def paired(left: dict, right: dict, base_hits: list[int], size: int) -> dict:
    from stats_v3 import compare

    if (
        size not in SIZES
        or len(base_hits) != size
        or any(
            len(row["tokens"]) != 64 or len(row["causal"]) != size
            for row in (left, right)
        )
    ):
        raise ValueError("Expected one complete batch and 64 anchors")
    return compare([left, right], [1, -1], base_hits, seed=SEED + size, draws=DRAWS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--unseal-confirmed", action="store_true", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    args = parser.parse_args()
    digest = args.manifest_sha256
    frozen = authorize(args.unseal_confirmed, digest)

    def guard():
        if (
            json.loads(RECEIPT.read_text())["manifest_sha256"] != digest
            or verify(MANIFEST, digest) != frozen
        ):
            raise ValueError("Invalid receipt or changed freeze")

    def historical(path):
        guard()
        return subprocess.check_output(
            ["git", "show", f"{HISTORY}:{path.relative_to(ROOT)}"], cwd=ROOT
        )

    for path in (prior.OLD / "panels.py", PRIOR / "evaluation.py"):
        if historical(path) != path.read_bytes():
            raise ValueError("Panel definitions differ from pinned history")

    def run(lm, repo, spec, cfg):
        guard()
        from edits import ppl
        from evaluation import EVAL_UNEDITED_CONTROLS, hit_counts
        from panels import anchors, associations

        assert spec["EarlyMidRoute"] == frozen["models"][repo]["EarlyMidRoute"]
        keys = lm.observe([r.prompts()[0] for r in associations(True)])[0]
        metrics = calibrate(lm, spec, keys)
        rows, english = associations(False), anchors(False)
        assert (len(rows), len(english), len(EVAL_UNEDITED_CONTROLS)) == (56, 64, 32)
        start = 0
        for size, denominator in SIZES.items():
            guard()
            panels = make_panels(
                lm, rows[start : start + size], cfg, english, EVAL_UNEDITED_CONTROLS
            )
            start += size
            base = panels[PREFIX]
            base_hits = hit_counts(base, base.para_base.tolist())
            check = check_invariance(panels, spec)
            arms = fit(panels, spec, metrics, check, denominator)
            for row in arms.values():
                assert (
                    row["controls"]["n"] == 32
                    and len(row["relative_steps"]) == size + 1
                )
                row["hit_counts"] = hit_counts(base, row["para_top1"])
            filename = f"eval_{repo.split('/')[1]}_{size}.json"
            old = json.loads(historical(PRIOR / "results" / filename))
            external = old["arms"]["early_opt"]
            if (
                old["repo"] != repo
                or old["size"] != size
                or old["base_hit_counts"] != base_hits
                or old["base_loss"] != base.base_loss
                or any(
                    external[k] != arms[PREFIX][k]
                    for k in ("labels", "base_top1", "para_base")
                )
            ):
                raise ValueError("Historical pairing mismatch")
            contrasts = {
                "diverse_minus_prefix": paired(
                    arms[DIVERSE], arms[PREFIX], base_hits, size
                )
            }
            for key in ARMS:
                contrasts[f"{key}_minus_4c_early_opt"] = paired(
                    arms[key], external, base_hits, size
                )
            guard()
            write(
                RESULTS / filename,
                {
                    "repo": repo,
                    "size": size,
                    "primary": size == 32,
                    "manifest_sha256": digest,
                    "base_loss": base.base_loss,
                    "base_ppl": ppl(base.base_loss),
                    "base_hit_counts": base_hits,
                    "invariance": check,
                    "arms": arms,
                    "contrasts": contrasts,
                    "historical_commit": HISTORY,
                    "early_opt": external,
                },
            )

    run_models(run)


if __name__ == "__main__":
    main()
