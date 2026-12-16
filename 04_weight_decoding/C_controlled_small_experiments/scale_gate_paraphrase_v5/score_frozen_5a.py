"""Single-use post-approval scoring. Import no evaluation panels at startup."""

import argparse
import ast
import json
import runpy

from design import (
    CACHE,
    COMPARISONS,
    MANIFEST,
    MODELS,
    OLD,
    PREFIXES,
    PRIOR,
    RECEIPT,
    RESULTS,
    ROOT,
    save,
    sha,
)
from freeze_5a import authorize, check_prior, verify
from inference import SIZES, compare, scorecard


def require_receipt(expected):
    if json.loads(RECEIPT.read_text())["manifest_sha256"] != expected:
        raise ValueError("Start receipt does not match approval")
    return verify(MANIFEST, expected)


def approved_inputs(expected):
    """Only reach these files after durable exclusive receipt creation."""
    from runtime import prior

    require_receipt(expected)
    freeze = PRIOR / "results/dev_4c_freeze_manifest.json"
    check_prior(freeze)
    path = OLD / "panels.py"
    if (
        sha(path)
        != json.loads(freeze.read_text())["historical_inputs"][
            str(path.relative_to(ROOT))
        ]
    ):
        raise ValueError("Historical panel source changed")
    panel = runpy.run_path(str(path))
    controls_path = PRIOR / "evaluation.py"
    check_prior(controls_path)
    # Read the one constant without running the historical scoring entry point.
    (names,) = [
        ast.literal_eval(node.value)
        for node in ast.parse(controls_path.read_text()).body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id == "EVAL_UNEDITED_CONTROLS"
            for t in node.targets
        )
    ]
    rows, english = panel["associations"](False), panel["anchors"](False)
    if (len(rows), len(english), len(names)) != (56, 64, 32) or len(
        {r.subject for r in rows}
    ) != 56:
        raise ValueError("Wrong evaluation panel")
    return rows, english, names, prior.control_prompts(names)


def reference(cfg, size, expected):
    frozen = require_receipt(expected)
    name = cfg["baseline"].split("/")[-1]
    path = PRIOR / f"results/eval_{name}_{size}.json"
    check_prior(path)
    data = json.loads(path.read_text())
    if (
        data["repo"] != cfg["baseline"]
        or data["size"] != size
        or data["manifest_sha256"] != frozen["prior_freeze_sha256"]
    ):
        raise ValueError("Unmatched 4C reference")
    return data


def align(arms, base_loss, baseline, size):
    from math import exp

    def ppl(loss):
        return exp(sum(loss["nll"]) / sum(loss["tokens"]))

    if base_loss["tokens"] != baseline["base_loss"]["tokens"]:
        raise ValueError("Mismatched anchor windows")
    small = {key: baseline["arms"][key + "_opt"] for key in ("early", "late")}
    cards = {}
    for name, pair, loss in (
        ("large", arms, base_loss),
        ("small", small, baseline["base_loss"]),
    ):
        if pair["early"]["para_base"] != pair["late"]["para_base"]:
            raise ValueError("Inconsistent Base predictions")
        cards[name] = {
            key: scorecard(row, ppl(loss), size) for key, row in pair.items()
        }
    return {
        "scorecards": cards,
        "within_scale": compare(arms["early"], arms["late"]),
        "cross_scale": {
            key: compare(arms[key], small[key]) for key in ("early", "late")
        },
    }


def fit_arm(panel, cov, dev_keys, cfg, choice, route):
    from covariance import calibrations
    from measure import score
    from routing import SubjectPanel, targets

    from replay import cached_prefix
    from runtime import prior

    if not isinstance(panel, SubjectPanel) or not choice["feasible"]:
        raise ValueError("Require frozen feasible route")
    metrics = calibrations({i: cov[i] for i in route}, dev_keys, cfg, choice["lambda"])
    if any(v[1] != choice["ridge"][str(i)] for i, v in metrics.items()):
        raise ValueError("Development ridge calibration changed")
    with cached_prefix(panel, route[0]):
        target = targets(panel, route[0], prior.BOUNDED, choice["rho"])
        return score(panel, metrics, target)


def evaluate(expected):
    from hill_protocol import windows
    from routing import SubjectPanel

    import dev_inputs
    import runtime
    from replay import moments

    frozen = require_receipt(expected)
    rows, english, names, controls = approved_inputs(expected)
    active = {k: v for k, v in frozen["selected"].items() if v["feasible"]}

    def run(repo, lm, small, large, info):
        require_receipt(expected)
        cfg = frozen["models"][repo]
        if any(info[k] != cfg[k] for k in info):
            raise ValueError("Checkpoint or development tokenizer mismatch")
        audit = runtime.token_audit(small, large, rows, english, controls, windows())
        choices = {k: v for k, v in active.items() if COMPARISONS[k]["repo"] == repo}
        layers = sorted(
            {i for choice in choices.values() for i in choice["early"] + choice["late"]}
        )
        cov, _ = moments(lm, layers)
        keys = lm.observe([r.prompts()[0] for r in dev_inputs.associations(True)])[0]
        offset = 0
        for size in SIZES:
            batch = rows[offset : offset + size]
            offset += size
            panel = SubjectPanel(lm, batch, {"prefixes": PREFIXES}, english, names)
            baseline = reference(cfg, size, expected)
            if baseline["arms"]["early_opt"]["labels"] != panel.labels.tolist():
                raise ValueError("4C target order mismatch")
            for key, choice in choices.items():
                arms = {
                    side: fit_arm(panel, cov, keys, cfg, choice, choice[side])
                    for side in ("early", "late")
                }
                summary = align(arms, panel.base_loss, baseline, size)
                require_receipt(expected)
                save(
                    RESULTS / f"eval_{key}_{size}.json",
                    {
                        "manifest_sha256": expected,
                        "repo": repo,
                        "comparison": key,
                        "size": size,
                        "primary": size == 32,
                        "tokenizer": audit,
                        "offset": offset - size,
                        "base_loss": panel.base_loss,
                        "arms": arms,
                        **summary,
                    },
                )

    runtime.run_models(
        run,
        [
            repo
            for repo in MODELS
            if any(COMPARISONS[k]["repo"] == repo for k in active)
        ],
    )
    if CACHE.exists():
        raise RuntimeError("Unexpected weight cache")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unseal-confirmed", action="store_true", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    args = parser.parse_args()
    from runtime import initialize, lock

    with lock("wave5a.lock"):
        if CACHE.exists():
            raise RuntimeError("Unexpected weight cache")
        initialize()
        authorize(args.unseal_confirmed, args.manifest_sha256)
        evaluate(args.manifest_sha256)


if __name__ == "__main__":
    main()
