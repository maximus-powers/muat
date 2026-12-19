"""Only imported by the scorer after validation and exclusive receipt creation."""

import json

from checkpoints import run_models
from contexts import Panel
from covariance import calibrations, moments
from freeze import MANIFEST, RECEIPT, verify
from measure import paraphrases, score
from panels import anchors, associations
from protocol_v3 import ARMS, PRIOR, RESULTS, sha, write
from routing import SubjectPanel, targets
from stats_v3 import contrasts

EVAL_UNEDITED_CONTROLS = (
    "Prague",
    "Zurich",
    "Munich",
    "Hamburg",
    "Tokyo",
    "Beijing",
    "Reykjavik",
    "Budapest",
    "Melbourne",
    "Sydney",
    "Toronto",
    "Ottawa",
    "Montreal",
    "Lagos",
    "Accra",
    "Tunis",
    "Seoul",
    "Taipei",
    "Manila",
    "Kolkata",
    "Mumbai",
    "Karachi",
    "Bogota",
    "Quito",
    "Caracas",
    "Havana",
    "Brussels",
    "Rotterdam",
    "Istanbul",
    "Ankara",
    "Riyadh",
    "Muscat",
)


def hit_counts(panel, predictions):
    return [
        int(predictions[2 * i] == label) + int(predictions[2 * i + 1] == label)
        for i, label in enumerate(panel.labels.tolist())
    ]


def reference(panel, group, metrics, cfg, settings, base_hits):
    """Use recorded Combined. Recover raw hits only if a Base hit could be lost."""
    (row,) = group
    if row["base_misses"] != panel.missed.tolist():
        raise ValueError("Reference panel mismatch")
    items = dict(row["items"])
    if any(base_hits):
        panel.subject, _ = Panel.optimize(
            panel, cfg["LateRoute"][0], settings["subject_optimization"]
        )
        replacement = panel.fit_subject(
            tuple(range(len(base_hits))), {i: metrics[i] for i in cfg["LateRoute"]}
        )
        with panel.apply(replacement, True):
            replay = paraphrases(panel)
        if replay["paraphrase"] != items["paraphrase"]:
            raise ValueError("Reference replay disagrees with frozen flip counts")
        items["hit_counts"] = hit_counts(panel, replay["para_top1"])
    return items


def evaluate(frozen: dict, digest: str) -> None:
    if (
        json.loads(RECEIPT.read_text())["manifest_sha256"] != digest
        or verify(MANIFEST, digest) != frozen
    ):
        raise ValueError("Invalid receipt or freeze")

    def run(lm, repo, spec, settings):
        verify(MANIFEST, digest)
        cfg = frozen["models"][repo]
        layers = sorted(set(cfg["EarlyMidRoute"] + cfg["LateRoute"]))
        cov, count = moments(lm, layers)
        assert count == 11520
        dev = [row.prompts()[0] for row in associations(True)]
        keys = lm.observe(dev)[0]
        metrics = calibrations(cov, keys, spec["editing"]["fixed"], cfg["lambda"])
        assert all(ridge == cfg["ridge"][str(i)] for i, (_, ridge) in metrics.items())
        name = repo.split("/")[1]
        prior = json.loads((PRIOR / f"{name}.json").read_text())
        if prior["repo"] != repo or prior["freeze_sha256"] != sha(
            PRIOR / "frozen_track4b_manifest.json"
        ):
            raise ValueError("External reference mismatch")
        rows, english = associations(False), anchors(False)
        assert (len(rows), len(english), len(EVAL_UNEDITED_CONTROLS)) == (56, 64, 32)
        start = 0
        for size, denominator in ((8, 56), (16, 224), (32, 896)):
            panel = SubjectPanel(
                lm,
                rows[start : start + size],
                settings,
                english,
                EVAL_UNEDITED_CONTROLS,
            )
            start += size
            base_hits = hit_counts(panel, panel.para_base.tolist())
            group = [
                r
                for r in prior["edits"]
                if r["size"] == size and r["arm"] == frozen["external_reference"]
            ]
            arms = {
                "combined_050": reference(
                    panel, group, metrics, cfg, settings, base_hits
                )
            }
            for key, (route, solver) in ARMS.items():
                blocks = cfg[route]
                target = targets(panel, blocks[0], solver, cfg["rho"])
                arm = score(panel, {i: metrics[i] for i in blocks}, target)
                assert arm["cross"]["n"] == denominator and arm["controls"]["n"] == 32
                arm["hit_counts"] = hit_counts(panel, arm["para_top1"])
                arms[key] = arm
            verify(MANIFEST, digest)
            write(
                RESULTS / f"eval_{name}_{size}.json",
                {
                    "repo": repo,
                    "size": size,
                    "primary": size == 32,
                    "manifest_sha256": digest,
                    "base_loss": panel.base_loss,
                    "base_hit_counts": base_hits,
                    "arms": arms,
                    "contrasts": contrasts(arms, size, base_hits),
                },
            )

    run_models(run)
