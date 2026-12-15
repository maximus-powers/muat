"""Bind the executable protocol to the complete development record."""

import json
from statistics import mean

from protocol import (
    CAPS,
    DESIGN,
    GRID,
    KINDS,
    OUT,
    PENALTY,
    REVISION,
    ROOT,
    SIGNALS,
    historical,
    read,
    relative,
    sha,
    sources,
    write,
)

FREEZE = OUT / "dev_3bv4_freeze_manifest.json"
CHECKS = OUT / "dev_3bv4_jvp_verification.json"
INPUTS = OUT / "development_inputs.json"


def check_pair(linear, refined, budget):
    """Audit the logged path before permitting an emission."""
    for key in ("raw_weights", "raw_kl", "base_kl", "cap", "active", "tail_mass"):
        if linear[key] != refined[key]:
            raise ValueError("Unmatched ridge starts")
    start = linear["raw_weights"]
    active = linear["active"]
    tail = [i for i in range(16) if i not in active]
    if (
        len(active) != min(4, sum(x > 0 for x in start))
        or len(set(active)) != len(active)
        or any(start[i] <= 0 or start[i] < start[j] for i in active for j in tail)
        or abs(sum(start[j] for j in tail) - linear["tail_mass"]) > 1e-12
        or any(start[j] != refined["refined_weights"][j] for j in tail)
        or linear["refined_weights"] != start
        or linear["refined_kl"] != linear["raw_kl"]
    ):
        raise ValueError("Changed fixed coordinates or linear solution")
    for r, limit in ((linear, 1), (refined, 1 + budget)):
        improved = r["refined_kl"] < r["raw_kl"] - 1e-12
        prefix = "refined" if improved else "raw"
        take = r[prefix + "_kl"] < r["base_kl"] - 1e-12
        if (
            not 1 <= r["forwards"] <= limit
            or r["seconds"] < 0
            or r["improved"] != improved
            or r["abstained"] == take
            or r["weights"] != (r[prefix + "_weights"] if take else [0.0] * 16)
            or r["probe_kl"] != (r[prefix + "_kl"] if take else r["base_kl"])
        ):
            raise ValueError("Invalid safeguard or forward count")
        for key, mass in (
            ("weights", "gated_mass"),
            ("raw_weights", "raw_mass"),
            ("refined_weights", "refined_mass"),
        ):
            w = r[key]
            if (
                len(w) != 16
                or min(w) < 0
                or sum(w) > r["cap"] + 1e-12
                or abs(sum(w) - r[mass]) > 1e-12
            ):
                raise ValueError("Invalid mass")


def audit(arms, signals, params, name):
    if len(arms) != len(signals) * 8:
        raise ValueError("Missing candidates")
    for signal in signals:
        for kind in KINDS:
            for cap in CAPS:
                prefix = f"{signal}/{kind}/{cap}/"
                pair = [arms[prefix + method] for method in ("Linear", "Top4Refined")]
                if any(r["penalty"] != PENALTY[name] or r["cap"] != cap for r in pair):
                    raise ValueError("Changed ridge design")
                check_pair(*pair, params["proposal_budget"])


def record():
    code, prior = sources(), historical()
    package = ROOT / "03_weight_decoding/weight-decoding/src/weight_decoding"
    for module in (
        "__init__",
        "behavioral_probes",
        "coupled_decoder",
        "coupled_vjp",
        "conditioning",
        "functional_decoding",
    ):
        path = package / f"{module}.py"
        code[relative(path)] = sha(path)
    run = read(INPUTS)
    if run["historical"] != prior or not run["sources"].items() <= code.items():
        raise ValueError("Development inputs changed")
    checks = read(CHECKS)
    if checks["max_relative_error"] > 0.01:
        raise ValueError("Unverified directional columns")
    paths = [CHECKS, INPUTS]
    choices, scores = {}, {}
    for name in PENALTY:
        path = OUT / f"{name}_v4_val_manifest.json"
        paths.append(path)
        panel = read(path)
        if (
            panel["held_out_teachers_opened"] is not False
            or panel["panel"] != name
            or set(panel["order"][:16]) != set(checks["panels"][name])
            or len(panel["order"]) != 20
            or len(panel["rows"]) != 4
        ):
            raise ValueError("Invalid development split")
        candidates = []
        for row, params in zip(panel["history"], GRID, strict=True):
            for arms in row["rows"].values():
                audit(arms, SIGNALS[:1], params, name)
            scores_by_arm = [
                r["probe_kl"]
                for arms in row["rows"].values()
                for a, r in arms.items()
                if a.endswith("/Top4Refined")
            ]
            if (
                row["params"] != params
                or len(scores_by_arm) != 16
                or mean(scores_by_arm) != row["mean_kl"]
            ):
                raise ValueError("Validation history mismatch")
            candidates.append({"mean_kl": row["mean_kl"], "params": params})
        winner = min(range(len(candidates)), key=lambda i: candidates[i]["mean_kl"])
        if panel["selected_index"] != winner or panel["selected"] != GRID[winner]:
            raise ValueError("Selection mismatch")
        for key, result in panel["rows"].items():
            audit(result["arms"], SIGNALS, GRID[winner], name)
            if any(
                result["arms"][a] != r
                for a, r in panel["history"][winner]["rows"][key].items()
            ):
                raise ValueError("Selected rows changed")
        choices[name], scores[name] = GRID[winner], candidates
    return {
        "protocol": json.loads(json.dumps(DESIGN)),
        "held_out_teachers_opened": False,
        "held_out_answers_opened": False,
        "sources": code,
        "v3_revision": REVISION,
        "v3_sha256": prior,
        "artifacts": {p.name: sha(p) for p in paths},
        "validation_grid": scores,
        "choices": choices,
    }


def verify():
    actual = read(FREEZE)
    if actual != record():
        raise ValueError("Freeze or input digest mismatch")
    return actual


if __name__ == "__main__":
    print(write(FREEZE, record()))
    verify()
