"""Development only. Neither evaluation panel nor external outcomes are requested."""

from statistics import mean

from checkpoints import run_models
from covariance import calibrations, moments
from edits import ppl
from hill_protocol import choose, windows
from measure import score
from panels import anchors, associations
from protocol_v3 import (
    ARMS,
    BOUNDED,
    DEV_UNEDITED_CONTROLS,
    DIRECT,
    HERE,
    RESULTS,
    RHOS,
    ROUTES,
    history,
    select,
    sha,
    study_version,
    write,
)
from routing import SubjectPanel, profile, targets


def inputs():
    return {
        name: sha(HERE / name)
        for name in (
            "develop.py",
            "protocol_v3.py",
            "checkpoints.py",
            "routing.py",
            "measure.py",
        )
    }


def chosen_lambda(edit: dict, settings: dict) -> float:
    winner, status = choose(
        edit["grid"],
        edit["base_ppl"],
        settings["dev_loeo_floor"],
        settings["dev_ppl_ratio"],
    )
    assert (winner, status) == (edit["chosen"], edit["status"])
    best = edit["grid"][winner]
    assert best["rho"] == 0.25
    return best["beta"]


def develop(lm, repo: str, spec: dict, settings: dict) -> tuple[dict, dict]:
    edit = spec["editing"]
    fixed = edit["fixed"]
    late = fixed["blocks"]
    depth = len(lm.layers)
    routes = ROUTES[depth]
    assert all(
        len(r) == len(late) and r == sorted(set(r)) and r[-1] < depth - 1
        for r in routes
    )
    damp = chosen_lambda(edit, settings)
    panel = SubjectPanel(
        lm, associations(True), settings, anchors(True), DEV_UNEDITED_CONTROLS
    )
    assert (
        len(panel.labels),
        len(panel.paras),
        len(panel.anchors),
        len(panel.controls),
    ) == (12, 24, 32, 16)
    base = ppl(panel.base_loss)
    sensitivity = profile(panel)
    print(repo, "sensitivity", sensitivity["sensitivity"], flush=True)
    assert len(set(windows())) == 1024
    layers = sorted(set(late).union(*routes))
    cov, count = moments(lm, layers)
    assert count == edit["anchor_tokens"] == 11520
    metrics = calibrations(cov, panel.keys, fixed, damp)
    grid = []
    cache = {}

    def solve(route, solver, rho, *, tie_only=False, calibration=metrics):
        key = route[0], solver, rho
        if key not in cache:
            cache[key] = targets(panel, *key)
        return score(
            panel, {i: calibration[i] for i in route}, cache[key], tie_only=tie_only
        )

    for route in routes:
        for rho in RHOS:
            opt = solve(route, BOUNDED, rho)
            direct = solve(route, DIRECT, rho, tie_only=True)
            row = {
                "route": route,
                "rho": rho,
                "loeo": opt["loeo"],
                "anchor_ppl": opt["anchor_ppl"],
                "para_count": opt["para_count"],
                "direct_count": direct["para_count"],
                "sensitivity": mean(sensitivity["sensitivity"][l] for l in route),
                "cross_rate": opt["cross"]["rate"],
                "control_rate": opt["controls"]["rate"],
                "preservation": opt["controls"]["preservation"],
            }
            print(repo, row, flush=True)
            grid.append({**row, "lambda": damp, "bounded": opt, "direct_tie": direct})
    best = select(grid, base)
    route, rho = best["route"], best["rho"]
    routes_by_arm = {"EarlyMidRoute": route, "LateRoute": late}
    arms = {
        name: best["bounded"]
        if name == "early_opt"
        else solve(routes_by_arm[r], s, rho)
        for name, (r, s) in ARMS.items()
    }
    assert arms["early_direct"]["para_count"] == best["direct_count"]
    (other,) = [v for v in settings["beta"] if v != damp]
    check = calibrations({l: cov[l] for l in route}, panel.keys, fixed, other)
    diagnostic = solve(route, BOUNDED, rho, calibration=check)
    selection = {
        **routes_by_arm,
        "rho": rho,
        "lambda": damp,
        "feasible": best["feasible"],
        "infeasible_under_predeclared_gates": not best["feasible"],
        "grid_index": grid.index(best),
    }
    print(repo, selection, flush=True)
    return sensitivity, {
        "base_dev_anchor_ppl": base,
        "base_loss": panel.base_loss,
        "covariance_tokens": count,
        "ridge": {i: value[1] for i, value in metrics.items()},
        "grid": grid,
        "selected": selection,
        "arms": arms,
        "damping_check": {
            "lambda": other,
            "bounded": diagnostic,
            "selection_eligible": False,
        },
    }


def main():
    sources = inputs()
    common = {"study_version": study_version, "evaluation_subjects_opened": False}
    profiles, grids = {}, {}
    pins = history()

    def collect(lm, repo, spec, settings):
        profiles[repo], grids[repo] = develop(lm, repo, spec, settings)

    run_models(collect)
    assert sources == inputs() and pins == history()
    write(RESULTS / "dev_4c_sensitivity_profile.json", dict(**common, models=profiles))
    write(
        RESULTS / "dev_4c_grid_results.json",
        dict(**common, models=grids, development_code=sources, historical_inputs=pins),
    )


if __name__ == "__main__":
    main()
