"""Run the fixed dev search with no evaluation panel dependencies."""

import json
import sys
from statistics import mean
from time import monotonic

import runtime
from design import (
    CLOSED,
    COMPARISONS,
    HERE,
    HILL,
    MANIFEST,
    MODELS,
    OLD,
    PREFIXES,
    PRIOR,
    RESULTS,
    ROOT,
    candidates,
    closed,
    feasible,
    save,
    select,
    sha,
)

PROFILE = RESULTS / "dev_5a_sensitivity_profile.json"
GRID = RESULTS / "dev_5a_grid_results.json"


def sources():
    package = HERE.parents[1] / "weight-editing/src/weight_editing"
    inputs = {
        HERE: ["design", "runtime", "dev_inputs", "replay", "develop_5a"],
        PRIOR: ["protocol_v3", "routing", "measure"],
        HILL: ["hill_protocol", "edits", "contexts", "covariance"],
        OLD: ["models", "editing", "scoring"],
        package: [
            "loeo_attribution",
            "context_damped_multiblock",
            "multiblock_allocator",
        ],
    }
    return {
        str(path.relative_to(ROOT)): sha(path)
        for folder, names in inputs.items()
        for name in names
        for path in [folder / (name + ".py")]
    }


def summarize(arm, route, rho, damp, sensitivity, base):
    from replay import counts

    row = dict(
        route=route,
        rho=rho,
        **{"lambda": damp},
        **counts(arm),
        loeo=arm["loeo"],
        sensitivity=mean(sensitivity[i] for i in route),
        anchor_ppl=arm["anchor_ppl"],
        anchor_ratio=arm["anchor_ppl"] / base,
        preservation=arm["controls"]["preservation"],
        control_rate=arm["controls"]["rate"],
        cross_rate=arm["cross"]["rate"],
    )
    assert row["para_count"] == arm["para_count"]
    return dict(**row, feasible=feasible(row), evidence=arm)


def develop(repo, lm, info):
    from covariance import calibrations
    from edits import ppl
    from hill_protocol import windows
    from measure import score
    from routing import SubjectPanel, profile, targets

    from dev_inputs import anchors, associations
    from replay import cached_prefix, moments

    cfg = MODELS[repo]
    panel = SubjectPanel(
        lm,
        associations(True),
        {"prefixes": PREFIXES},
        anchors(True),
        runtime.prior.DEV_UNEDITED_CONTROLS,
    )
    base = ppl(panel.base_loss)
    profile_data = profile(panel)
    norms = profile_data["subject_grad_l2"]
    assert (
        len(norms) == cfg["depth"]
        and min(map(min, norms[:-1])) > 0
        and max(norms[-1]) == 0
    )
    profile_data["C_all_nonterminal_subject_min_l2"] = min(map(min, norms[:-1]))
    sens = profile_data["sensitivity"]
    print(repo, info["parameters"], "Base", base, "sensitivity", sens, flush=True)
    specs = {k: v for k, v in COMPARISONS.items() if v["repo"] == repo}
    layers = sorted(
        {i for v in specs.values() for r in v["early"] + [v["late"]] for i in r}
    )
    assert len(set(windows())) == 1024
    cov, tokens = moments(lm, layers)
    assert tokens == 11520
    print(repo, "moments collected", flush=True)
    factors = {}
    ridge = {}
    targets_by_site = {}

    def solve(route, rho, damp):
        first = route[0]
        if (first, rho) not in targets_by_site:
            targets_by_site[first, rho] = targets(
                panel, first, runtime.prior.BOUNDED, rho
            )
        metrics = {}
        for i in route:
            if (i, damp) not in factors:
                factors[i, damp] = calibrations({i: cov[i]}, panel.keys, cfg, damp)[i]
                ridge.setdefault(str(damp), {})[str(i)] = factors[i, damp][1]
            metrics[i] = factors[i, damp]
        arm = score(panel, metrics, targets_by_site[first, rho])
        assert len(arm["relative_steps"]) == 13 and arm["controls"]["n"] == 16
        return summarize(arm, route, rho, damp, sens, base)

    results = {}
    for key, spec in specs.items():
        grid = []
        for route in spec["early"]:
            # Bound resident factor storage to one route and its three dampings.
            factors.clear()
            with cached_prefix(panel, route[0]):
                for r, rho, damp in candidates(key):
                    if r != route:
                        continue
                    start = monotonic()
                    row = solve(r, rho, damp)
                    grid.append(row)
                    print(
                        key,
                        len(grid),
                        route,
                        rho,
                        damp,
                        row["para_count"],
                        row["loeo"],
                        row["feasible"],
                        round(monotonic() - start, 2),
                        "seconds",
                        flush=True,
                    )
        decision = select(grid)
        result = {"grid": grid, "selected": decision}
        if decision["feasible"]:
            best = grid[decision["grid_index"]]
            factors.clear()
            with cached_prefix(panel, spec["late"][0]):
                result["late"] = solve(spec["late"], best["rho"], best["lambda"])
        results[key] = result
        print(key, decision, flush=True)
    return profile_data, dict(
        **info,
        base_dev_anchor_ppl=base,
        base_loss=panel.base_loss,
        covariance_tokens=tokens,
        ridge=ridge,
        comparisons=results,
    )


def main():
    with runtime.lock("wave5a.lock"):
        closed()
        if MANIFEST.exists():
            raise FileExistsError("Development already frozen")
        runtime.initialize()
        pins = sources()
        profiles, grids = {}, {}

        def collect(repo, lm, small, large, info):
            closed()
            profiles[repo], grids[repo] = develop(repo, lm, info)
            closed()
            assert sources() == pins
            save(
                RESULTS / f"dev_5a_{repo.split('/')[-1]}.json",
                dict(
                    **CLOSED,
                    repo=repo,
                    sources=pins,
                    profile=profiles[repo],
                    data=grids[repo],
                ),
            )

        pending = []
        for repo in MODELS:
            record = RESULTS / f"dev_5a_{repo.split('/')[-1]}.json"
            if not record.exists():
                pending.append(repo)
                continue
            data = json.loads(record.read_text())
            assert (
                data["repo"] == repo
                and data["sources"] == pins
                and all(data[k] == v for k, v in CLOSED.items())
            )
            profiles[repo], grids[repo] = data["profile"], data["data"]
        runtime.run_models(collect, pending)
        closed()
        assert sources() == pins and sys.modules["panels"] is runtime.dev_inputs
        save(PROFILE, dict(**CLOSED, models=profiles))
        save(GRID, dict(**CLOSED, models=grids, sources=pins, cache_bytes=0))


if __name__ == "__main__":
    main()
