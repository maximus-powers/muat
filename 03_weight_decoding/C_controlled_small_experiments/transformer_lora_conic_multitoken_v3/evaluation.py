"""Equal-weight paired comparisons, with seeds nested within units."""

from statistics import mean

METRICS = ("byte_nll", "token_accuracy", "exact_accuracy")
MASS = ("raw_mass", "gated_mass", "cap_active", "fraction_mass_gt_1", "abstained")
REFERENCES = {
    "ProjectedBank": "ProjectedBank-SameMixture",
    "CheckedLogitRidge": "LinearizedProbeLogitRidge+ProbeKLCheck",
    "ConditionalPrefix": "ConditionalPrefix-Emulator",
}


def references(prior, base):
    if prior["BaseModel-ZeroLoRA"] != base:
        raise ValueError("Paired Base replay mismatch")
    return {a: prior[k] for a, k in REFERENCES.items()}


def average(tables):
    return {
        a: {k: mean(t[a][k] for t in tables) for k in row}
        for a, row in tables[0].items()
    }


def contrasts(scores, cells):
    a, b, c, d = cells
    pairs = {arm + " minus Base": (arm, "Base") for arm in scores if arm != "Base"}
    pairs.update(
        {
            "cap_at_pos0": (b, a),
            "cap_at_multi": (d, c),
            "row_at_unit": (c, a),
            "row_at_relaxed": (d, b),
        }
    )
    result = {
        k: {m: scores[x][m] - scores[y][m] for m in METRICS}
        for k, (x, y) in pairs.items()
    }
    result["interaction"] = {
        m: result["cap_at_multi"][m] - result["cap_at_pos0"][m] for m in METRICS
    }
    return result


def aggregate(subjects, rows, cells):
    units = {}
    for unit in dict.fromkeys(s.domain for s in subjects):
        pair = [s for s in subjects if s.domain == unit]
        assert len(pair) == 2 and {s.seed for s in pair} == {0, 1}
        tables = [rows[s.key] for s in pair]
        scores = average(
            [
                {a: {k: v[k] for k in METRICS} for a, v in t["scores"].items()}
                for t in tables
            ]
        )
        mass = average(
            [
                {
                    a: {k: v[k] for k in MASS}
                    for a, v in t["arms"].items()
                    if a != "Base"
                }
                for t in tables
            ]
        )
        units[unit] = {
            "scores": scores,
            "mass": mass,
            "contrasts": contrasts(scores, cells),
        }
    assert len(units) == 4
    return {
        "units": units,
        **{
            k: average([u[k] for u in units.values()])
            for k in ("scores", "mass", "contrasts")
        },
    }
