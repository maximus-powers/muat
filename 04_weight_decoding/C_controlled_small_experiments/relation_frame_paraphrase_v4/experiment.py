"""Run the same bounded subject optimization and live replay in each arm."""

from frame_screen import ENDINGS

PREFIX = "PrefixOnly-1Frame"
DIVERSE = "SuffixDiverse-6Frame"
ARMS = (PREFIX, DIVERSE)


def feasible(row: dict, base: float) -> bool:
    return (
        row["loeo"] >= 0.5
        and row["anchor_ppl"] <= 1.20 * base
        and row["controls"]["preservation"] >= 0.85
        and row["controls"]["rate"] <= 0.10
        and row["cross"]["rate"] <= 0.10
    )


def contexts(row, prefixes: list[str]) -> tuple[list[str], list[str]]:
    prompt = row.prompts()[0]
    assert prompt.endswith(row.subject + " is")
    original = [p + prompt for p in prefixes]
    varied = [original[0]] + [
        t[:-3] + s for t, s in zip(original[1:], ENDINGS, strict=True)
    ]
    assert (
        len(original) == 6
        and original[0].encode() == varied[0].encode() == prompt.encode()
    )
    return original, varied


def token_check(lm, row, prefixes: list[str], expected: int) -> dict:
    from hill_protocol import target_id

    pairs = []
    for left, right in zip(*contexts(row, prefixes), strict=True):
        enc = [lm.tok.encode(t, add_special_tokens=False) for t in (left, right)]
        ends = [t.index(row.subject) + len(row.subject) for t in (left, right)]
        assert left[: ends[0]] == right[: ends[1]]
        sites = [
            next(j for j, (a, b) in enumerate(e.offsets) if a < b == end)
            for e, end in zip(enc, ends, strict=True)
        ]
        s = sites[0]
        assert s == sites[1] and all(s < len(e.ids) - 1 for e in enc)
        assert enc[0].ids[: s + 1] == enc[1].ids[: s + 1]
        labels = [target_id(lm.ids, t, row.target) for t in (left, right)]
        assert labels == [expected, expected]
        pairs.append(
            {"ids": [e.ids for e in enc], "subject_index": s, "target_ids": labels}
        )
    return {"contexts": pairs, "target_id": expected}


def make_panels(lm, rows, cfg, anchors, controls):
    import torch
    from routing import SubjectPanel

    class FramePanel(SubjectPanel):
        def inputs(self, retained, context):
            assert context
            texts = [t for i in retained for t in self.frames[i]]
            ids, mask, last = self.lm.batch(texts)
            site = torch.tensor([self.sites[t] for t in texts])
            assert (site < last).all()
            return ids, mask, last, (torch.arange(len(texts)), site), 6

    from copy import copy

    control = SubjectPanel(lm, rows, cfg, anchors, controls)
    diverse = FramePanel.__new__(FramePanel)
    diverse.__dict__.update(copy(control.__dict__))
    diverse.sites = dict(control.sites)
    diverse.frames = []
    for row, label in zip(rows, control.labels.tolist(), strict=True):
        check = token_check(lm, row, cfg["prefixes"], label)
        orig, varied = contexts(row, cfg["prefixes"])
        diverse.frames.append(varied)
        for old, new, trace in zip(orig, varied, check["contexts"], strict=True):
            assert control.sites[old] == trace["subject_index"]
            diverse.sites[new] = control.sites[old]
    return {PREFIX: control, DIVERSE: diverse}


def audit(panel, route: list[int], rho: float):
    """Observe the actual padded solver inputs before any edits."""

    n = len(panel.labels)
    ids, mask, _, site, count = panel.inputs(tuple(range(n)), True)
    keys, norms = {}, []

    def hook(i):
        def capture(module, args, out):
            keys[i] = args[0][site].clone()
            if i == route[0]:
                norms.append(out[site].norm(dim=1).view(n, count))

        return capture

    with panel.lm.hooks({i: hook(i) for i in route}):
        panel.lm.hidden(ids, mask)
    assert count == 6 and set(keys) == set(route)
    tokens = int(mask.sum())
    costs = {
        "contexts": count,
        "steps": 20,
        "tokens_per_pass": tokens,
        "forwarded_tokens_20_steps": 20 * tokens,
        "padded_positions_20_steps": 20 * ids.numel(),
        "forwarded_tokens_including_final_iterate": 21 * tokens,
    }
    return keys, norms[0] * rho, rho * norms[0].mean(1), costs


def check_invariance(panels, spec) -> dict:
    route, rho = spec["EarlyMidRoute"], spec["rho"]
    left, right = [audit(panels[key], route, rho) for key in ARMS]
    diff = {i: (left[0][i] - right[0][i]).abs().max().item() for i in route}
    budgets = [(left[j] - right[j]).abs().max().item() for j in (1, 2)]
    assert max(diff.values()) <= 1e-6 and max(budgets) <= 1e-6, (diff, budgets)
    return {
        "max_key_difference": max(diff.values()),
        "per_layer_key_difference": diff,
        "max_budget_difference": max(budgets),
        "per_context_budget_difference": budgets[0],
        "mean_budget_difference": budgets[1],
        "budgets": left[2].tolist(),
        "costs": {PREFIX: left[3], DIVERSE: right[3]},
    }


def calibrate(lm, spec, keys):
    from covariance import calibrations, moments
    from hill_protocol import windows

    route = spec["EarlyMidRoute"]
    assert len(set(windows())) == len(windows()) == 1024
    cov, count = moments(lm, route)
    assert count == 11520
    metrics = calibrations(
        cov, keys, {"ridge": spec["ridge_multiplier"]}, spec["lambda"]
    )
    assert all(v[1] == spec["ridge"][str(i)] for i, v in metrics.items())
    return metrics


def fit(panels, spec, metrics, check, denominator: int):
    from edits import ppl
    from measure import score
    from routing import BOUNDED, targets

    arms = {}
    for name, panel in panels.items():
        target = targets(panel, spec["EarlyMidRoute"][0], BOUNDED, spec["rho"])
        assert (
            max(
                abs(a - b)
                for a, b in zip(target[1]["budget"], check["budgets"], strict=True)
            )
            <= 1e-6
        )
        row = score(panel, metrics, target)
        assert row["cross"]["n"] == denominator
        row["feasible"] = feasible(row, ppl(panel.base_loss))
        arms[name] = row
        print(
            name,
            row["para_count"],
            row["loeo"],
            row["anchor_ppl"],
            row["feasible"],
            flush=True,
        )
    return arms
