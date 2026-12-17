"""Run frozen comparisons. Evaluation data enter only after generation."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import torch
from fitting import Diffusion, subjects
from panels import Data, settings
from torch import Tensor
from torch.utils.flop_counter import FlopCounterMode
from weight_decoding.behavioral_flow_transport import (
    BEST,
    GRAPHS,
    MULTI,
    S0,
    S1,
    SEARCH,
    Graph,
    Panel,
    Receiver,
    Trace,
    Transport,
    Velocity,
    nll,
    states,
)
from weight_decoding.decoder_bakeoff_contract import (
    BakeoffSplitManifest,
    exact_integer_paired_family_lower_bound,
    unique_integer_hungarian_gap,
    verify_zero_edit_identity,
)

Record = dict[str, Any]


def measure(
    pred: Tensor, teacher: Tensor, labels: Tensor, cal: Tensor, retention: Tensor | None
) -> Record:
    target = teacher.log_softmax(-1)
    logp = pred.log_softmax(-1)
    kl = (
        (target[:, None].exp() * (target[:, None] - logp[None]))
        .sum(-1)
        .mean(-1)
        .clamp_min(0)
    )
    cost = kl.double().tolist()
    report = unique_integer_hungarian_gap(
        cost, domain_ids=[i // 2 for i in range(len(cost))]
    )
    return {
        "kl": cost,
        "assignment": asdict(report),
        "counts": (pred.argmax(-1) == teacher.argmax(-1)).sum(-1).tolist(),
        "next_byte_correct": (pred.argmax(-1) == labels).sum(-1).tolist(),
        "cal_ratio": cal.tolist(),
        "retention": None if retention is None else retention.tolist(),
    }


def generate(
    field: Velocity,
    diff: Diffusion,
    graph: Graph,
    prior: Tensor,
    user: Receiver,
    donor: Tensor,
    donor_graph: Graph,
    data: Data,
    edit: bool,
) -> tuple[dict[str, Tensor], Record, Panel]:
    cfg = settings()
    fit = data["P_fit"][0]
    cov = data["G_cov"][0]
    select = data["P_select"][0]
    cal, labels = data["G_cal"]
    target, teacher_states = states(donor, fit, donor_graph)
    start = user.chart(fit)[0] if edit else prior
    base = states(start, fit, graph)[0]
    delta = target - base
    panel = Panel(
        fit,
        select,
        cal,
        states(donor, select, donor_graph)[0],
        labels,
        nll(states(start, cal, graph)[0], labels),
    )
    steps = cfg["edit_steps" if edit else "compile_steps"]
    if (cfg["beam_width"], cfg["candidates_per_layer"]) != (
        SEARCH.beam_width,
        SEARCH.candidates_per_layer,
    ) or cfg["tree_controls"] != list(SEARCH.controls):
        raise ValueError("Search specification drift")
    models: dict[str, Tensor] = {}
    stats: Record = {}
    if edit:
        flow = Transport(field, fit, graph, Trace())

        def forbidden(w: Tensor, z: Tensor) -> Tensor:
            raise AssertionError("Zero intervention invoked decoder")

        same = flow.edit(user, torch.zeros_like(delta), forbidden, cov)
        verify_zero_edit_identity(user.maps, same.maps)
        models["Unedited Base"] = start
    else:
        models["P-Diff + recurrent conditioning"] = diff.sample(
            prior, target, graph, steps
        )
    names = [
        "S0 open",
        "S0 closed",
        "S1 open",
        "S1 teacher forcing",
        "S1 closed",
        "S1 hidden only",
        "S2 open",
        "tree",
        MULTI,
        BEST,
    ]
    names += (
        ["Shared-Prior + Polish", "Shuffled-Delta + Polish"]
        if edit
        else ["1-Step Direct Jump"]
    )

    def run_arm(name: str) -> None:
        trace = Trace()
        flow = Transport(field, fit, graph, trace, use_error=name != "S1 hidden only")

        def decode(w: Tensor, z: Tensor) -> Tensor:
            if name == "Shuffled-Delta + Polish":
                return flow.integrate(w, base + delta.roll(1, 0), steps, S0)
            if name == "Shared-Prior + Polish":
                return prior
            if name in ("tree", "S2 open", MULTI, BEST):
                return flow.search(
                    w,
                    z,
                    panel,
                    steps,
                    "tree" if name == "S2 open" else name,
                    live=name != "S2 open",
                )
            if name == "1-Step Direct Jump":
                return flow.integrate(w, z, 1, S0, live=False)
            if name == "S1 teacher forcing":
                return flow.integrate(
                    w, z, steps, S1, live=False, forced=teacher_states
                )
            schedule = S1 if name.startswith("S1") else S0
            return flow.integrate(w, z, steps, schedule, live=not name.endswith("open"))

        def run() -> Tensor:
            if not edit:
                return decode(start, target)
            change = delta
            native = flow.edit(
                user, change, decode, cov, cfg["ridge"], cfg["covariance_damping"]
            )
            return native.chart(fit)[0]

        def guarded() -> Tensor:
            proposal = run()
            # Audit the final state after canonical polish. Keep the original
            # model on any failure, recording every rejected subject.
            score, ratio = panel.rank(proposal, graph)
            good = score.isfinite()
            trace.abstained += int((~good).sum())
            BakeoffSplitManifest.verify_search(
                float(torch.where(good, ratio, 1.0).max())
            )
            return torch.where(good[:, None, None, None], proposal, start)

        flops = 0
        if name in ("tree", MULTI, BEST):
            with FlopCounterMode(display=False) as counter:
                out = guarded()
            flops = counter.get_total_flops()
        else:
            out = guarded() if name == "S2 open" else run()
        models[name] = out
        stats[name] = {**asdict(trace), "flops": flops}

    for arm in names:
        run_arm(arm)
    return models, stats, panel


@torch.no_grad()
def compare(
    field: Velocity,
    diff: Diffusion,
    priors: Tensor,
    data: Data,
    seed: int,
    unseen: tuple[str, Graph],
    manifest: BakeoffSplitManifest | None = None,
) -> Record:
    cfg = settings()
    n = cfg["validation_families"]
    device = str(priors.device)
    graphs = list(GRAPHS.items())[:2] + [unseen]
    evaluation = "P_core" if manifest is None else "X_heldout"
    x, labels = data[evaluation]
    output: Record = {}
    torch.manual_seed(seed)
    for j, (name, graph) in enumerate(graphs):
        source = graphs[j % 2][1]
        with torch.set_grad_enabled(True):
            donors = subjects(n, seed + 10 * j, source, device)
            users = subjects(n, seed + 10 * j + 1, source, device)
        teacher = states(donors, x, source)[0]
        prior = (priors[j] if j < 2 else priors.mean(0)).expand_as(users)
        frame = torch.eye(8, device=device) + 0.04 * torch.randn(n, 8, 8, device=device)
        user = Receiver(frame, torch.linalg.inv(frame)[:, None] @ users)
        for edit in [True, False] if j < 2 else [False]:
            key = ("edit/" if edit else "compile/") + name
            if priors.is_cuda:
                torch.cuda.reset_peak_memory_stats()
            models, stats, panel = generate(
                field, diff, graph, prior, user, donors, source, data, edit
            )
            rows: Record = {}
            for arm, w in models.items():
                cal = panel.rank(w, graph)[1]
                retention = None
                if manifest is not None:
                    general, answers = data["G_heldout"]
                    reference = users if edit else prior
                    retention = (
                        nll(states(w, general, graph)[0], answers)
                        - nll(states(reference, general, graph)[0], answers)
                    ).exp()
                    # Preserve failing arms while ruling them out of success.
                eligible = True
                try:
                    for value in cal.tolist():
                        BakeoffSplitManifest.verify_search(value)
                    if manifest is not None and retention is not None:
                        for value in retention.tolist():
                            manifest.verify_retention(value)
                except ValueError:
                    eligible = False
                rows[arm] = measure(
                    states(w, x, graph)[0], teacher, labels, cal, retention
                )
                rows[arm]["eligible"] = eligible
            bounds = {}
            for schedule, closed in (
                ("S0", "S0 closed"),
                ("S1", "S1 closed"),
                ("S2", "tree"),
            ):
                left = rows[closed]["counts"]
                right = rows[schedule + " open"]["counts"]
                bounds[schedule] = exact_integer_paired_family_lower_bound(
                    [a - b for a, b in zip(left, right, strict=True)]
                )
            controls = {
                k: (sum(rows[k]["counts"]), stats[k]["flops"]) for k in SEARCH.controls
            }
            wins = SEARCH.wins(
                sum(rows["tree"]["counts"]), stats["tree"]["flops"], controls
            )
            output[key] = {
                "arms": rows,
                "trace": stats,
                "bounds": bounds,
                "tree_wins_counts": wins,
            }
    return output
