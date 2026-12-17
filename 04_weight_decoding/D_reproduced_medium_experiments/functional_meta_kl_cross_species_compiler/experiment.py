"""Fit emission networks, then compare frozen inference rules on new teachers."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch
from panel import Banks, Teacher, dense, manifest, protocol, tokens
from torch import Tensor
from torch.utils.flop_counter import FlopCounterMode
from weight_decoding.decoder_bakeoff_contract import (
    TreeSearch,
    exact_integer_paired_family_lower_bound,
    unique_integer_hungarian_gap,
    verify_vram_budget,
    verify_zero_edit_identity,
)
from weight_decoding.functional_meta_kl_compiler import (
    Dense,
    Hypernetwork,
    Objective,
    Result,
    Verifier,
    choose,
    edit,
    kl,
    nll,
    stream,
)

Networks = dict[str, Hypernetwork]
Row = dict[str, Any]


def problem(
    model: Dense,
    teacher: Teacher,
    fit: Tensor,
    cov: Tensor,
    strength: float,
    damping: float,
) -> Objective:
    target, hints = teacher(fit)
    return Objective(
        model,
        fit,
        cov,
        target,
        hints,
        model.run(cov, model.base)[0].softmax(-1),
        strength,
        damping,
    )


def fit_networks(
    banks: Banks, device: str, pilot: bool = False
) -> tuple[Networks, Row]:
    cfg = protocol()
    p, cov = tokens(banks["P_fit"], device), tokens(banks["G_cov"], device)
    tasks = []
    for seed in cfg["train_seeds"]:
        for species in cfg["teachers"]:
            teacher = Teacher(species, seed, device)
            for mode in ("edit", "compile"):
                model = dense(2, device, seed + 200 if mode == "edit" else 17)
                obj = problem(
                    model, teacher, p, cov, cfg["gram_weight"], cfg["cov_weight"]
                )
                tasks.append((obj, model.fingerprint(p, obj.targets, mode == "edit")))
    nets: Networks = {}
    curves: Row = {}
    for key in ("terminal", "relational", "prior"):
        torch.manual_seed(843)
        net = Hypernetwork(len(p)).to(device)
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.002)
        curves[key] = []
        for epoch in range(1 if pilot else cfg["fit_epochs"]):
            total = 0.0
            for obj, z in tasks:
                objective = replace(obj, strength=0.0) if key == "terminal" else obj
                emission = net(torch.zeros_like(z) if key == "prior" else z)
                loss = objective.loss(obj.model.base + emission).mean()
                optimizer.zero_grad()
                torch.autograd.backward(loss)
                optimizer.step()
                total += float(loss.detach())
            curves[key].append(total / len(tasks))
        nets[key] = net.eval()
    return nets, curves


def emit(
    nets: Networks,
    name: str,
    objective: Objective,
    in_place: bool,
    teacher: Teacher,
    other: Teacher,
) -> Tensor:
    m = objective.model
    if name == "projection":
        return m.base + teacher.project()
    target = other(objective.fit)[0] if name == "shuffled" else objective.targets
    z = m.fingerprint(objective.fit, target, in_place)
    net = nets["relational" if name == "shuffled" else name]
    with torch.no_grad():
        change: Tensor = net(torch.zeros_like(z) if name == "prior" else z)
        if in_place:
            zero = edit(m.base, torch.zeros_like(z), change)
            verify_zero_edit_identity(m.base, zero)
            return edit(m.base, z, change)
        return m.base + change


def generate(
    nets: Networks,
    obj: Objective,
    verifier: Verifier,
    teacher: Teacher,
    other: Teacher,
    mode: str,
    seed: int,
    ledger: dict[str, int],
    pilot: bool = False,
) -> dict[str, Result]:
    results = {"unedited": choose(obj.model.base, verifier, 0)}
    cfg = protocol()
    for name in ["terminal", "relational", "projection", "prior", "shuffled"]:
        target = replace(obj, strength=0.0) if name == "terminal" else obj
        start = emit(nets, name, target, mode == "edit", teacher, other)
        results[name + "/one_shot"] = choose(start, verifier, 0)
        for variant in (
            ["s1", "tree", "long", "best", "open_loop"]
            if name == "relational"
            else ["s1", "tree"]
        ):
            key = (
                name
                + "/"
                + {"s1": "causal_error_stream", "tree": "process_verified_tree"}.get(
                    variant, variant
                )
            )
            if (
                name == "relational"
                and variant in ("tree", "long", "best")
                and variant not in ledger
            ):
                with FlopCounterMode(display=False) as counter:
                    result = stream(target, verifier, start, variant, seed)
                ledger[variant] = int(counter.get_total_flops())
            else:
                result = stream(target, verifier, start, variant, seed)
            results[key] = result
        if pilot and name == "relational":
            break
    if set(cfg["controls"]) != {"terminal", "projection", "prior", "shuffled"}:
        raise ValueError("Control drift")
    return results


def evaluate(
    nets: Networks, banks: Banks, seeds: list[int], device: str, pilot: bool = False
) -> Row:
    cfg = protocol()
    split = manifest(banks)
    panel = {k: tokens(v, device) for k, v in banks.items()}
    all_tokens = torch.cat(list(panel.values()))
    if len(set(map(tuple, all_tokens.tolist()))) != len(all_tokens):
        raise ValueError("Cross-bank token collision")
    sealed = "X_heldout" in panel
    test = panel["X_heldout" if sealed else "P_core"]
    rows = []
    ledgers: dict[str, dict[str, int]] = {}
    teachers = [Teacher(s, i, device) for s in cfg["teachers"] for i in seeds]
    gold = [t(test)[0] for t in teachers]
    for mode, kv in cfg["targets"].items():
        if pilot and mode == "compile":
            continue
        ledger = ledgers.setdefault(str(kv), {})
        for i, t in enumerate(teachers):
            if pilot and i % len(seeds):
                continue
            seed = seeds[i % len(seeds)]
            model = dense(kv, device, seed + 200 if mode == "edit" else 17)
            obj = problem(
                model,
                t,
                panel["P_fit"],
                panel["G_cov"],
                cfg["gram_weight"],
                cfg["cov_weight"],
            )
            select, cal = panel["P_select"], panel["G_cal"]
            verifier = Verifier(
                model,
                select,
                cal,
                t(select)[0],
                nll(model.run(cal, model.base)[0], cal),
            )
            other = teachers[(i // len(seeds)) * len(seeds) + (i + 1) % len(seeds)]
            results = generate(nets, obj, verifier, t, other, mode, seed, ledger, pilot)
            metrics: Row = {}
            for key, r in results.items():
                logits = model.run(test, r.weights)[0]
                counts = int((logits.argmax(-1) == gold[i].argmax(-1)).sum())
                ratio = None
                retained = None
                if sealed:
                    general = (
                        panel["G_heldout"][16:]
                        if mode == "G_val_unseen"
                        else panel["G_heldout"][:16]
                    )
                    ratio = float(
                        (
                            nll(model.run(general, r.weights)[0], general)
                            - nll(model.run(general, model.base)[0], general)
                        ).exp()
                    )
                    try:
                        split.verify_retention(ratio)
                        retained = True
                    except ValueError:
                        retained = False
                metrics[key] = {
                    "agreement": counts,
                    "kl": float(kl(gold[i], logits)),
                    "costs": [float(kl(target, logits)) for target in gold],
                    "cal_ratio": r.ratio,
                    "abstained": r.abstained,
                    "trials": r.trials,
                    "retained": retained,
                    "retention_ratio": ratio,
                }
            search = TreeSearch()
            controls = {
                k: (-metrics["relational/" + variant]["kl"], ledger[variant])
                for k, variant in zip(search.controls, ("long", "best"), strict=True)
            }
            win = search.wins(
                -metrics["relational/process_verified_tree"]["kl"],
                ledger["tree"],
                controls,
            )
            rows.append(
                {
                    "mode": (
                        "G_heldout_unseen"
                        if sealed and mode == "G_val_unseen"
                        else mode
                    ),
                    "species": t.species,
                    "seed": seed,
                    "metrics": metrics,
                    "tree_beats_both": win,
                }
            )
    peak = torch.cuda.max_memory_allocated() if device == "cuda" else 0
    verify_vram_budget(peak)
    return {
        "rows": rows,
        "measured_matmul_flops": ledgers,
        "peak_allocated_bytes": peak,
        "positions_per_teacher": 2 * len(test),
    }


def diagnostics(report: Row) -> Row:
    output: Row = {}
    for mode in sorted({r["mode"] for r in report["rows"]}):
        rows = [r["metrics"] for r in report["rows"] if r["mode"] == mode]
        primary = "relational/causal_error_stream"
        matrix = [r[primary]["costs"] for r in rows]
        assignment = unique_integer_hungarian_gap(
            matrix, domain_ids=[i // 3 for i in range(len(rows))]
        )
        deltas = [
            r[primary]["agreement"] - r["terminal/causal_error_stream"]["agreement"]
            for r in rows
        ]
        lower = exact_integer_paired_family_lower_bound(deltas)
        output[mode] = {
            "lower": lower,
            "gap": assignment.min_global_gap,
            "within_gap": assignment.min_block_gap,
            "assignment": list(assignment.assignment),
            "strict": assignment.strict_row_preferences,
            "passes": lower > 0
            and assignment.unique_global
            and assignment.unique_within_domain
            and assignment.strict_row_preferences == len(rows)
            and all(r[primary]["retained"] is True for r in rows),
        }
    return output
