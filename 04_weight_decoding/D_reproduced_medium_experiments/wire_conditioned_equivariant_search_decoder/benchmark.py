"""Paired functional transfer on two-token residual networks."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from probes import CONFIG, banks, inputs
from safetensors.torch import load_file, save_file
from torch import Tensor
from torch.utils.flop_counter import FlopCounterMode
from weight_decoding.decoder_bakeoff_contract import (
    BakeoffSplitManifest,
    exact_integer_paired_family_lower_bound,
    unique_integer_hungarian_gap,
    verify_vram_budget,
    verify_zero_edit_identity,
)
from weight_decoding.wire_equivariant_decoder import (
    BEST,
    S0,
    S1,
    S2,
    SCHEDULES,
    SWEEP,
    TREE,
    BlockGenerator,
    Panel,
    Student,
    WireDecoder,
    kl,
    polish,
    calibrated,
)


def prior(graph: str, seed: int, device: str) -> Student:
    rng = torch.Generator().manual_seed(seed)
    d = int(CONFIG["width"])

    def draw(n: int, scale: float) -> Tensor:
        return (
            torch.randn(d, n, generator=rng, dtype=torch.float64).to(device)
            * scale
            / float(d**0.5)
        )

    embed = torch.eye(d, device=device, dtype=torch.float64) + draw(d, 0.07)
    head = draw(CONFIG["classes"], 0.55)
    return Student(graph, embed, tuple(draw(d, 0.085) for _ in graph), head)


def task(graph: str, seed: int, edit: bool, device: str) -> tuple[Student, Student]:
    """Compile from a fixed prior, or specialize an individually rotated user."""
    init = prior(graph, CONFIG["seed"], device)
    source = prior(
        graph if edit else ("aaa" if seed % 2 else "sss"), CONFIG["seed"], device
    )
    offset = prior(source.graph, seed, device)
    donor = replace(
        source,
        blocks=tuple(
            w + 0.65 * u for w, u in zip(source.blocks, offset.blocks, strict=True)
        ),
        head=source.head + 0.15 * offset.head,
    )
    if edit:
        rotation = torch.linalg.qr(prior(graph, seed + 500, device).blocks[0]).Q
        init = replace(
            init,
            blocks=tuple(
                w + 0.15 * u for w, u in zip(init.blocks, offset.blocks, strict=True)
            ),
        ).rotate(rotation)
    return init, donor


def network(arm: str, device: str) -> BlockGenerator:
    return BlockGenerator(CONFIG["width"], CONFIG["classes"], arm).double().to(device)


def train(folder: Path, device: str) -> dict[str, Any]:
    _, texts = banks()
    x = inputs(texts["P_fit"], device)
    cov = inputs(texts["G_cov"], device)
    # Optimization never requests selection or calibration features.
    losses = {}
    for arm in CONFIG["features"]:
        torch.manual_seed(CONFIG["seed"])
        net = network(arm, device)
        opt = torch.optim.AdamW(net.parameters(), lr=CONFIG["learning_rate"])
        history = []
        for step in range(CONFIG["steps"]):
            j = step % CONFIG["fit_families"]
            base, donor = task(("aaa", "sss")[j % 2], 1000 + j, j % 4 < 2, device)
            if arm not in {"shape_scale", "weight_only"}:
                base, _ = base.section()
            target = donor(x)
            delta = target - base(x)
            context = net.messages(base, delta)
            signals = base.trace(x)[0]
            update = net(
                torch.stack(base.blocks),
                torch.stack(signals),
                (delta @ base.head.T).expand(len(signals), -1, -1),
                context,
            )
            student = replace(
                base,
                blocks=tuple(
                    w + v for w, v in zip(base.blocks, update.unbind(), strict=True)
                ),
            )
            loss = kl(target, student(x)) + 0.25 * kl(base(cov), student(cov))
            opt.zero_grad()
            torch.autograd.backward(loss)
            opt.step()
            history.append(loss.item())
        losses[arm] = {
            "first": sum(history[:32]) / 32,
            "last": sum(history[-32:]) / 32,
            "parameters": sum(w.numel() for w in net.parameters()),
        }
        save_file(net.state_dict(), str(folder / (arm + ".safetensors")))
    return losses


def precision(
    net: BlockGenerator, base: Student, p: Panel, delta: Tensor
) -> dict[str, float]:
    results = {}
    for dtype, limit in ((torch.float32, 1e-6), (torch.float64, 1e-12)):
        model = Student(
            base.graph,
            base.embed.to(dtype),
            tuple(w.to(dtype) for w in base.blocks),
            base.head.to(dtype),
        )
        panel = Panel(
            *(
                t.to(dtype)
                for t in (p.fit, p.covariance, p.select, p.calibration, p.wanted)
            )
        )
        decoder = WireDecoder(deepcopy(net).to(dtype), panel, S1, CONFIG["damping"])
        zero = decoder.edit(model, torch.zeros_like(delta).to(dtype))
        for a, b in zip(model.parameters(), zero.parameters(), strict=True):
            verify_zero_edit_identity(a, b)
            if not torch.equal(a, b):
                raise ValueError("Inexact identity")
        u = torch.linalg.qr(base.blocks[0]).Q.to(dtype)
        first = decoder.edit(model, delta.to(dtype))
        second = decoder.edit(model.rotate(u), delta.to(dtype))
        drift = max(
            float((a - b).abs().max())
            for a, b in zip(
                first.rotate(u).parameters(), second.parameters(), strict=True
            )
        )
        change = float((first.head - model.head).norm())
        if not (change > 0 and drift < limit):
            raise ValueError((dtype, drift, change))
        results[str(dtype)] = drift
    return results


def stats(cost: list[list[float]]) -> dict[str, Any]:
    report = unique_integer_hungarian_gap(
        cost, domain_ids=[i % 2 for i in range(len(cost))]
    )
    counts = [
        int(min(range(len(row)), key=row.__getitem__) == i and row.count(row[i]) == 1)
        for i, row in enumerate(cost)
    ]
    return {
        "kl": sum(row[i] for i, row in enumerate(cost)) / len(cost),
        "correct": counts,
        "assignment": list(report.assignment),
        "global_gap": report.min_global_gap,
        "domain_gap": report.min_block_gap,
        "identified": report.unique_global
        and report.unique_within_domain
        and list(report.assignment) == list(range(len(cost))),
    }


def evaluate(
    folder: Path,
    device: str,
    *,
    reserved: dict[str, tuple[str, ...]] | None = None,
    unseen: str = "",
) -> dict[str, Any]:
    manifest, texts = banks(reserved)
    confirmed = reserved is not None
    if confirmed != bool(unseen):
        raise ValueError("Incomplete panel")
    if (TREE.beam_width, TREE.candidates_per_layer) != (
        CONFIG["beam_width"],
        CONFIG["candidates_per_layer"],
    ):
        raise ValueError("Search drift")
    fit, cov, select, cal = (
        inputs(texts[k], device) for k in ("P_fit", "G_cov", "P_select", "G_cal")
    )
    x = inputs(reserved["X_heldout"] if reserved else texts["P_core"], device)
    n = CONFIG["confirmation_families" if confirmed else "validation_families"]
    nets = {}
    for arm in CONFIG["features"]:
        net = network(arm, device)
        net.load_state_dict(
            load_file(str(folder / (arm + ".safetensors")), device=device)
        )
        nets[arm] = net.eval()
    graphs = dict(CONFIG["graphs"])
    if confirmed:
        del graphs["G_val_unseen"]
        graphs["G_heldout_unseen"] = unseen
    groups = {}
    diagnostics = []
    for name, graph in {"edit": "aaa", **graphs}.items():
        edit = name == "edit"
        guard = cal if reserved is None else inputs(reserved["G_heldout"], device)
        tasks = [
            task(graph, (8000 if confirmed else 2000) + i, edit, device)
            for i in range(n)
        ]
        wanted = [donor(x) for _, donor in tasks]
        arms: dict[str, Any] = {}
        flops: dict[str, int] = {}
        for i, (base, donor) in enumerate(tasks):
            target = donor(fit)
            delta = target - base(fit)
            p = Panel(fit, cov, select, cal, donor(select))
            if edit:
                diagnostics.append(precision(nets["wire"], base, p, delta))

            def measure(
                key: str,
                result: Student,
                *,
                base: Student = base,
                guard: Tensor = guard,
                arms: dict[str, Any] = arms,
                wanted: list[Tensor] = wanted,
            ) -> None:
                record = arms.setdefault(
                    key, {"cost": [], "calibration": [], "retention": []}
                )
                calibration = float(kl(base(cal), result(cal)).exp())
                BakeoffSplitManifest.verify_search(calibration)
                ratio = float(kl(base(guard), result(guard)).exp())
                if confirmed:
                    manifest.verify_retention(ratio)
                record["calibration"].append(calibration)
                record["retention"].append(ratio)
                prediction = result(x)
                record["cost"].append([float(kl(y, prediction)) for y in wanted])

            measure("unedited", base)
            prior_model, inverse = base.section()
            for label, z in (
                ("shared_prior_polish", target),
                ("shuffled_delta_polish", base(fit) + delta.roll(2, 0)),
            ):
                measure(
                    label,
                    calibrated(
                        prior_model,
                        polish(prior_model, fit, z, cov, CONFIG["damping"]),
                        cal,
                    ).rotate(inverse),
                )
            for arm, net in nets.items():
                for schedule in SCHEDULES if arm == "wire" else (S0, S1, S2):
                    decoder = WireDecoder(net, p, schedule, CONFIG["damping"])

                    def decode(
                        decoder: WireDecoder = decoder,
                        base: Student = base,
                        delta: Tensor = delta,
                        edit: bool = edit,
                        target: Tensor = target,
                    ) -> Student:
                        return (
                            decoder.edit(base, delta)
                            if edit
                            else decoder.compile(target, base)
                        )

                    if i == 0 and arm == "wire" and schedule in (S2, BEST, SWEEP):
                        counter = FlopCounterMode(display=False)
                        with counter:
                            result = decode()
                        flops[schedule] = int(counter.get_total_flops())
                    else:
                        result = decode()
                    if schedule in (
                        S2,
                        BEST,
                        SWEEP,
                    ) and decoder.expansions != 8 + 32 * (len(graph) - 1):
                        raise ValueError("Budget mismatch")
                    measure(arm + "/" + schedule, result)
                    if schedule == S1 and arm in ("weight_only_qr", "wire"):
                        measure(
                            arm + "_no_polish",
                            calibrated(
                                base, decoder.generate(base, target, ridge=False), cal
                            ),
                        )
        for arm, info in arms.items():
            info.update(stats(info["cost"]))

        def wire(schedule: str, arms: dict[str, Any] = arms) -> dict[str, Any]:
            entry: dict[str, Any] = arms["wire/" + schedule]
            return entry

        win = TREE.wins(
            -wire(S2)["kl"],
            flops[S2],
            {s: (-wire(s)["kl"], flops[s]) for s in TREE.controls},
        )
        paired = {
            s: exact_integer_paired_family_lower_bound(
                [
                    a - b
                    for a, b in zip(
                        wire(S1)["correct"], arms[s]["correct"], strict=True
                    )
                ]
            )
            for s in (
                "weight_only_qr/" + S1,
                "wire/teacher_forcing",
                "shared_prior_polish",
            )
        }
        groups[name] = {
            "arms": arms,
            "flops": flops,
            "tree_beats_both": win,
            "paired_hit_lower_bound": paired,
        }
        print(name, flops, win, paired, flush=True)
    peak = torch.cuda.max_memory_allocated() if device == "cuda" else 0
    verify_vram_budget(peak)
    return {
        "groups": groups,
        "twin_max": {k: max(r[k] for r in diagnostics) for k in diagnostics[0]},
        "active_peak_bytes": peak,
        "zero_edit_exact": True,
    }
