"""Resume each independent trajectory from its immutable open measurements."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from typing import Any

import torch
from behavioral_algebra.pareto import NaturalStopMetrics
from safetensors.torch import load_file
from weight_decoding.adaptive_sweep_controller import (
    AdaptiveSweepController,
    Guard,
    Panel,
)
from weight_decoding.circuit_of_experts import CircuitLayer

from compile_arms import export, initial, residual, update
from controls import ROOT
from dictionary import FILES


@dataclass
class Candidate:
    schedule: tuple[float, ...]
    layer: CircuitLayer | None
    name: str
    error: float
    previous: float


class Pending(Exception):
    pass


def read_guard(name: str) -> Guard:
    data = json.loads((ROOT / "open" / name / "guard.json").read_bytes())
    return Guard(
        data["ppl"],
        NaturalStopMetrics(data["count"], data["eos_rate"], data["repetition_rate"]),
    )


@torch.inference_mode()
def choose(mode: str, r: int, e: int, kind: str) -> None:
    torch.set_num_threads(8)
    pairs = load_file(str(FILES / "paired.safetensors"))
    family = f"{mode}_{r}_{e}_{kind}"
    layer = initial(mode, r, e, kind, pairs)
    baseline = read_guard("stock")
    identity = Candidate((), None, "stock", 1.0, 1.0)
    trial_log: list[dict[str, Any]] = []
    banks = json.loads((ROOT / "data/banks.json").read_bytes())

    def panel(key: str) -> Panel:
        return tuple(str(i["index"]) for i in banks[key])

    def step(state: Candidate, fit: Panel, eta: float) -> Candidate:
        if fit != panel("fit"):
            raise ValueError("Fit isolation")
        scheduled = (*state.schedule, eta)
        number = len(scheduled)
        suffix = (
            str(number)
            if all(x == 1 for x in scheduled)
            else "_".join(map(str, scheduled))
        )
        name = family + "_" + suffix
        if state.layer is None:
            # The native identity has no sparse correction. Damping starts at zero.
            fitted = update(layer, pairs, 1.0)
            proposal = CircuitLayer(
                tuple(a._replace(down=a.down * eta) for a in fitted.atoms), fitted.gate
            )
        else:
            proposal = update(state.layer, pairs, eta)
        return Candidate(
            scheduled, proposal, name, residual(proposal, pairs), state.error
        )

    def guard(state: Candidate, cal: Panel) -> Guard:
        if cal != panel("cal"):
            raise ValueError("Calibration isolation")
        if state.layer is None:
            return baseline
        entry: dict[str, Any] = dict(
            schedule=state.schedule, residual=state.error, arm=state.name
        )
        trial_log.append(entry)
        if state.error >= state.previous:
            # A strict residual decrease is necessary. Reject before evaluating
            # the guard, using the controller's invalid-measurement veto.
            entry["decision"] = "no_residual_improvement"
            return Guard(float("inf"), baseline.natural)
        if not (ROOT / "open" / state.name / "guard.json").is_file():
            if (
                not (
                    all(x == 1 for x in state.schedule)
                    and len(state.schedule) in (1, 4, 8)
                )
                and not (ROOT / "inventory" / (state.name + ".fit.json")).exists()
            ):
                export(
                    state.name,
                    state.layer,
                    dict(
                        mode=mode,
                        width=r,
                        experts=e,
                        kind=kind,
                        schedule=state.schedule,
                        residual=state.error,
                    ),
                )
            raise Pending(state.name)
        g = read_guard(state.name)
        entry["guard"] = asdict(g)
        return g

    directory = ROOT / "adaptive"
    directory.mkdir(exist_ok=True)
    dest = directory / (family + ".json")
    try:
        result = AdaptiveSweepController().run(
            identity,
            fit=panel("fit"),
            p_select=panel("select"),
            g_cal=panel("cal"),
            step=step,
            guard=guard,
            residual=lambda s, p: s.error,
        )
        row = dict(
            selected=result.state.name,
            schedule=result.schedule,
            residual=result.residual,
            trace=trial_log,
        )
    except Pending as wait:
        row = dict(pending=str(wait), trace=trial_log)
    dest.write_text(json.dumps(row))
    print(family, row.get("selected"), row.get("pending"), len(trial_log))


if __name__ == "__main__":
    choose(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
