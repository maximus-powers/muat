"""Fit on development teachers and select one common training budget."""

from pathlib import Path
import torch
from blocks import GRID, BASES, World, bases, block, cohort
from generators import CHECKPOINTS, train, load_model, generate, compute

STATE = Path(
    "/Users/max/muat/.local_agent_state/refinement_state/nonlinear_superposition_vs_linear_nullspace/fit.pt"
)


def fit() -> None:
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    retained = torch.stack([bases(World.make(cell)) for cell in range(len(GRID))])
    fit_data = cohort(20000, 8, retained)
    val = cohort(40000, 2, retained)
    print("Teachers prepared", flush=True)
    clean = train(fit_data, False)
    delta = train(fit_data, True)
    selection = {}
    for step in CHECKPOINTS:
        a = load_model(clean[step], False)
        b = load_model(delta[step], True)
        assert compute(a) == compute(b)
        losses = [
            float((block(generate(a, val), val.fresh) - val.truth).square().mean())
        ]
        losses.extend(
            float((block(generate(b, val, i), val.fresh) - val.truth).square().mean())
            for i in range(len(BASES))
        )
        selection[step] = (losses[0] + sum(losses[1:]) / len(BASES)) / 2
    best = min(CHECKPOINTS, key=selection.__getitem__)
    print(selection, best, flush=True)
    STATE.parent.mkdir(exist_ok=True, parents=True)
    torch.save(
        dict(
            clean=clean[best],
            delta=delta[best],
            retained=retained,
            mean=(fit_data.target - fit_data.probes).mean(0),
            selection=selection,
            step=best,
        ),
        STATE,
    )


if __name__ == "__main__":
    fit()
