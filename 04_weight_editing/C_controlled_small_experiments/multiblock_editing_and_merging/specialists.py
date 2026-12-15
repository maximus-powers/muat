"""Train last-MLP specialists on teacher-forced completions at a common base."""

from dataclasses import dataclass
from statistics import mean

import torch
from models import LM
from panels import anchors, domain
from torch import Tensor
from torch.nn import functional as F
from weight_editing.nullspace_merge import merge, ties

ARMS = (
    "Base-Origin",
    "Specialist-A",
    "Specialist-B",
    "NaiveWeightAverage",
    "TaskArithmetic",
    "TIES-Merging",
    "NullspaceBehavioralMerge",
)


@dataclass
class Features:
    keys: Tensor
    hidden: Tensor
    labels: Tensor
    nbytes: int
    anchors: Tensor

    def loss(self, lm: LM, delta: Tensor) -> Tensor:
        residual = self.hidden + F.linear(self.keys, delta)
        logits = lm.head(lm.norm(residual))
        return F.cross_entropy(logits, self.labels, reduction="sum") / self.nbytes


@torch.no_grad()
def features(lm: LM, name: str, split: str) -> Features:
    # Last down projection enters the residual immediately before final norm.
    rows = domain(name, split)
    prompts = [p for p, _ in rows]
    keys = lm.observe(prompts)[0][len(lm.layers) - 1]
    texts, labels = [], []
    count = 0
    for prompt, completion in rows:
        prefix = lm.ids(prompt)
        sequence = lm.ids(prompt + completion)
        assert sequence[: len(prefix)] == prefix
        for i in range(len(prefix), len(sequence)):
            tokens = sequence[:i]
            text = lm.tok.decode(tokens)
            assert lm.ids(text) == tokens
            texts.append(text)
            labels.append(sequence[i])
        count += len(completion.encode())
    all_keys, hidden, _ = lm.observe(texts)
    return Features(
        all_keys[len(lm.layers) - 1].T, hidden, torch.tensor(labels), count, keys
    )


def train(lm: LM, data: Features) -> Tensor:
    delta = torch.zeros_like(lm.layers[-1].weight, requires_grad=True)
    scale = 0.04 * data.hidden.norm(dim=1).median()
    for _ in range(12):
        (grad,) = torch.autograd.grad(data.loss(lm, delta), delta)
        with torch.no_grad():
            rms = F.linear(data.keys, grad).norm(dim=1).square().mean().sqrt()
            delta.sub_(grad * (scale / rms.clamp_min(1e-12)))
    return delta.detach()


def prepare(lm: LM) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    a, b = [features(lm, name, "train") for name in "AB"]
    return train(lm, a), train(lm, b), a.anchors, b.anchors


def select(lm: LM, settings: dict) -> dict:
    a, b, _, _ = prepare(lm)
    dev = [features(lm, name, "dev") for name in "AB"]

    # Confirm the cached last-layer calculation against a live edited forward.
    with lm.edited({len(lm.layers) - 1: a}):
        live = features(lm, "A", "dev")
    torch.testing.assert_close(
        live.hidden, dev[0].hidden + F.linear(dev[0].keys, a), atol=1e-4, rtol=1e-4
    )

    def objective(delta: Tensor) -> float:
        return mean(data.loss(lm, delta).item() for data in dev)

    grid = {str(t): objective(t * (a + b)) for t in settings["task_scales"]}
    ties_grid = {str(d): objective(ties(a, b, d)) for d in settings["ties_densities"]}
    return {
        "scale": float(min(grid, key=grid.get)),
        "density": float(min(ties_grid, key=ties_grid.get)),
        "task_dev": grid,
        "ties_dev": ties_grid,
        "layer": len(lm.layers) - 1,
    }


def test_merges(lm: LM, settings: dict, freeze: dict) -> list[dict]:
    a, b, x_a, x_b = prepare(lm)
    base = lm.layers[-1].weight
    protected = (
        merge(
            base.double(),
            a.double(),
            b.double(),
            x_a.double(),
            x_b.double(),
            settings["merge_ridge"],
        )
        - base.double()
    )
    deltas = [
        torch.zeros_like(a),
        a,
        b,
        (a + b) / 2,
        freeze["scale"] * (a + b),
        ties(a, b, freeze["density"]),
        protected.float(),
    ]
    test_a, test_b = [features(lm, name, "test") for name in "AB"]
    result = []
    with torch.no_grad():
        for arm, delta in zip(ARMS, deltas, strict=True):
            with lm.edited({freeze["layer"]: delta}):
                loss = lm.losses(anchors(False)[:48])
            result.append(
                {
                    "arm": arm,
                    "a": test_a.loss(lm, delta).item(),
                    "b": test_b.loss(lm, delta).item(),
                    "anchor_ppl": torch.exp(
                        torch.tensor(
                            sum(loss["nll"]) / sum(loss["tokens"]), dtype=torch.double
                        )
                    ).item(),
                }
            )
    print(result, flush=True)
    return result
