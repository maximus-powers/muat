"""Exploratory equal-information check after selection. No parameter updates."""

import json

import torch

from bakeoff import construct, panels
from common import RESULTS, STATE, kl, save
from corpus import batch
from teachers import load
from trunk import predict


@torch.no_grad()
def main() -> None:
    rows = json.loads((RESULTS / "validation.json").read_text())
    arm = rows["HybridTrunk-AnalyticReadout"]["trunk"]
    net = construct(arm)
    net.load_state_dict(torch.load(STATE / (arm + ".pt"), weights_only=True))
    net.eval()
    panel = torch.cat(panels())
    x = batch(24, 0, 96)[:, :-1]
    scores = []
    for i in range(64, 80):
        model = load(STATE / f"teacher{i}.pt")
        target = predict(x, model)
        generated = net(panel, predict(panel, model))
        scores.append(float(kl(target, predict(x, generated)).mean()))
    save(
        RESULTS / "expanded_panel.json",
        {"trunk": arm, "paired": scores, "kl": sum(scores) / len(scores)},
    )
    print(sum(scores) / len(scores))


if __name__ == "__main__":
    main()
