"""Single-use evaluation. Invoke as a module only after explicit authorization."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from safetensors.torch import load_file
from torch import Tensor

from benchmark import _generate, allocation
from develop import ACTIVE, RESULTS, SINGLE, dump, metrics, targets
from runtime import CLAIM, MODELS, STATE, digest, torch
from score_frozen import BINDING, verify
from solve import kl, logits


def claim_once(path: Path, authorized: bool, binding: str) -> None:
    if not authorized:
        raise PermissionError("Explicit Stage 2 authorization required")
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x") as file:
        file.write(binding + "\n")
        file.flush()
        os.fsync(file.fileno())


def bootstrap(values: Tensor) -> dict[str, float]:
    if values.shape != (256,) or not torch.isfinite(values).all():
        raise ValueError("Expected 64 paired differences per domain")
    rng = torch.Generator().manual_seed(81731)
    draw = (
        torch.randint(64, (10000, 4, 64), generator=rng)
        + 64 * torch.arange(4)[None, :, None]
    )
    means = values.double()[draw].mean((1, 2))
    return {
        "estimate": float(values.double().mean()),
        "lower": float(torch.quantile(means, 0.025 / 2)),
    }


def evaluate(authorized: bool) -> None:
    verify()
    claim_once(CLAIM, authorized, digest(BINDING))
    from stream import extract

    directory = STATE / "stage2"
    directory.mkdir()
    rows = [_generate(i) for i in allocation()[3]]
    answers = torch.tensor([a for _, a in rows])
    words = json.loads((STATE / "lexicon.json").read_text())
    emissions = {}
    for key in MODELS:
        path = directory / f"{key}.safetensors"
        extract(key, words, rows, path, False)
        emissions[key] = load_file(path)["logits"]
    secondary = {}
    scores = {}
    for key in ("mamba", "smol"):
        data = load_file(directory / f"{key}.safetensors")
        goals = targets(key, emissions)
        for arm in json.loads((RESULTS / f"validation_{key}.json").read_text()):
            if not 0 < arm["anchor_ratio"] <= 1.01:
                raise ValueError("Anchor gate failed")
            edit = load_file(STATE / arm["file"])
            pred = logits(data, edit, torch.arange(512))
            target = goals[arm["target"]].double()
            secondary[arm["file"]] = metrics(pred, target, answers)
            if key == "mamba" and arm["target"] == "coder":
                correct = (pred[::2, :10].argmax(1) == answers).double()
                loss = kl(target, pred).reshape(256, 2).mean(1)
                scores[arm["arm"]] = (correct, loss)
    a = scores["compile"][0] - scores["unmodified_mamba_370m"][0]
    b = scores[SINGLE][1] - scores[ACTIVE + "3"][1]
    dump(
        directory / "outcome.json",
        {
            "A": bootstrap(a),
            "B": bootstrap(b),
            "B_accuracy": float((scores[ACTIVE + "3"][0] - scores[SINGLE][0]).mean()),
            "all": secondary,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--authorize-stage-2", action="store_true")
    evaluate(parser.parse_args().authorize_stage_2)
