"""Controlled check using the installed distribution."""

import argparse
import json
from pathlib import Path

import torch
from weight_decoding.adapter_losses import effective_update_mse_lowrank


def run(rank: int, width: int, seed: int) -> None:
    rng = torch.Generator().manual_seed(seed)
    a, b, target_a, target_b = [
        torch.randn(shape, generator=rng)
        for shape in ((rank, width), (width, rank), (rank, width), (width, rank))
    ]
    expected = ((b @ a - target_b @ target_a) ** 2).mean()
    observed = effective_update_mse_lowrank(a, b, target_a, target_b)
    torch.testing.assert_close(observed, expected)
    print(f"Factorized and dense update MSE agree at {observed.item():.6f}.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "weight-decoding/configs/adapter_reconstruction.json",
    )
    run(**json.loads(cli.parse_args().config.read_text()))
