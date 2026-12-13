"""Controlled check using the installed distribution."""

import argparse
import json
from pathlib import Path

import torch
from weight_editing.projection import project


def run(spectrum: list[float], threshold: float) -> None:
    eigenvalues = torch.tensor(spectrum, dtype=torch.float64)
    projection, rank = project(torch.diag(eigenvalues), threshold)
    expected = torch.diag((eigenvalues < threshold).to(eigenvalues.dtype))
    torch.testing.assert_close(projection, expected)
    torch.testing.assert_close(projection @ projection, projection)
    print(f"The edit projector retains {rank} of {len(spectrum)} planted directions.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "weight-editing/configs/preserved_subspace.json",
    )
    run(**json.loads(cli.parse_args().config.read_text()))
