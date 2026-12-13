"""Controlled check using the installed distribution."""

import argparse
import json
from pathlib import Path

from behavioral_fingerprinting.concepts import concept_fingerprint
import torch


def run(n_concepts: int, per_class: int, n_outputs: int, seed: int) -> None:
    rng = torch.Generator().manual_seed(seed)
    logits = torch.randn(n_concepts * per_class, n_outputs, generator=rng)
    reference = concept_fingerprint(logits, n_concepts, per_class)
    reordered = concept_fingerprint(logits.flip([1]), n_concepts, per_class)
    torch.testing.assert_close(reference, reordered)
    print(f"{n_concepts} concept fingerprints agree after an output permutation.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "behavioral-fingerprinting/configs/output_permutation.json",
    )
    run(**json.loads(cli.parse_args().config.read_text()))
