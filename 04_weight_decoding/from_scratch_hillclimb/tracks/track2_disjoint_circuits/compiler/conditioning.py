"""Synthetic conditioning sequence generator strictly disjoint from evaluation benchmarks."""

from __future__ import annotations

import torch
from transformers import PreTrainedTokenizerBase


def build_disjoint_conditioning_batches(
    tokenizer: PreTrainedTokenizerBase,
    num_sequences: int = 96,
    seq_len: int = 32,
) -> torch.Tensor:
    """Generate deterministic multi-domain synthetic token sequences [num_sequences, seq_len]."""
    templates = [
        (
            "Thermodynamics lecture {k}: A closed cylinder holds {a} moles of monatomic gas "
            "at {b} kelvin; isothermal compression transfers {c} joules to the reservoir."
        ),
        (
            "def rolling_checksum_{k}(payload: list[int], modulus: int = {c}) -> int:\n"
            "    acc = {a}\n"
            "    for step, item in enumerate(payload):\n"
            "        acc = (acc * {b} + item + step) % modulus\n"
            "    return acc\n"
        ),
        (
            "Inventory problem {k}: Each pallet carries {a} cartons of {b} ceramic filters. "
            "If technicians install {c} filters today, compute how many filters remain."
        ),
        (
            "Geological survey {k}: Basalt core at depth {a} meters exhibits magnetic "
            "inclination {b} degrees and potassium-argon age {c} million years."
        ),
        (
            "Linear algebra note {k}: In an inner product space of dimension {a}, an "
            "orthonormal basis of {b} vectors spans a subspace whose projector has trace {b}."
        ),
        (
            "Cellular physiology {k}: Membrane transporter protein-{a} exchanges {b} sodium "
            "ions for potassium across the lipid bilayer every {c} milliseconds."
        ),
        (
            "Network telemetry {k}: Router cluster-{a} forwarded {b} packets with median "
            "round-trip latency {c} microseconds and zero checksum drops."
        ),
        (
            "Economic model {k}: When household propensity to save equals 0.{a} and capital "
            "depreciation equals 0.{b}, steady-state output per worker stabilizes near {c}."
        ),
    ]

    sequences: list[list[int]] = []
    idx = 0
    while len(sequences) < num_sequences and idx < num_sequences * 4:
        tmpl = templates[idx % len(templates)]
        text = tmpl.format(
            k=idx + 1,
            a=12 + (idx * 11) % 83,
            b=4 + (idx * 17) % 71,
            c=29 + (idx * 23) % 197,
        )
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        if len(token_ids) >= seq_len:
            sequences.append(token_ids[:seq_len])
        idx += 1

    if len(sequences) < num_sequences:
        raise RuntimeError(f"Generated only {len(sequences)} conditioning sequences (< {num_sequences}).")
    return torch.tensor(sequences, dtype=torch.long)
