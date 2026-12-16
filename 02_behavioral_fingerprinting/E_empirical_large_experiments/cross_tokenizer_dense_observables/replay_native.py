"""Check both primary arms using the original four-choice scorer on validation."""

from __future__ import annotations

import json

import torch
from behavioral_fingerprinting.rosetta_probes import Probe
from behavioral_fingerprinting.scoring import score_sequences

from bank import development
from evaluation import anchor_ppl, merge, receiver
from runtime import CHOICE, RECEIVER, ROOT, tokenizer


@torch.inference_mode()
def main() -> None:
    run = json.loads((ROOT / "validation.json").read_text())
    data = json.loads((ROOT / "components.json").read_text())
    items = development("val")
    probes = [Probe(i.uid, i.domain, i.prompt, i.choices[:4]) for i in items]
    m = receiver()
    tok = tokenizer(RECEIVER)
    original = m.get_output_embeddings().weight.clone()
    ref = anchor_ppl(m)
    for arm in (CHOICE, run["selected"]):
        entry = run["table"][arm]
        merge(m, original, arm, entry["scale"])
        ratio = anchor_ppl(m) / ref
        actual = -score_sequences(m, tok, probes, batch_size=16)
        expected = torch.tensor([r["receiver"] for r in data[arm]])
        gap = (actual - expected).abs().max().item()
        flips = int((actual.argmax(1) != expected.argmax(1)).sum())
        print(
            arm,
            "max byte score gap",
            gap,
            "decision changes",
            flips,
            "anchor ratio",
            ratio,
        )
        if gap > 1e-4 or flips or ratio > 1.01 or abs(ratio - entry["ratio"]) > 1e-5:
            raise ValueError("Native replay mismatch")


if __name__ == "__main__":
    main()
