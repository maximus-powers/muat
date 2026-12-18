"""Teacher-forced cross-vocabulary response capture and donor admission."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

from banks import read
from donors import admitted, gap_row, load, prompt_ids
from headroom import panel
from weights import ROOT

SPECIALISTS = ("tiny", "reason-3B", "dra-3B", "math-7B", "llama", "mistral")


def evidence(key: str) -> dict[str, float]:
    path = ROOT / f"traces-{key}.json"
    return gap_row(json.loads(path.read_text()))


def report() -> None:
    gaps = read("frontier_gaps.json")
    for file in sorted(ROOT.glob("traces-*.json")):
        key = file.stem.removeprefix("traces-")
        gaps[key] = evidence(key)
    if set(gaps) != set(read("models.json")) - {"3B", "7B"}:
        raise ValueError("Incomplete donor inventory")
    accepted = [key for key in sorted(gaps) if admitted(gaps[key])]
    if not set(SPECIALISTS) <= set(accepted):
        raise ValueError("Specialist failed")
    print(accepted)
    Path("eligibility.json").write_text(
        json.dumps({"admitted": accepted, "gaps": gaps}, sort_keys=True, indent=2)
        + "\n"
    )


@torch.inference_mode()
def capture(key: str) -> None:
    if key not in ("3B", "7B") and (
        key not in SPECIALISTS or not admitted(evidence(key))
    ):
        raise ValueError("Unscreened donor")
    model, tok = load(key)
    values = {}
    for name in ("X_fit", "P_select"):
        rows = panel(name)
        scores = []
        for start in range(0, len(rows), 8):
            batch = rows[start : start + 8]
            questions = [prompt_ids(tok, p) for _, _, p, _ in batch]
            answers = [tok.encode(a, add_special_tokens=False) for _, _, _, a in batch]
            full = [
                torch.tensor(a + b, device="cuda")
                for a, b in zip(questions, answers, strict=True)
            ]
            ids = torch.nn.utils.rnn.pad_sequence(
                full, batch_first=True, padding_value=tok.eos_token_id
            )
            h = model.model(ids, use_cache=False).last_hidden_state
            for i, (q, a) in enumerate(zip(questions, answers, strict=True)):
                logits = model.lm_head(h[i, len(q) - 1 : len(q) + len(a) - 1]).float()
                nll = torch.nn.functional.cross_entropy(
                    logits, torch.tensor(a, device="cuda"), reduction="sum"
                )
                scores.append(-float(nll) / len(batch[i][-1].encode()))
        values[name] = scores
    (ROOT / f"capture-{key}.json").write_text(json.dumps(values, allow_nan=False))
    print(key, {n: len(v) for n, v in values.items()})


if __name__ == "__main__":
    if len(sys.argv) == 1:
        report()
    else:
        capture(sys.argv[1])
