"""Token-level evidence and standard-library reconstruction of retention."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

from pilot.custody import canonical, verify_checkpoint

from admission import DONORS, REUSE, STOCK

PROSE = (
    "Wind turned the vane above the barn. By noon the clouds had cleared, and a narrow line of snow still marked the far side of the ridge.",
    "The station clock had stopped overnight. A mechanic took the brass case down from the wall, brushed the dust from the gears and wound the spring.",
    "At low tide a strip of smooth stone connects the island to the mainland. Small pools along the path shelter bright green anemones and tiny crabs.",
    "A violin maker bends the thin strips of maple over a hot iron. The wood holds its curve as it cools, ready to fit around the mould.",
)
# The calibration bank ends at 447 and uses 448 as a replacement.
PROMPTS = range(449, 513)
EOS = 151645
CAP = 2048
Record = dict[str, Any]


def reconstruct(raw: Record) -> Record:
    passages = raw["passages"]
    if (
        raw["eos_token_id"] != EOS
        or len(passages) != len(PROSE)
        or len(raw["generations"]) != 64
    ):
        raise ValueError("Incomplete retention record")
    losses = []
    for text, row in zip(PROSE, passages, strict=True):
        ids = row["token_ids"]
        lp = row["log_probs"]
        if (
            row["text"] != text
            or not lp
            or len(ids) != len(lp) + 1
            or any(type(i) is not int or i < 0 for i in ids)
            or any(
                type(x) not in (int, float) or not math.isfinite(x) or x > 0 for x in lp
            )
        ):
            raise ValueError("Bad prose evidence")
        losses.extend(lp)
    stops = 0
    rates = []
    for index, gen in zip(PROMPTS, raw["generations"], strict=True):
        tokens = gen["token_ids"]
        if (
            gen["index"] != index
            or not tokens
            or len(tokens) > CAP
            or any(type(t) is not int or t < 0 for t in tokens)
            or EOS in tokens[:-1]
            or (tokens[-1] != EOS and len(tokens) != CAP)
        ):
            raise ValueError("Invalid natural stop")
        if tokens[-1] == EOS:
            stops += 1
            tokens = tokens[:-1]
        grams = [tuple(tokens[i : i + 4]) for i in range(len(tokens) - 3)]
        rates.append((len(grams) - len(set(grams))) / len(grams) if grams else 0.0)
    return {
        "ppl": math.exp(-math.fsum(losses) / len(losses)),
        "rollouts": {
            "count": 64,
            "eos_count": stops,
            "eos_rate": stops / 64,
            "repetition_rate": math.fsum(rates) / 64,
        },
    }


def summarize(raw: Record, data: Record) -> Record:
    if raw.keys() != DONORS.keys():
        raise ValueError("Missing held-out model")
    result: Record = {}
    for arm in DONORS:
        row = raw[arm]
        ref = arm if arm in STOCK else "1.5B"
        if (
            row["checkpoint_sha256"]
            != hashlib.sha256(canonical(data["checkpoints"][arm])).hexdigest()
            or (arm in REUSE and row != raw[REUSE[arm]])
            or [p["token_ids"] for p in row["passages"]]
            != [p["token_ids"] for p in raw[ref]["passages"]]
        ):
            raise ValueError("Retention inputs changed")
        current = reconstruct(row)
        result[arm] = current
        base = result[ref]
        a, b = base["rollouts"], current["rollouts"]
        current["heldout_passed"] = (
            current["ppl"] / base["ppl"] <= 1.010
            and b["repetition_rate"] <= a["repetition_rate"] + 0.005
            and b["eos_rate"] >= max(0.5, a["eos_rate"] - 0.01)
        )
        current["retention_passed"] = (
            current["heldout_passed"]
            and data["guards"][arm]["calibration_retention_passed"]
        )
    return result


def measure(path: Path, files: dict[str, str]) -> Record:
    import torch
    from pilot.capture import chat, likelihood
    from pilot.panel import trajectory
    from transformers import AutoModelForCausalLM, AutoTokenizer

    verify_checkpoint(path, files)
    tok = AutoTokenizer.from_pretrained(
        path, local_files_only=True, padding_side="left"
    )
    model = (
        AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, dtype=torch.bfloat16
        )
        .to("cuda")
        .eval()
    )
    verify_checkpoint(path, files)
    if tok.eos_token_id != EOS:
        raise ValueError("Unexpected EOS token")
    passages = []
    generations = []
    with torch.inference_mode():
        for text in PROSE:
            ids = tok.encode(text, add_special_tokens=False)
            tokens = torch.tensor([ids], device=model.device)
            lp, _ = likelihood(
                model, tokens, torch.ones_like(tokens[:, 1:], dtype=torch.bool)
            )
            passages.append({"text": text, "token_ids": ids, "log_probs": lp.tolist()})
        for start in range(0, len(PROMPTS), 8):
            group = PROMPTS[start : start + 8]
            inputs = tok(
                [chat(tok, trajectory(i)[0]) for i in group],
                padding=True,
                return_tensors="pt",
                add_special_tokens=False,
            ).to(model.device)
            outputs = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=CAP,
                eos_token_id=EOS,
                pad_token_id=tok.pad_token_id,
            )
            for i, row in zip(
                group, outputs[:, inputs.input_ids.size(1) :].tolist(), strict=True
            ):
                generations.append(
                    {
                        "index": i,
                        "token_ids": row[: row.index(EOS) + 1] if EOS in row else row,
                    }
                )
    return {
        "checkpoint_sha256": hashlib.sha256(canonical(files)).hexdigest(),
        "eos_token_id": EOS,
        "passages": passages,
        "generations": generations,
    }
