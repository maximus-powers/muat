"""Matched greedy rollouts stop on the model's own EOS set."""

from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from behavioral_algebra.pareto import evaluate_natural_stop_rollouts
from behavioral_fingerprinting.tikhonov_rosetta import format_probe_for_tokenizer

from upstream.harness import load


@torch.inference_mode()
def retention(path: Path, prompts: list[str]) -> dict[str, Any]:
    model, tok = load(path)
    if len(set(prompts)) < 64 or not tok.chat_template:
        raise ValueError("Insufficient calibration")
    model.cuda()
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    eos = model.generation_config.eos_token_id
    stops = {eos} if isinstance(eos, int) else set(eos)
    if not stops:
        raise ValueError("Missing stop")
    rows = []
    prose = (
        Path(__file__)
        .resolve()
        .parents[1]
        .joinpath("prose.txt")
        .read_text()
        .splitlines()
    )
    nll = 0.0
    count = 0
    for start in range(0, len(prompts), 8):
        texts = prompts[start : start + 8]
        if start == 0:
            batch = tok(
                prose, add_special_tokens=False, padding=True, return_tensors="pt"
            ).to("cuda")
            labels = batch.input_ids.masked_fill(
                batch.attention_mask.cumsum(1) <= 1, -100
            )
            size = int((labels != -100).sum())
            nll += float(model(**batch, labels=labels, use_cache=False).loss) * size
            count += size
        chat = tok(
            [format_probe_for_tokenizer(tok, s) for s in texts],
            padding=True,
            add_special_tokens=False,
            return_tensors="pt",
        ).to("cuda")
        output = model.generate(
            **chat, max_new_tokens=1536, do_sample=False, pad_token_id=tok.pad_token_id
        )
        for row in output[:, chat.input_ids.size(1) :].tolist():
            stop = next((j for j, v in enumerate(row) if v in stops), None)
            rows.append(row if stop is None else row[:stop] + [min(stops)])
    return dict(
        ppl=math.exp(nll / count),
        **asdict(evaluate_natural_stop_rollouts(rows, eos_token_id=min(stops))),
    )


def admitted(base: dict[str, Any], arm: dict[str, Any]) -> bool:
    return bool(
        base["count"] == arm["count"] >= 64
        and 0 < arm["ppl"] / base["ppl"] <= 1.010
        and 0 <= arm["repetition_rate"] <= min(1.0, base["repetition_rate"] + 0.01)
        and 1 >= base["eos_rate"] >= 0.5
        and 1 >= arm["eos_rate"] >= max(0.5, base["eos_rate"] - 0.01)
    )
