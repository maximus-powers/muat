"""Matched greedy rollouts stop on the model's own EOS set."""

from __future__ import annotations

import gc
import json
import math
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import torch
from behavioral_algebra.pareto import evaluate_natural_stop_rollouts
from behavioral_fingerprinting.tikhonov_rosetta import format_probe_for_tokenizer

from upstream.harness import load

from .custody import HERE, encode, read
from .evidence import CAP, STOP_IDS, Row, passage_id, summarize


def retention(
    path: Path,
    prompts: list[str],
    *,
    reserved: tuple[list[int], list[str]] | None = None,
) -> Row:
    """Keep model allocations and the CUDA context in a short-lived process."""
    with TemporaryDirectory() as directory:
        result = Path(directory) / "retention.json"
        subprocess.run(
            [sys.executable, "-m", "qwen.retention", str(path.resolve()), str(result)],
            cwd=HERE,
            input=encode({"prompts": prompts, "reserved": reserved}),
            check=True,
        )
        return read(result)


@torch.inference_mode()
def measure(
    path: Path,
    prompts: list[str],
    *,
    reserved: tuple[list[int], list[str]] | None = None,
) -> Row:
    model, tok = load(path)
    try:
        return rollouts_and_losses(model, tok, prompts, reserved)
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


def rollouts_and_losses(
    model: Any,
    tok: Any,
    prompts: list[str],
    reserved: tuple[list[int], list[str]] | None,
) -> Row:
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
    if reserved is not None:
        ids, prose = reserved
        if sorted(stops) != STOP_IDS or len(ids) != len(prompts) or len(ids) != 64:
            raise ValueError("Changed reserved generation settings")
        passages = passage_losses(model, tok, prose)
    else:
        ppl = perplexity(model, tok)
    for start in range(0, len(prompts), 8):
        texts = prompts[start : start + 8]
        chat = tok(
            [format_probe_for_tokenizer(tok, s) for s in texts],
            padding=True,
            add_special_tokens=False,
            return_tensors="pt",
        ).to("cuda")
        output = model.generate(
            **chat, max_new_tokens=CAP, do_sample=False, pad_token_id=tok.pad_token_id
        )
        for row in output[:, chat.input_ids.size(1) :].tolist():
            stop = next((j for j, v in enumerate(row) if v in stops), None)
            rows.append(row if stop is None else row[: stop + 1])
    if reserved is not None:
        rollouts = [
            {"prompt_id": i, "token_ids": t} for i, t in zip(ids, rows, strict=True)
        ]
        return dict(
            stop_ids=sorted(stops),
            rollouts=rollouts,
            passages=passages,
            **summarize(rollouts, passages),
        )
    rows = [[min(stops) if t in stops else t for t in row] for row in rows]
    return dict(
        ppl=ppl,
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


@torch.inference_mode()
def perplexity(model: Any, tok: Any) -> float:
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    prose = (
        Path(__file__)
        .resolve()
        .parents[1]
        .joinpath("prose.txt")
        .read_text()
        .splitlines()
    )
    batch = tok(prose, add_special_tokens=False, padding=True, return_tensors="pt").to(
        "cuda"
    )
    labels = batch.input_ids.masked_fill(batch.attention_mask.cumsum(1) <= 1, -100)
    loss = float(model(**batch, labels=labels, use_cache=False).loss)
    return math.exp(loss)


@torch.inference_mode()
def passage_losses(model: Any, tok: Any, prose: list[str]) -> list[Row]:
    """Score the next token within each passage, excluding padding and its first token."""
    batch = tok(prose, add_special_tokens=False, padding=True, return_tensors="pt").to(
        model.device
    )
    labels = batch.input_ids.masked_fill(batch.attention_mask.cumsum(1) <= 1, -100)[
        :, 1:
    ]
    logits = model(**batch, use_cache=False).logits[:, :-1].float()
    losses = torch.nn.functional.cross_entropy(
        logits.transpose(1, 2), labels, reduction="none"
    )
    rows = []
    for text, loss, targets in zip(prose, losses, labels, strict=True):
        count = int((targets != -100).sum())
        if count < 1:
            raise ValueError("Empty passage")
        nll = float(loss.double().sum())
        rows.append(
            {
                "sha256": passage_id(text),
                "nll_sum": nll,
                "token_count": count,
                "ppl": math.exp(nll / count),
            }
        )
    return rows


if __name__ == "__main__":
    request = json.load(sys.stdin)
    result = measure(Path(sys.argv[1]), **request)
    with Path(sys.argv[2]).open("xb") as handle:
        handle.write(encode(result))
