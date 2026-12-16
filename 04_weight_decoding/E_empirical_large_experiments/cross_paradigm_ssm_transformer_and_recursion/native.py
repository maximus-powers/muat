"""Materialize standalone weights and compare native logits with the reduced calculation."""

from __future__ import annotations

import gc
import json
import math
from typing import Any

from safetensors.torch import load_file

from benchmark import anchors, development
from develop import RESULTS, dump
from runtime import CLAIM, STATE, metal, torch
from solve import VAL, Bank, logits
from stream import download, evict, inputs, native, parts, tokenizer


@torch.no_grad()
def apply_weights(model: Any, edit: Bank, lex: torch.Tensor) -> None:
    """Fold both factors into parameters. Untie output to preserve input embeddings."""
    _, proj, _ = parts(model)
    if (
        model.lm_head.weight.data_ptr()
        == model.get_input_embeddings().weight.data_ptr()
    ):
        model.lm_head.weight = torch.nn.Parameter(
            model.lm_head.weight.detach().clone(), requires_grad=False
        )
    model.config.tie_word_embeddings = False
    proj.weight.add_((edit["left"] @ edit["right"]).T.to(proj.weight))
    head = model.lm_head.weight
    head.index_add_(
        0, lex.to(head.device), (edit["read"] @ edit["write"]).T.contiguous().to(head)
    )


@torch.inference_mode()
def check(key: str) -> dict[str, dict[str, float]]:
    data = load_file(STATE / f"{key}.safetensors")
    tok = tokenizer(key)
    rows = development()[192:]
    seq = inputs(tok, data["lex"].tolist(), rows, False)
    for text in anchors():
        ids = tok.encode(text, add_special_tokens=False)
        seq.append((ids, list(range(len(ids) - 1))))
    order = sorted(range(len(rows)), key=lambda i: len(seq[i][0])) + list(
        range(len(rows), len(seq))
    )
    batches = []
    for start in range(0, len(order), 32):
        ids = order[start : start + 32]
        width = max(len(seq[i][0]) for i in ids)
        tokens = torch.tensor(
            [seq[i][0] + [0] * (width - len(seq[i][0])) for i in ids], device="mps:0"
        )
        where = torch.tensor(
            [j * width + p for j, i in enumerate(ids) for p in seq[i][1]],
            device=tokens.device,
        )
        batches.append((tokens, where))
    model = native(key, download(key))
    base, proj, _ = parts(model)
    original = proj.weight.clone()
    head = model.lm_head.weight.clone()
    results: dict[str, dict[str, float]] = {}
    baseline = 0.0
    for row in json.loads((RESULTS / f"validation_{key}.json").read_text()):
        edit = load_file(STATE / row["file"])
        proj.weight.copy_(original)
        model.lm_head.weight.copy_(head)
        apply_weights(model, edit, data["lex"])
        outputs = []
        anchor_scores = []
        for j, (tokens, where) in enumerate(batches):
            h = (
                base(input_ids=tokens, use_cache=False)
                .last_hidden_state.flatten(0, 1)
                .index_select(0, where)
            )
            if j < 6:
                outputs.append(
                    (h @ model.lm_head.weight[data["lex"].to(h.device)].T).cpu()
                )
            else:
                anchor_scores.append(model.lm_head(h).cpu())
        actual = (
            torch.cat(outputs)
            .reshape(192, 2, -1)[torch.argsort(torch.tensor(order[:192]))]
            .flatten(0, 1)
        )
        expected = logits(data, edit, torch.arange(VAL, VAL + 384))
        err = float((actual - expected).abs().max())
        nll = float(
            torch.nn.functional.cross_entropy(torch.cat(anchor_scores), data["labels"])
        )
        if not results:
            baseline = nll
        ratio = math.exp(nll - baseline)
        flips = int((actual[::2, :10].argmax(1) != expected[::2, :10].argmax(1)).sum())
        print(row["file"], err, ratio, flips, flush=True)
        torch.testing.assert_close(actual.double(), expected, atol=0.01, rtol=0.001)
        if flips or ratio > 1.01 or abs(ratio - row["anchor_ratio"]) > 0.0001:
            raise ValueError("Native prediction or anchor mismatch")
        results[row["file"]] = {
            "max_abs_logit_difference": err,
            "native_anchor_ratio": ratio,
            "digit_disagreements": flips,
        }
    return results


def audit(key: str) -> None:
    if CLAIM.exists():
        raise RuntimeError("Development closed")
    with metal():
        try:
            dump(RESULTS / f"validation_native_{key}.json", check(key))
        finally:
            evict(key)
            gc.collect()


if __name__ == "__main__":
    for key in ("mamba", "smol"):
        audit(key)
