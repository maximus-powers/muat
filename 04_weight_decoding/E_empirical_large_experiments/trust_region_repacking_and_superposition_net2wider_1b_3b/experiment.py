"""Development on open splits. No reserved evaluation entry point here."""

from __future__ import annotations

from typing import Any

import torch

from adapt import Edited, covariance, rank, train
from algebra import allocation
from analysis_plan import ARMS
from measure import evaluate, ppl
from panel import pairs, project
from storage import BASE, ROOT, load


def install(
    model: Any, indices: list[torch.Tensor], widths: list[int], name: str
) -> list[Edited]:
    blocks = []
    for layer, idx, width in zip(model.model.layers, indices, widths, strict=True):
        edit = Edited(layer.mlp, idx, width, name == "ColdZero-Widening")
        blocks.append(edit)
        layer.mlp = edit
    return blocks


def reset(model: Any) -> None:
    for layer in model.model.layers:
        layer.mlp = layer.mlp.base


def restore(model: Any, name: str) -> None:
    records = torch.load(
        ROOT / "fits" / f"{name}.pt", map_location="cuda", weights_only=True
    )
    blocks = install(
        model,
        [r["index"] for r in records],
        [r["append"].size(1) for r in records],
        name,
    )
    for b, record in zip(blocks, records, strict=True):
        b.restore(record)


def development() -> dict[str, Any]:
    model, tok = load(BASE)
    if len(model.model.layers) != 24 or model.config.hidden_size != 2048:
        raise ValueError("Receiver mismatch")
    bank = torch.load(
        ROOT / "fits/consensus.pt", map_location="cuda", weights_only=True
    )
    if bank.shape != (2, 192, 4):
        raise ValueError("Teacher bank")
    scores, indices = rank(model, tok)
    order = sorted(range(24), key=scores.__getitem__, reverse=True)
    print("probe order", order, flush=True)
    metrics = covariance(model, tok)
    ids = tok(pairs("probe")[0].problem(), return_tensors="pt").input_ids.cuda()
    ref = model(ids).logits.detach()
    with torch.no_grad():
        for name in ARMS[1:]:
            for block in install(model, indices, allocation(order, name), name):
                block.apply_scale(0.0)
            error = float((model(ids).logits - ref).abs().max())
            print(name, "probe drift", error, flush=True)
            if error > 1e-5:
                raise ValueError("Initial drift")
            reset(model)
    output = {ARMS[0]: evaluate(model, tok, "validation")}
    base: float = output[ARMS[0]]["general"]
    print("Base", base, flush=True)
    ledger = {}
    for name in ARMS[1:]:
        widths = allocation(order, name)
        blocks = install(model, indices, widths, name)

        def scale(alpha: float, blocks: list[Edited] = blocks) -> float:
            for b in blocks:
                b.apply_scale(alpha)
            return ppl(model, tok, "cal") / base

        scale(0)
        with torch.no_grad():
            drift = float((model(ids).logits - ref).abs().max())
        print(name, "initial drift", drift, flush=True)
        if drift > 1e-5:
            raise ValueError("Drift")
        for b in blocks:
            b.cached = None
        trusted = name != ARMS[1]
        tokens = train(model, tok, blocks, metrics, bank.mean(0), trusted)
        alpha = project(scale) if trusted else 1.0
        ratio = scale(alpha)
        if trusted and ratio > 1.007:
            raise ValueError("Calibration")
        states = [b.state() for b in blocks]
        torch.save(states, ROOT / "fits" / f"{name}.pt")
        ledger[name] = {
            "added_bytes": sum(r["append"].nbytes for r in states),
            "alpha": alpha,
            "drift": drift,
            "widths": widths,
            "padded_tokens": tokens,
        }
        reset(model)
        restore(model, name)
        output[name] = evaluate(model, tok, "validation")
        if abs(output[name]["general"] / base - ratio) > 1.0e-6:
            raise ValueError("Reload mismatch")
        print(name, alpha, ratio, tokens, flush=True)
        reset(model)
    return {
        "validation_paired_vectors": output,
        "training": {
            "ledger": ledger,
            "load": scores,
            "order": order,
            "device": torch.cuda.get_device_name(),
            "teacher_top1": [
                sum(
                    q.finals[i] == q.final
                    for i, q in zip(t.argmax(1).tolist(), pairs("fit"), strict=True)
                )
                for t in bank
            ],
        },
    }
