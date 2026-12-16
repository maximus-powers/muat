"""Vector construction shared by development and the one-use scorer."""

from __future__ import annotations

import gc
from typing import Any

import torch
from torch import Tensor

from arms import ARMS, Graph, key_inputs
from capture import BASE, HERE, NAMES, ROOT, batch, load, score
from fluency import fluency
from panel import DOMAINS, Question, generate
from routing import captures, chain, fused, labels, predict


def record(
    data: dict[str, Any], name: str, rows: list[Question], pred: tuple[Tensor, Tensor]
) -> None:
    gold, mid = labels(rows)
    answer, branch = pred
    data["correct"][name] = (answer == gold).int().tolist()
    data["mid"][name] = (branch == mid).int().tolist()


def cohort(rows: list[Question], raw: Tensor, fit: dict[str, Tensor]) -> dict[str, Any]:
    data: dict[str, Any] = {"correct": {}, "mid": {}, "prose": {}, "domain": {}}
    for j, name in enumerate(NAMES):
        pred = predict(rows, raw[0, :, j])
        record(data, f"donor{j}", rows, pred)
        truth = torch.tensor([q.gold for q in rows])
        hits = raw[0, :, j].argmax(-1) == truth
        data["domain"][name] = {
            key: float(
                hits[[i for i, q in enumerate(rows) if q.domain == d and q.family < 40]]
                .double()
                .mean()
            )
            for d, key in enumerate(DOMAINS)
        }
    y, route = fused(rows, raw, fit)
    record(data, "lcb", rows, predict(rows, y))
    for shuffle, name in ((False, "handoff"), (True, "shuffled")):
        final, mid, pair = chain(rows, raw[0], route, shuffle)
        if not shuffle:
            data["changed_donors"] = int((pair[:, 0] != pair[:, 1]).sum())
        truth, branches = labels(rows)
        data["correct"][name] = (final == truth.chunk(2)[1]).int().tolist()
        data["mid"][name] = (mid == branches).int().tolist()
    record(data, "base", rows, predict(rows, raw[0, :, NAMES.index(BASE)]))
    return data


def collect(split: str, *, claimed: bool = False) -> dict[str, Any]:
    rows = generate(split, claimed=claimed)
    if split == "validation":
        raw = captures(split)
    elif claimed and split == "heldout":
        outputs = []
        for name in NAMES:
            model, tok = load(name)
            outputs.append(
                torch.stack([score(model, tok, rows, o) for o in (False, True)])
            )
            del model
            gc.collect()
            torch.cuda.empty_cache()
        raw = torch.stack(outputs, 2)
    else:
        raise PermissionError
    data = cohort(
        rows, raw, torch.load(ROOT / "router.pt", weights_only=True, map_location="cpu")
    )
    model, tok = load(BASE)
    data["prose"]["base"] = fluency(model, tok, split, claimed=claimed)
    for arm in ARMS:
        g = Graph(model, tok, arm, False)
        g.parts[arm].load_state_dict(
            torch.load(ROOT / f"{arm}.pt", map_location="cuda", weights_only=True),
            strict=True,
        )
        record(data, arm, rows, predict(rows, score(model, tok, rows)))
        data["prose"][arm] = fluency(model, tok, split, g, claimed=claimed)
        if arm in ("contrastive", "cosine"):
            module: Any = g.parts[arm]
            with torch.no_grad():
                prompts = batch(tok, [q.prompt for q in rows])[0]
                gates = module["router"](key_inputs(model, prompts))
                data["prose"][arm]["task_fires"] = int(gates.any(1).sum())
                data["prose"][arm]["task_total"] = len(rows)
                data["prose"][arm]["expert_counts"] = (gates > 0).sum(0).tolist()
        if split == "validation":
            print(arm, data["prose"][arm], flush=True)
        g.close()
        del g
        gc.collect()
    return data


if __name__ == "__main__":
    import json

    from analysis_plan import report, summarize

    dev = collect("validation")
    summary = summarize(dev, 6, bootstrap=True)
    results = HERE / "results"
    for key, payload in (("paired_vectors", dev), ("summary", summary)):
        (results / f"validation_{key}.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n"
        )
    (results / "validation_report.md").write_text(report(summary, validation=True))
    print(report(summary, validation=True))
