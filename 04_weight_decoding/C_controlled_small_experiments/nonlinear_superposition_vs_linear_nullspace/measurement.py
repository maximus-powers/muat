"""Produce a paired row per teacher without using fresh inputs for fitting."""

from typing import Any
import torch
from torch import Tensor
from torch.nn import functional as F
from blocks import BASES, GRID, D, H, Cohort, World, block, features, unit, unpack
from generators import generate, load_model, distill
from linear import edits, RANKS

Row = dict[str, Any]


def metrics(pred: Tensor, y: Tensor, ref: Tensor) -> dict[str, float]:
    error = (pred.double() - y.double()).square().mean(-1)
    bg, task = error.chunk(2)
    kl = F.kl_div(
        pred.double().log_softmax(-1), y.double().softmax(-1), reduction="batchmean"
    )
    return dict(
        mse=float(error.mean()),
        task=float(task.mean()),
        background=float(bg.mean()),
        kl=float(kl),
        drift=float((pred - ref).chunk(2)[0].square().mean()),
    )


def orientation(w: Tensor, keys: Tensor) -> dict[str, float]:
    axes = unit(unpack(w)[4].T)
    cosine = axes @ axes.T - torch.eye(H)
    matches = keys @ axes.T
    return dict(
        gate_rms_cosine=float((cosine.square().sum() / (H * (H - 1))).sqrt()),
        mean_best_task_cosine=float(matches.max(1).values.mean()),
        distinct_best_gates=float(matches.argmax(1).unique().numel()),  # type: ignore[no-untyped-call]
    )


def measure(
    data: Cohort, state: Row, choice: dict[str, str] | None = None
) -> list[Row]:
    clean = load_model(state["clean"], False)
    delta = load_model(state["delta"], True)
    n = len(data.ids)
    swap = torch.arange(n) ^ 1
    weights = {
        "clean": generate(clean, data),
        "mean": generate(clean, data, override=state["mean"].expand_as(data.target)),
        "shuffled": generate(clean, data, override=(data.target - data.probes)[swap]),
    }
    weights.update(
        {"delta_" + name: generate(delta, data, i) for i, name in enumerate(BASES)}
    )
    weights.update({f"scratch_{k}": w for k, w in distill(data).items()})
    rows: list[Row] = []
    for j, seed in enumerate(data.ids):
        cell = j // (n // len(GRID))
        m, s = GRID[cell]
        x, p, y = data.fresh[j], data.probes[j], data.truth[j]
        if int(torch.linalg.matrix_rank(x[: len(x) // 2])) != D:
            raise ValueError("Background lost rank")
        clean_p = block(weights["clean"][j], p)
        base = data.retained[j]
        candidates = {}
        for i, name in enumerate(BASES[:4]):
            if choice and not choice[str(m)].startswith("linear_" + name + "_"):
                continue
            path = edits(base[i], p, data.target[j], clean_p)
            for rank, v in path.items():
                key = f"linear_{name}_{rank}"
                if choice is None or key == choice[str(m)]:
                    candidates[key] = v
        all_weights = {key: w[j] for key, w in weights.items()} | candidates
        predictions = block(torch.stack(list(all_weights.values())), x)
        scores = {}
        for key, pred in zip(all_weights, predictions, strict=True):
            ref_index = BASES.index(key[6:]) if key.startswith("delta_") else 0
            if key in candidates:
                ref_index = BASES.index(key[7:].rsplit("_", 1)[0])
            scores[key] = metrics(pred, y, block(base[ref_index], x))
        diagnostics = {}
        for i, name in enumerate(BASES[:4]):
            ref = block(base[i], x)
            p_ref = block(base[i], p)
            diagnostics[name] = {
                "clean_drift": float(
                    (block(weights["clean"][j], x) - ref).chunk(2)[0].square().mean()
                ),
                "cap": float((clean_p - p_ref).chunk(2)[0].square().mean()),
            }
            if i:
                pre = features(base[i], x)[3]
                positive = pre >= 2
                diff = (F.silu(16 * pre) / 16 - F.silu(pre)).abs()
                diagnostics[name].update(
                    tail_count=float(positive.sum()),
                    tail_max=float(diff[positive].max()) if positive.any() else 0.0,
                    gate_rescale_mse=float(
                        (block(base[i + 3], x) - ref).square().mean()
                    ),
                    up_rescale_mse=float((block(base[i + 6], x) - ref).square().mean()),
                )
        for key, v in candidates.items():
            idx = BASES.index(key[7:].rsplit("_", 1)[0])
            drift = float(
                (block(v, p) - block(base[idx], p)).chunk(2)[0].square().mean()
            )
            scores[key]["probe_drift"] = drift
            if drift > diagnostics[BASES[idx]]["cap"] + 1e-5:
                raise ValueError("Infeasible edit")
        rows.append(
            dict(
                seed=seed,
                partner=data.ids[int(swap[j])],
                m=m,
                s=s,
                scores=scores,
                diagnostics=diagnostics,
                orientation=orientation(weights["clean"][j], World.make(cell).keys),
            )
        )
    return rows


def select(rows: list[Row]) -> dict[str, str]:
    keys = [f"linear_{name}_{rank}" for name in BASES[:4] for rank in RANKS]
    return {
        str(m): min(
            keys, key=lambda k: sum(r["scores"][k]["mse"] for r in rows if r["m"] == m)
        )
        for m, _ in GRID
    }
