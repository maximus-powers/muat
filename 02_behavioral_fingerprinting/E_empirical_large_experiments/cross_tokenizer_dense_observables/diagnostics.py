"""Panel distances and a matched flat versus shared forward benchmark."""

from __future__ import annotations

import json
import time
from typing import Any

import torch
from torch import Tensor

from bank import development
from runtime import (
    CHOICE,
    DEVICE,
    LEX,
    OTHERS,
    ROOT,
    SPAN,
    TEACHER,
    TREE,
    Batch,
    center,
    encode,
    forward,
    model,
    observe,
    panel,
    tokenizer,
)


def flat(m: Any, batch: Batch) -> tuple[Tensor, Tensor]:
    r, b, t = batch.ids.shape
    ids = batch.ids.reshape(r * b, t)
    roots = batch.roots.repeat_interleave(b, 0)
    valid = torch.arange(t, device=DEVICE) < batch.size[:, None]
    mask = torch.cat((batch.mask.repeat_interleave(b, 0), valid), 1)
    h = m.base_model(
        input_ids=torch.cat((roots, ids), 1),
        attention_mask=mask,
        position_ids=(mask.cumsum(1) - 1).clamp_min(0),
        use_cache=False,
    ).last_hidden_state[:, -t - 1 :]
    head = m.get_output_embeddings()
    logp = (
        head(h[:, :-1])
        .float()
        .log_softmax(-1)
        .gather(-1, ids.unsqueeze(-1))
        .squeeze(-1)
    )
    return logp.masked_fill(~valid, 0).sum(-1), head(
        h[torch.arange(len(ids), device=DEVICE), batch.size]
    )


def timing(m: Any, batch: Batch) -> dict[str, float]:
    ref, _ = flat(m, batch)
    got = forward(m, batch).logp
    values = {"max_abs_bf16_logp_gap": (ref - got).abs().max().item()}
    for label, fn in (("flat", flat), ("shared", forward)):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(20):
            fn(m, batch)
        torch.cuda.synchronize()
        values[label] = 20 * len(ref) / (time.perf_counter() - start)
    values["speedup"] = values["shared"] / values["flat"]
    return values


def describe(x: Tensor) -> dict[str, Any]:
    """Rows are roots. Compare split-half and cross-model centroid distances."""
    z = x.double()
    within = (
        (
            z.reshape(4, 16, 2, 4, -1)[:, :, 0].mean((1, 2))
            - z.reshape(4, 16, 2, 4, -1)[:, :, 1].mean((1, 2))
        )
        .square()
        .mean(1)
        .sqrt()
    )
    other = torch.pdist(z.mean(1)) / z.shape[-1] ** 0.5
    ranks = []
    for m in z:
        m = m - m.mean(0)
        w = torch.linalg.eigvalsh(m @ m.T).clamp_min(0)
        p = w / w.sum()
        ranks.append(float((-torch.special.xlogy(p, p).sum()).exp()))
    return {
        "effective_ranks": ranks,
        "mean_rank": sum(ranks) / len(ranks),
        "within_rms": within.mean().item(),
        "between_rms": other.mean().item(),
        "ratio": (other.mean() / within.mean()).item(),
        "pairwise": other.tolist(),
    }


@torch.inference_mode()
def main() -> None:
    if (ROOT / "dev_freeze_manifest.json").exists():
        raise FileExistsError("Development is frozen")
    items = development("probe")
    results: dict[str, Any] = {}
    rows: dict[str, list[Tensor]] = {k: [] for k in (CHOICE, LEX, TREE, SPAN)}
    for name in (TEACHER, *OTHERS):
        m = model(name)
        tok = tokenizer(name)
        lex = panel(name)
        parts: dict[str, list[Tensor]] = {k: [] for k in rows}
        for j in range(0, len(items), 8):
            batch = encode(tok, items[j : j + 8], 32)
            if j == 0 and name == TEACHER:
                results["timing"] = timing(m, batch)
            obs = observe(batch, lex, forward(m, batch))
            for k, v in obs.items():
                if k == LEX:
                    v = v.view(8, 32, -1).mean(1)
                parts[k].append((center(v) if k in (CHOICE, TREE) else v).cpu())
        for k, records in rows.items():
            records.append(torch.cat(parts[k]))
        del m
        print(name, flush=True)
    results.update({k: describe(torch.stack(v)) for k, v in rows.items()})
    print(results)
    (ROOT / "diagnostics.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
