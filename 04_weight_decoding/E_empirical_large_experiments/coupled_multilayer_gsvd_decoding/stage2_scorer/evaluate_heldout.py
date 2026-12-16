"""Single-writer confirmation. Require the independently retained binding digest."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from baseline import install_prior
from fit import merge, route
from integrity import sha, verify
from protocol import CLAIM, ROOT, STATE, bench, commitments, models, partition, score

Rows = dict[str, Tensor]


def claim_once(lock: Path, binding: str, work: Callable[[], Rows]) -> None:
    with lock.open("x") as handle:
        handle.write(binding + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    # Any exception consumes the only attempt.
    data = work()
    save_file(
        {key: v.contiguous().clone() for key, v in data.items()},
        lock.parent / "paired.safetensors",
    )


def adjust(differences: Tensor, clusters: Tensor, passed: bool) -> float:
    if not passed:
        return 1.0
    grouped = torch.zeros(int(clusters.max()) + 1, dtype=torch.double)
    grouped.scatter_add_(0, clusters, differences.double())
    generator = torch.Generator().manual_seed(907)
    hits = 1
    for j in range(0, 99999, 1000):
        signs = (
            torch.randint(2, (min(1000, 99999 - j), len(grouped)), generator=generator)
            * 2
            - 1
        )
        hits += int(((signs.double() @ grouped) >= grouped.sum()).sum())
    return min(1.0, 2 * hits / 100000)


def paired(q: Rows, labels: Tensor, clusters: Tensor, ratios: dict[str, float]) -> Rows:
    out = {"labels": labels, "cluster": clusters}
    for key, values in q.items():
        if values.shape != (len(labels), 4) or not torch.isfinite(values).all():
            raise ValueError(key)
        out["scores." + key] = values
        out["correct." + key] = (values.argmax(-1) == labels).double()
        out["ratio." + key] = torch.tensor(ratios[key], dtype=torch.double)
    a = out["correct.native"] - out["correct.prior"]
    b = (
        (out["correct.small_gate"] - out["correct.small_base"])
        + (out["correct.compact_gate"] - out["correct.compact_base"])
    ) * 0.5
    for name, diff, keys, cap in (
        ("A", a, ("native", "prior"), 1.01),
        ("B", b, ("small_gate", "compact_gate", "small_base", "compact_base"), 1.005),
    ):
        passed = all(0 < ratios[k] <= cap for k in keys)
        out[name + ".delta"] = diff
        out[name + ".gate"] = torch.tensor(passed)
        out[name + ".adjusted"] = torch.tensor(
            adjust(diff, clusters, passed), dtype=torch.double
        )
    return out


@torch.inference_mode()
def evaluate(items: list[Any], selected: str) -> tuple[Rows, dict[str, float]]:
    from math import exp

    q: Rows = {}
    ratios = {}
    for name in ("small", "compact"):
        tok, net = models.load(name)
        models.blocks(net)
        anchor = models.batches(tok, None)
        base = models.anchor_nll(net, anchor)
        queries = bench.strip(items)
        q[name + "_base"] = score(net, tok, queries)
        ratios[name + "_base"] = 1.0
        data = load_file(STATE / f"{name}_4_16384_64.safetensors", device="cuda")
        hooks = route(net, data)
        try:
            q[name + "_gate"] = score(net, tok, queries)
            ratios[name + "_gate"] = exp(models.anchor_nll(net, anchor) - base)
        finally:
            for hook in hooks:
                hook.remove()
        if name == "small":
            data = load_file(STATE / f"{selected}.safetensors", device="cuda")
            original = {
                k[5:]: net.get_submodule(k[5:]).weight.clone()
                for k in data
                if k.startswith("left.")
            }
            merge(net, original, data)
            q["native"] = score(net, tok, queries)
            ratios["native"] = exp(models.anchor_nll(net, anchor) - base)
            for k, w in original.items():
                net.get_submodule(k).weight.copy_(w)
            install_prior(net, load_file(STATE / "small_prior.safetensors"))
            q["prior"] = score(net, tok, queries)
            ratios["prior"] = exp(models.anchor_nll(net, anchor) - base)
    return q, ratios


def confirm(selected: str) -> Rows:
    if not CLAIM.is_file():
        raise PermissionError
    ids = partition()["heldout"]
    items = [bench.build(*key) for key in ids]
    hashes = [bench.digest(i.query.prompt) for i in items]
    if len(set(hashes)) != 256 or set(hashes).intersection(verify_prompts()):
        raise ValueError("Prompt collision")
    q, ratios = evaluate(items, selected)
    clusters = torch.tensor(
        [i if i < 192 else 192 + (i - 192) // 4 for i in range(256)]
    )
    data = paired(q, torch.tensor([i.a_star for i in items]), clusters, ratios)
    for field, keys in (("ids", commitments()["heldout"]), ("prompts", hashes)):
        data[field] = torch.tensor(
            [list(bytes.fromhex(h)) for h in keys], dtype=torch.uint8
        )
    return data


def verify_prompts() -> list[str]:
    import json

    prompts: list[str] = json.loads((ROOT / "results/manifest.json").read_text())[
        "development_prompts"
    ]
    return prompts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--approve-binding", required=True)
    supplied = parser.parse_args().approve_binding
    if supplied != sha(ROOT / "stage2_scorer/scorer_binding.json"):
        raise PermissionError("Unrecognized binding")
    manifest = verify()
    claim_once(CLAIM, supplied, lambda: confirm(manifest["selected"]))


if __name__ == "__main__":
    main()
