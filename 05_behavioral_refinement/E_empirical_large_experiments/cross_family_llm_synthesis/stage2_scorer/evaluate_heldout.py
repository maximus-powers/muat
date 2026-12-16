"""Single-use confirmatory evaluation. No selection or optimization."""

from __future__ import annotations

import argparse
import fcntl
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from torch import Tensor

from algebra import Scores, compile_targets, distribution, kl
from benchmark import Query, build, development, partition, strip
from models import (
    LOCK,
    OPEN,
    SEALED,
    STATE,
    anchor_nll,
    batches,
    blocks,
    emit,
    load,
    merge,
)
from reporting import Record, measure, observed, verified
from seal import BINDING, check_splits, save_json, sha, verify
from sensitivity import Space
from subspace_decoder import PREFIXES, write


@contextmanager
def claim(path: Path, binding: str) -> Iterator[None]:
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock.write(binding + "\n")
        lock.flush()
        os.fsync(lock.fileno())
        yield


def bootstrap(diff: Tensor, groups: int = 4, cluster: int = 4) -> Record:
    """Paired domain-stratified bootstrap. Resample prose by fact."""
    diff = diff.double().cpu().reshape(groups, -1)
    rng = torch.Generator().manual_seed(571)
    draws = []
    for j, row in enumerate(diff):
        units = row.view(-1, cluster if j == groups - 1 else 1).mean(-1)
        idx = torch.randint(len(units), (10000, len(units)), generator=rng)
        draws.append(units[idx].mean(1))
    means = torch.stack(draws).mean(0)
    ci = means.quantile(
        torch.tensor([0.025, 0.975, 0.025 / 3, 1 - 0.025 / 3], dtype=torch.double)
    )
    return {
        "mean": float(diff.mean()),
        "paired_95": ci[:2].tolist(),
        "family_adjusted": ci[2:].tolist(),
    }


def original(name: str, queries: list[Query]) -> Tensor:
    tok, net = load(name if name not in ("linear", "ties") else "base", claimed=True)
    if name in ("linear", "ties"):
        merge(net, load("coder")[1], load("math")[1], name == "ties")
    return emit(net, batches(tok, queries))


def receiver_scores(
    receiver: str, queries: list[Query], keys: list[str]
) -> dict[str, dict[str, tuple[Tensor, float]]]:
    tok, net = load(receiver)
    layers = blocks(net)
    base = [layer.weight.detach().clone() for layer in layers]
    spaces = load_file(str(STATE / f"{receiver}_basis.safetensors"), device="cuda")
    basis = [
        Space(spaces[f"source{j}"], spaces[f"dest{j}"], spaces[f"penalty{j}"])
        for j in range(3)
    ]
    panel = batches(tok, queries)
    anchors = batches(tok, None)
    reference = anchor_nll(net, anchors)
    result: dict[str, dict[str, tuple[Tensor, float]]] = {}
    for key in keys:
        records = load_file(str(STATE / f"{key}.safetensors"))
        result[key] = {}
        for k in PREFIXES:
            write(net, base, basis, records[f"core{k}"].cuda(), [0, 1, 2])
            ratio = float(
                torch.exp(
                    torch.tensor(
                        anchor_nll(net, anchors) - reference, dtype=torch.double
                    )
                )
            )
            result[key][str(k)] = (emit(net, panel), ratio)
    return result


@torch.inference_mode()
def evaluate(cfg: dict[str, Any]) -> Record:
    items = [build(*idx) for idx in partition()["heldout"]]
    splits = check_splits({**development(), "heldout": items})
    if splits["identity"] != cfg["splits"]["identity"]:
        raise ValueError("Changed assignment")
    queries = strip(items)
    raw = {k: original(k, queries) for k in (*OPEN, "linear", "ties", *SEALED)}
    q: Scores = {k: distribution(v, 1) for k, v in raw.items()}
    settings = cfg["settings"]
    targets = compile_targets(q, settings)
    result = observed(items, raw, targets, settings["best"])
    merged: Record = {}
    for receiver, keys in cfg["receivers"].items():
        for key, prefixes in receiver_scores(receiver, queries, list(keys)).items():
            merged[key] = {}
            for k, (scores, ratio) in prefixes.items():
                pred = distribution(scores, 1)
                merged[key][k] = measure(pred, items, targets[keys[key]], scores, ratio)
                if k == "8":
                    q[key] = pred
    scale: Record = {}
    for name in SEALED:
        scale[name] = {
            k: float(kl(q[name], pred).mean())
            for k, pred in {**targets, **q}.items()
            if k.startswith((name, "high_")) or k == "high"
        }
    contrasts: Record = {}
    for track, spec in cfg["contrasts"].items():
        predictions = {**q, **targets}
        left, right = predictions[spec["left"]], predictions[spec["right"]]
        if track == "C":
            diff = kl(q["large"], right) - kl(q["large"], left)
        else:
            diff = verified(left, items) - verified(right, items)
        stats = bootstrap(diff)
        collateral = (
            merged[spec["left"]]["8"]["collateral_pass"]
            if spec["left"] in merged
            else True
        )
        stats["passes"] = stats["family_adjusted"][0] > 0 and collateral
        contrasts[track] = stats
    return {
        "observed": result,
        "receivers": merged,
        "scale_kl": scale,
        "contrasts": contrasts,
        "splits": splits,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binding-sha256", required=True)
    parser.add_argument("--authorize-single-use", action="store_true", required=True)
    args = parser.parse_args()
    if args.binding_sha256 != sha(BINDING):
        raise ValueError("Expected the externally recorded binding")
    cfg = verify()
    torch.set_num_threads(4)
    torch.manual_seed(571)
    with claim(LOCK, args.binding_sha256):
        result = evaluate(cfg)
        save_json(
            STATE / "single_use_results.json",
            {"binding": args.binding_sha256, **result},
        )


if __name__ == "__main__":
    main()
