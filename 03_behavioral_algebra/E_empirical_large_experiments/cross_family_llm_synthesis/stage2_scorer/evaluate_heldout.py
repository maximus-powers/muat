"""Single-use confirmatory evaluation. No selection or optimization."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from torch import Tensor

from algebra import Scores, compile_targets, distribution, kl
from benchmark import DOMAINS, Item, Query, build, development, partition, strip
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
from seal import BINDING, MANIFEST, RESULTS, check_splits, sha, verify
from sensitivity import Space
from subspace_decoder import PREFIXES, write

ReceiverScores = dict[str, dict[str, tuple[Tensor, float]]]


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
) -> ReceiverScores:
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
    result: ReceiverScores = {}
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
    receiver_raw: ReceiverScores = {}
    for receiver, keys in cfg["receivers"].items():
        receiver_raw.update(receiver_scores(receiver, queries, list(keys)))
    return score_from_emissions(items, splits, cfg, raw, receiver_raw)


def paired(left: Tensor, right: Tensor, gate: Record | None = None) -> Record:
    diff = left - right
    stats = bootstrap(diff)
    collateral = gate is None or gate["collateral_pass"]
    return {
        **stats,
        "left_per_item": left.tolist(),
        "right_per_item": right.tolist(),
        "diff_per_item": diff.tolist(),
        "collateral_ppl_ratio": None if gate is None else gate["ppl_ratio"],
        "passes": stats["family_adjusted"][0] > 0 and collateral,
    }


def score_from_emissions(
    items: list[Item],
    splits: Record,
    cfg: Record,
    raw: Scores,
    receiver_raw: ReceiverScores,
) -> Record:
    """Score fixed predictions without materializing queries or loading weights."""
    actual_raw = {k: raw[k] for k in SEALED}
    q = {k: distribution(v, 1) for k, v in raw.items()}
    actual_q = {k: q[k] for k in SEALED}
    settings = cfg["settings"]
    targets = compile_targets({k: v for k, v in q.items() if k not in SEALED}, settings)
    raw_for_observed = {
        ("observed_" + k if k in actual_raw else k): v for k, v in raw.items()
    }
    result = observed(items, raw_for_observed, targets, settings["best"])

    merged: Record = {}
    decoded_8: Scores = {}
    for keys in cfg["receivers"].values():
        for key, goal in keys.items():
            merged[key] = {}
            for prefix, (scores, ratio) in receiver_raw[key].items():
                pred = distribution(scores, 1)
                merged[key][prefix] = measure(pred, items, targets[goal], scores, ratio)
                if prefix == "8":
                    decoded_8[key] = pred

    scale: Record = {}
    for name in SEALED:
        predictions = {
            name + suffix: targets[name + suffix]
            for suffix in ("", "_raw", "_negative", "_temperature", "_unchanged")
        }
        predictions["high"] = q["high"]
        for key in sorted(decoded_8):
            if key.startswith("high_"):
                predictions[key] = decoded_8[key]
        scale[name] = {
            key: float(kl(actual_q[name], pred).mean())
            for key, pred in predictions.items()
        }

    method = "small_combined_spectral_cyclic_backfitting"
    contrasts = {
        "A": paired(
            verified(targets["super"], items),
            verified(targets["best_single_specialist"], items),
        ),
        "B": paired(
            verified(decoded_8[method], items),
            verified(q["small"], items),
            merged[method]["8"],
        ),
        "C": paired(
            kl(actual_q["large"], targets["large_temperature"]),
            kl(actual_q["large"], targets["large"]),
        ),
    }
    return {
        "observed": result,
        "receivers": merged,
        "scale_kl": scale,
        "contrasts": contrasts,
        "splits": splits,
    }


def number(value: float | None) -> str:
    return "NA" if value is None else f"{value:.10f}"


def metrics(row: Record) -> str:
    values = [
        row["accuracy"],
        *(row["domain"][d] for d in DOMAINS),
        row["kl"],
        row["choice_nll"],
        row["byte_nll"],
        row["ppl_ratio"],
    ]
    return " | ".join(map(number, values)) + " |"


def markdown(result: Record) -> str:
    columns = (
        "Acc | Python | SQL | Math | Prose | KL | Choice NLL | Byte NLL | PPL ratio |"
    )
    rule = "---:|" * 9
    lines = [
        "# Held-out evaluation",
        "",
        "## Primary contrasts",
        "",
        (
            "A compares routed and best specialist accuracy. B compares the eight-atom "
            "combined cyclic receiver and base accuracy, subject to the 1.01 anchor PPL cap. "
            "C subtracts directional KL from temperature KL at 1.4B. Positive favors the proposal."
        ),
        "",
        "| Track | Mean | paired_95 | family_adjusted | collateral_ppl_ratio | passes |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for track, row in result["contrasts"].items():
        intervals = [
            f"[{number(lo)}, {number(hi)}]"
            for lo, hi in (row["paired_95"], row["family_adjusted"])
        ]
        lines.append(
            f"| {track} | {number(row['mean'])} | {intervals[0]} | {intervals[1]} | "
            f"{number(row['collateral_ppl_ratio'])} | {row['passes']} |"
        )
    lines += [
        "",
        "## Models and behavioral targets",
        "",
        (
            "Accuracy columns are fractions. Native rows, including observed_billion and "
            "observed_large, use the routed target for KL. Scale controls use the corresponding "
            "directional forecast. All divergences are in nats."
        ),
        "",
        f"| Model or target | {columns}",
        f"|---|{rule}",
    ]
    for key, row in result["observed"].items():
        lines.append(f"| {key} | {metrics(row)}")
    for name, forecasts in result["scale_kl"].items():
        lines += [
            "",
            f"## Scale KL from observed_{name}",
            "",
            "| Prediction | Forward KL |",
            "|---|---:|",
        ]
        for key, value in forecasts.items():
            lines.append(f"| {key} | {number(value)} |")
    lines += [
        "",
        "## Receiver prefixes",
        "",
        "KL is measured from each receiver's compiled target.",
        "",
        f"| Receiver | Atoms | {columns}",
        f"|---|---:|{rule}",
    ]
    for key, prefixes in result["receivers"].items():
        for prefix in sorted(prefixes, key=int):
            lines.append(f"| {key} | {prefix} | {metrics(prefixes[prefix])}")
    return "\n".join(lines) + "\n"


def write_once(path: Path, text: str) -> None:
    with path.open("x", encoding="utf-8") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())


def json_text(record: Record) -> str:
    return json.dumps(record, indent=2, allow_nan=False) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binding-sha256", required=True)
    parser.add_argument("--authorize-single-use", action="store_true", required=True)
    args = parser.parse_args()
    if args.binding_sha256 != sha(BINDING):
        raise ValueError("Expected the externally recorded binding")
    receipt = RESULTS / "unseal_start_receipt.json"
    summary = RESULTS / "heldout_summary.json"
    report = RESULTS / "heldout.md"
    state_result = STATE / "single_use_results.json"
    for path in (LOCK, receipt, summary, report, state_result):
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    cfg = verify()
    torch.set_num_threads(4)
    torch.manual_seed(571)
    with claim(LOCK, args.binding_sha256):
        write_once(
            receipt,
            json_text(
                {
                    "binding_sha256": args.binding_sha256,
                    "manifest_sha256": sha(MANIFEST),
                    "scorer_sha256": sha(Path(__file__).resolve()),
                    "started_utc": datetime.now(UTC).isoformat(),
                }
            ),
        )
        result = {"binding": args.binding_sha256, **evaluate(cfg)}
        text = json_text(result)
        write_once(state_result, text)
        write_once(summary, text)
        write_once(report, markdown(result))


if __name__ == "__main__":
    main()
