"""Stamped gate, resumable extraction, training and evaluation."""

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from .anchors import Row, bank, command_groups, digest, held_out, save_json
from .evaluation import evaluate
from .extractors import atomic_tensors, extract, load
from .geometry_ladder import (
    AUDIO,
    DINO,
    META_SOURCES,
    SIGLIP,
    SPEECH_TARGET,
    TARGET,
    WHISPER,
    Bank,
    ladder,
    permutation_gate,
    train,
)
from .grafter import SEED, SpectralAnchorGrafter
from .inverter import CORPUS, STEPS, corpus, fit
from .revisions import (
    ATLAS_ROSETTA_META_SHA256,
    ATLAS_ROSTER_SHA256,
    PINNED_REVISIONS,
    WIKITEXT_REVISION,
    fingerprint,
)

MICRO = (TARGET, SIGLIP, WHISPER)
ALL = (TARGET, *META_SOURCES, DINO, *AUDIO)


def require_gate(path: Path, stamp: str) -> Row:
    try:
        data = json.loads(path.read_text())
        ok = (
            data["passed"] is True and data["stamp"] == stamp
            and data["revisions"] == PINNED_REVISIONS
            and data["draws"] == 999 and data["failed_conditions"] == []
            and 0 <= data["equivariance"] < 1e-6
            and len(data["frames"]) == 128
            and all(0 < active < total for active, total in data["frames"])
            and all(
                data[m] > data[m + "_control"] and 0 < data[m + "_p"] < 0.01
                and data[m + "_hits"] / 1000 == data[m + "_p"]
                for m in ("cosine", "r1")
            )
        )
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise PermissionError("Missing or invalid micro-gate") from exc
    if not ok:
        raise PermissionError("Failed or stale micro-gate")
    return data


@torch.no_grad()
def equivariance(x: Tensor, y: Tensor) -> float:
    torch.manual_seed(SEED)
    model = SpectralAnchorGrafter().to(x.device)
    x, y = x.double(), y.double()
    qa, qb = [
        torch.linalg.qr(torch.randn(t.size(1), t.size(1), device=t.device,
                                    dtype=t.dtype)).Q for t in (x, y)
    ]
    w = model(x, y)
    changed = model(x @ qa, y @ qb)
    error = max(
        float((changed.weight - qb.T @ w.weight @ qa).abs().max()),
        float((changed(x @ qa) - w(x) @ qb).abs().max()),
    )
    if not math.isfinite(error):
        raise ValueError("Nonfinite equivariance error")
    return error


def micro_report(
    gate: Path, stamp: str, frames: list[list[int]], support: Bank,
    commit: Callable[[], None],
) -> Row:
    x, y = support[WHISPER], support[SPEECH_TARGET]
    if len(frames) != 128 or not all(0 < a < n for a, n in frames):
        raise ValueError("Invalid Whisper frame mask")
    error = equivariance(x, y)
    report = {
        "stamp": stamp, "revisions": PINNED_REVISIONS, "frames": frames,
        "equivariance": error, **permutation_gate(x, y),
    }
    if error >= 1e-6:
        report["failed_conditions"].append("equivariance error >= 1e-6")
        report["passed"] = False
    save_json(gate, report)
    commit()
    if not report["passed"]:
        raise ValueError("Micro-gate failed: " + ", ".join(report["failed_conditions"]))
    return report


def read_matching(path: Path, stamp: str) -> Row | None:
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    return data if data.get("stamp") == stamp else None


def downstream(
    root: Path, media: Path, meta: Row, support: Bank, stamp: str,
    commit: Callable[[], None],
) -> Row:
    tables, vocabularies = held_out(root, media, meta, stamp)
    groups = command_groups(meta["anchors"])
    commit()
    sensory = {}
    for repo in (*AUDIO, DINO):
        data = extract(
            root, media, meta["anchors"], repo, PINNED_REVISIONS[repo],
            stamp, commit, tables,
        )
        sensory[repo] = data["vectors"].cuda()
    texts = corpus(WIKITEXT_REVISION)
    excluded = {
        row[field].strip().casefold() for rows in tables.values() for row in rows
        for field in ("description", "label")
    }
    if any(t.strip().casefold() in excluded for t in texts):
        raise ValueError("Downstream text in reconstruction corpus")
    model, proc = load(TARGET, PINNED_REVISIONS[TARGET])
    inverter = fit(model, proc, texts, root, stamp, commit)
    sources = {name: support[name] for name in META_SOURCES}
    grafter, ablation = train(sources, support[TARGET], torch.arange(128))
    for name, module in (("grafter", grafter), ("ablation", ablation)):
        atomic_tensors(root / f"{name}.safetensors", module.state_dict(), stamp)
    commit()
    results, examples, predictions = evaluate(
        support, sensory, tables, vocabularies, groups,
        grafter, ablation, model, proc, inverter,
    )
    return {
        "stamp": stamp, "results": results, "qa": examples, "predictions": predictions,
        "vocabularies": vocabularies,
        "inverter": {
            "corpus": CORPUS, "revision": WIKITEXT_REVISION, "count": len(texts),
            "sha256": digest("\n".join(texts).encode()), "steps": STEPS,
        },
    }


def outcome(summary: Row) -> Row:
    return {
        "stamp": summary["stamp"], "evaluations": len(summary["results"]),
        "examples": len(summary["qa"]),
    }


def run(volume: Path, micro: bool, commit: Callable[[], None]) -> dict[str, Any]:
    torch.manual_seed(SEED)
    root = volume / "graft_v1"
    root.mkdir(exist_ok=True)
    gate = root / "micro_gate.json"
    summary_path = root / "yoneda_graft_summary.json"
    checkpoint = root / "downstream_checkpoint.json"
    if not micro and not gate.is_file():
        raise PermissionError("Run micro-gate first")
    media, meta, sha = bank(volume)
    stamp = fingerprint(sha)
    saved = None
    if micro:
        if gate.exists():
            gate.replace(root / "previous_micro_gate.json")
            commit()
    else:
        report = require_gate(gate, stamp)
        complete = read_matching(summary_path, stamp)
        if complete is not None:
            return outcome(complete)
        saved = read_matching(checkpoint, stamp)

    support: Bank = {}
    for repo in MICRO if micro else ALL:
        data = extract(
            root, media, meta["anchors"], repo, PINNED_REVISIONS[repo], stamp, commit,
            require_cached=not micro and (repo in MICRO or saved is not None),
        )
        support[repo] = data["vectors"].cuda()
        if repo == TARGET:
            support[SPEECH_TARGET] = data["speech"].cuda()
        if repo == WHISPER:
            frames = data["frames"].tolist()
    if micro:
        return micro_report(gate, stamp, frames, support, commit)

    if saved is None:
        saved = downstream(root, media, meta, support, stamp, commit)
        save_json(checkpoint, saved)
        commit()
    predictions = saved.pop("predictions")
    torch.cuda.empty_cache()
    summary = {
        **saved, "sample": False, "seed": SEED, "revisions": PINNED_REVISIONS,
        "data_revisions": meta["revisions"], "anchor_sha256": sha,
        "atlas_roster_sha256": ATLAS_ROSTER_SHA256,
        "atlas_rosetta_meta_sha256": ATLAS_ROSETTA_META_SHA256,
        "gate": report, "meta_sources": META_SOURCES,
        "calibration": {
            "paired_anchors": 128, "whisper_micro_gate_activations_reused": 128,
            "evaluation": "Fresh recordings and images after paired calibration",
        },
        "geometry": ladder(support),
    }
    save_json(root / "metrics.json", {**summary, "predictions": predictions})
    save_json(summary_path, summary)
    commit()
    return outcome(summary)
