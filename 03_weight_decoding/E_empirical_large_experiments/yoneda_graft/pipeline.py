"""Stamped gate, resumable extraction, training and evaluation."""

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import HfApi
from torch import Tensor

from .anchors import Row, bank, digest, held_out, save_json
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
from .inverter import CORPUS, corpus, fit

MICRO = (TARGET, SIGLIP, WHISPER)
ALL = (TARGET, *META_SOURCES, DINO, *AUDIO)


def fingerprint(media_sha: str, revisions: dict[str, str]) -> str:
    sha = hashlib.sha256(media_sha.encode())
    for path in sorted(Path(__file__).parent.glob("*.py")):
        sha.update(path.name.encode())
        sha.update(path.read_bytes())
    sha.update(json.dumps(revisions, sort_keys=True).encode())
    return sha.hexdigest()


def require_gate(path: Path, stamp: str) -> Row:
    try:
        data = json.loads(path.read_text())
        ok = (
            data["passed"] is True and data["stamp"] == stamp
            and 0 <= data["equivariance"] < 1e-6
            and len(data["frames"]) == 128
            and all(0 < active < total for active, total in data["frames"])
            and all(
                data[m] > data[m + "_control"] and 0 < data[m + "_p"] < 0.01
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
    if not error < 1e-6:
        raise ValueError("Equivariance gate failed")
    return error


def run(volume: Path, micro: bool, commit: Callable[[], None]) -> dict[str, Any]:
    torch.manual_seed(SEED)
    root = volume / "graft_v1"
    root.mkdir(exist_ok=True)
    gate = root / "micro_gate.json"
    if not micro and not gate.is_file():
        raise PermissionError("Run micro-gate first")
    media, meta, sha = bank(volume, allow_stage=micro)
    api = HfApi(token=False)
    revisions = {repo: api.model_info(repo).sha for repo in MICRO}
    stamp = fingerprint(sha, revisions)
    if micro:
        save_json(gate, {"passed": False, "stamp": stamp})
        commit()
    else:
        report = require_gate(gate, stamp)
        revisions.update({
            repo: api.model_info(repo).sha for repo in ALL if repo not in MICRO
        })
    support: Bank = {}
    for repo in MICRO if micro else ALL:
        data = extract(
            root, media, meta["anchors"], repo, revisions[repo], stamp, commit
        )
        support[repo] = data["vectors"].cuda()
        if repo == TARGET:
            support[SPEECH_TARGET] = data["speech"].cuda()
        if repo == WHISPER:
            frames = data["frames"].tolist()
    if micro:
        x, y = support[WHISPER], support[SPEECH_TARGET]
        report = {
            "stamp": stamp, "revisions": revisions, "frames": frames,
            "equivariance": equivariance(x, y), **permutation_gate(x, y),
            "passed": True,
        }
        save_json(gate, report)
        commit()
        return report

    tables = held_out(root, media, meta, sha)
    commit()
    sensory = {}
    for repo in (*AUDIO, DINO):
        data = extract(
            root, media, meta["anchors"], repo, revisions[repo], stamp, commit, tables,
        )
        sensory[repo] = data["vectors"].cuda()
    text_revision = api.dataset_info(CORPUS).sha
    texts = corpus(text_revision)
    excluded = {
        row[field].strip().casefold() for rows in tables.values() for row in rows
        for field in ("description", "label")
    }
    if any(t.strip().casefold() in excluded for t in texts):
        raise ValueError("Downstream text in reconstruction corpus")
    model, proc = load(TARGET, revisions[TARGET])
    inverter = fit(model, proc, texts, root, stamp, commit)
    sources = {name: support[name] for name in META_SOURCES}
    grafter, ablation = train(sources, support[TARGET], torch.arange(128))
    for name, module in (("grafter", grafter), ("ablation", ablation)):
        atomic_tensors(root / f"{name}.safetensors", module.state_dict(),
                       fingerprint(sha, revisions))
    commit()
    results, examples, predictions = evaluate(
        support, sensory, tables, grafter, ablation, model, proc, inverter
    )
    del model, inverter
    torch.cuda.empty_cache()
    summary = {
        "sample": False, "seed": SEED, "revisions": revisions,
        "data_revisions": meta["revisions"], "anchor_sha256": sha,
        "gate": report, "meta_sources": META_SOURCES,
        "inverter": {"corpus": CORPUS, "revision": text_revision, "count": len(texts),
                     "sha256": digest("\n".join(texts).encode()), "steps": 1200},
        "results": results, "qa": examples, "geometry": ladder(support),
    }
    save_json(root / "metrics.json", {**summary, "predictions": predictions})
    save_json(root / "yoneda_graft_summary.json", summary)
    commit()
    return {"stamp": stamp, "evaluations": len(results), "examples": len(examples)}
