"""Regenerate the sealed panel from blinded text and fixed development exposures."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import asdict
from importlib import import_module
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from score_frozen import (
    ENCODER,
    ENCODER_REVISION,
    KEY,
    PRIOR,
    ROOT,
    Row,
    check_panels,
    read,
    require,
)
from stage2_cli import configure

Vector = NDArray[np.float64]
TASKS = ("arc_challenge", "arc_easy", "dialogue")
ORIGINAL = ("fit", "cal", "open", "reserved")


class MiniLM:
    """Mean pool unmasked states on CPU. Use double precision before rounding."""

    def __init__(self) -> None:
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            ENCODER, revision=ENCODER_REVISION
        )
        self.model = (
            AutoModel.from_pretrained(
                ENCODER, revision=ENCODER_REVISION, attn_implementation="eager"
            )
            .double()
            .eval()
        )

    def encode(self, texts: list[str]) -> Vector:
        import torch

        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vectors = np.empty((len(order), 384), dtype=np.float64)
        with torch.inference_mode():
            for start in range(0, len(order), 32):
                indices = order[start : start + 32]
                batch = self.tokenizer(
                    [texts[i] for i in indices],
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                )
                mask = batch.attention_mask.unsqueeze(-1)
                states = self.model(**batch).last_hidden_state
                means = (states * mask).sum(1) / mask.sum(1)
                vectors[indices] = torch.nn.functional.normalize(means).numpy()
        require(
            bool(np.allclose(np.linalg.norm(vectors, axis=1), 1)),
            "Invalid MiniLM vectors",
        )
        return vectors


def regenerate(cache: Path, claims: int) -> Row:
    """Replay without a Git checkout or an online claim service."""
    require(claims == 0, "Already claimed")
    configure()
    from behavioral_fingerprinting import decontamination as dc

    screen = import_module("screen")
    spec = read(PRIOR)
    source = screen.texts(cache)
    tk = screen.AutoTokenizer.from_pretrained(spec["model"], revision=spec["revision"])
    previous = spec["splits"]
    history = {"v1_" + k: previous[k] for k in ORIGINAL}
    history["earlier_open"] = read(ROOT / "earlier_open.json")
    history["measured_open"] = read(ROOT / "measured_open.json")
    used = {k: set(v) for k, v in read(ROOT / "other_panel_ids.json")["all"].items()}
    banks: dict[str, list[str]] = {}
    for name, panel in history.items():
        order = (
            ("arc_easy", "arc_challenge", "dialogue")
            if name.startswith("v1_")
            else TASKS
        )
        docs: list[str] = []
        for task in order:
            indices = panel["ids"].get(task, [])
            used[task].update(indices)
            rows = [source[task][i] for i in indices]
            if name == "earlier_open":
                require(
                    [dc._normalize(s) for s in rows] == panel["normalized_texts"][task],
                    "Earlier development text drift",
                )
            docs.extend(rows)
        require(screen.digest(docs) == panel["text_sha256"], f"Prior {name} drift")
        banks[name] = docs

    def features(text: str) -> set[Any]:
        u = dc._normalize(text)
        return {
            (k, v)
            for k, values in enumerate(
                (
                    [u],
                    dc._grams(u),
                    dc._syntax(text),
                    dc._windows(u),
                    screen.grams(tk, text),
                )
            )
            for v in values
        }

    prior = [s for bank in banks.values() for s in bank]
    seen: set[Any] = set()
    for text in prior:
        seen.update(features(text))
    lexical = np.stack([dc.hashed_lexical_projection(s) for s in prior])
    encoder = MiniLM()
    normalized = list(dict.fromkeys(dc._normalize(s) for s in prior))
    lookup = dict(zip(normalized, encoder.encode(normalized), strict=True))
    dense = {
        k: np.stack([lookup[dc._normalize(s)] for s in bank])
        for k, bank in banks.items()
    }

    def candidates(task: str) -> Iterator[int]:
        rows = source[task]
        for i in sorted(
            rows.keys() - used[task],
            key=lambda j: screen.digest(
                [ROOT.name, "upstream_v2", "reserved", task, j]
            ),
        ):
            text = rows[i]
            if (
                seen.isdisjoint(features(text))
                and np.max(lexical @ dc.hashed_lexical_projection(text)) < 0.50
            ):
                yield i

    ids: dict[str, list[int]] = {}
    survivors: dict[str, int] = {}
    for task in TASKS:
        pool = candidates(task)
        selected: list[int] = []
        while batch := list(islice(pool, 128 if task == "dialogue" else 256)):
            texts = [dc._normalize(source[task][i]) for i in batch]
            embeddings = encoder.encode(texts)
            lookup.update(zip(texts, embeddings, strict=True))
            clean = np.ones(len(batch), dtype=bool)
            for name, vectors in dense.items():
                limit = 0.50 if name in ("v1_fit", "v1_cal") else 0.85
                clean &= (embeddings @ vectors.T).max(axis=1) < limit
            selected.extend(i for i, keep in zip(batch, clean, strict=True) if keep)
            if task == "dialogue":
                if len(selected) >= 64:
                    selected = selected[:64]
                    break
            else:
                survivors[task] = survivors.get(task, 0) + len(batch)
        ids[task] = sorted(selected)

    reserved = [source[t][i] for t in TASKS for i in ids[t]]
    panels = {k: previous[k] for k in ("fit", "cal")}
    panels["open"] = history["measured_open"]
    panels["reserved"] = {"ids": ids, "text_sha256": screen.digest(reserved)}
    spec.update(
        splits=panels,
        claims=claims,
        lexical_survivors=survivors,
        encoder=ENCODER,
        encoder_revision=ENCODER_REVISION,
    )
    for phase, docs in (("open", banks["measured_open"]), ("reserved", reserved)):
        references = (
            banks
            if phase == "reserved"
            else {k: banks[k] for k in banks if k.startswith("v1_")}
        )
        report = dc.blinded_preclaim_cpu_decontamination_check(
            references, {phase: docs}, claims=claims
        )
        left = set().union(
            *(screen.grams(tk, s) for bank in references.values() for s in bank)
        )
        overlap = sum(len(screen.grams(tk, s) & left) for s in docs)
        require(overlap == 0, f"{phase} tokenizer overlap")
        prefix = "open_" if phase == "open" else ""
        spec[prefix + "screen"] = {
            **asdict(report),
            "max_sim": round(report.max_sim, 9),
        }
        spec[prefix + "token_8gram_overlap"] = overlap
        vectors = np.stack([lookup[dc._normalize(s)] for s in docs])
        spec[prefix + "minilm"] = {
            k: round(float((vectors @ dense[k].T).max()), 9) for k in references
        }
    return spec


def serialize(spec: Row) -> str:
    return json.dumps(spec, indent=2, sort_keys=True, allow_nan=False) + "\n"


def draw(cache: Path) -> None:
    import modal

    ledger = modal.Dict.from_name("muat-refinement-unseal-claims")
    spec = regenerate(cache, int(ledger.contains(KEY)))
    check_panels(spec)
    require(not ledger.contains(KEY), "Already claimed")
    (ROOT / "splits.json").write_text(serialize(spec))


if __name__ == "__main__":
    import sys

    draw(Path(sys.argv[1]))
