"""CPU-only semantic and subword screening of the original frozen indices."""

from __future__ import annotations

import json
import unicodedata
from dataclasses import asdict
from pathlib import Path

import requests
import torch
from behavioral_fingerprinting.decontamination import scan_overlap
from transformers import AutoModel, AutoTokenizer

from .banks import banks
from .custody import Row, digest, read, require, state
from .evidence import DENSE_THRESHOLD, MODEL, REV


@torch.inference_mode()
def vectors(texts: list[str]) -> dict[str, list[float]]:
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as folder:
        for filename in (
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "model.safetensors",
        ):
            r = requests.get(
                f"https://huggingface.co/{MODEL}/resolve/{REV}/{filename}", timeout=120
            )
            r.raise_for_status()
            (Path(folder) / filename).write_bytes(r.content)
        tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        encoder = AutoModel.from_pretrained(folder, local_files_only=True).eval()
    output: dict[str, list[float]] = {}
    for start in range(0, len(texts), 16):
        batch = [
            " ".join(unicodedata.normalize("NFKC", t).casefold().split())
            for t in texts[start : start + 16]
        ]
        tokens = tokenizer(batch, padding=True, return_tensors="pt")
        mask = tokens.attention_mask.unsqueeze(-1)
        hidden = encoder(**tokens).last_hidden_state
        output.update(
            zip(batch, ((hidden * mask).sum(1) / mask.sum(1)).tolist(), strict=True)
        )
    return output


def screen(study: Path, claims: int) -> Row:
    from tokenizers import Tokenizer  # type: ignore[import-untyped]

    require(claims == 0, "Spent evaluation")
    panel = banks(read(study / "splits.json"))
    embeddings = vectors([t for rows in panel.values() for t in rows])
    from itertools import combinations

    import numpy as np

    matrices = {
        name: np.asarray(
            [
                embeddings[
                    " ".join(unicodedata.normalize("NFKC", t).casefold().split())
                ]
                for t in rows
            ],
            dtype=np.float64,
        )
        for name, rows in panel.items()
    }
    unit = {
        name: v / np.linalg.norm(v, axis=1, keepdims=True)
        for name, v in matrices.items()
    }
    pairs = {}
    for a, b in combinations(panel, 2):
        cos = unit[a] @ unit[b].T
        pairs[a + "/" + b] = {
            "hits": int((cos >= DENSE_THRESHOLD).sum()),
            "max_sim": float(cos.max()),
        }
    prior: dict[str, list[str]] = {}
    reports = {}
    for split, rows in panel.items():
        if prior:
            report = scan_overlap(
                {split: rows},
                prior,
                tau_decontam=DENSE_THRESHOLD,
                embed=embeddings.__getitem__,
            )
            reports[split] = asdict(report)
        prior[split] = rows
    hits = {}
    for i in (2, 3, 9, 11):
        info = json.loads((study / "metadata.json").read_bytes())[i]
        path = state(study).parent / "metadata" / info["revision"] / "tokenizer.json"
        require(digest(path) == info["metadata"]["tokenizer.json"], "Tokenizer changed")
        tok = Tokenizer.from_file(str(path))
        seen: set[tuple[int, ...]] = set()
        count = 0
        for rows in panel.values():
            grams: set[tuple[int, ...]] = set()
            for t in rows:
                ids = tok.encode(t, add_special_tokens=False).ids
                grams.update(tuple(ids[j : j + 8]) for j in range(len(ids) - 7))
            count += len(seen & grams)
            seen.update(grams)
        hits[str(i)] = count
    return {
        "pairs": pairs,
        "model": MODEL,
        "revision": REV,
        "claims": claims,
        "reports": reports,
        "token_8gram_hits": hits,
        "splits_sha256": digest(study / "splits.json"),
    }


def cross_version(study: Path, claims: int) -> Row:
    """Compare new reserved questions with each previously exposed panel."""
    from tokenizers import Tokenizer

    require(claims == 0, "Spent evaluation")
    current = study / "splits.json"
    previous = study / "upstream_v1/splits.json"
    prior = banks(read(previous))
    reserved = banks(read(current))["reserved"]
    vectors_by_text = vectors(reserved + prior["open"] + prior["reserved"])
    meta = json.loads((study / "metadata.json").read_bytes())
    token_hits: dict[str, dict[str, int]] = {"open": {}, "reserved": {}}
    for i in (2, 3, 9, 11):
        path = state(study).parent / "metadata" / meta[i]["revision"] / "tokenizer.json"
        require(
            digest(path) == meta[i]["metadata"]["tokenizer.json"], "Tokenizer changed"
        )
        tokenizer = Tokenizer.from_file(str(path))

        def grams(
            rows: list[str], tokenizer: Tokenizer = tokenizer
        ) -> set[tuple[int, ...]]:
            return {
                tuple(ids[k : k + 8])
                for text in rows
                for ids in [tokenizer.encode(text, add_special_tokens=False).ids]
                for k in range(len(ids) - 7)
            }

        new = grams(reserved)
        for split, values in token_hits.items():
            values[str(i)] = len(new & grams(prior[split]))
    comparisons = {}
    for split, hits in token_hits.items():
        left, right = {"current": reserved}, {"prior": prior[split]}
        comparisons[split] = {
            "lexical": asdict(scan_overlap(left, right)),
            "dense": asdict(
                scan_overlap(
                    left,
                    right,
                    tau_decontam=DENSE_THRESHOLD,
                    embed=vectors_by_text.__getitem__,
                )
            ),
            "token_8gram_hits": hits,
            "pairs": len(reserved) * len(prior[split]),
        }
    return {
        "comparisons": comparisons,
        "model": MODEL,
        "revision": REV,
        "claims": claims,
        "device": "cpu",
        "splits_sha256": digest(current),
        "prior_sha256": digest(previous),
    }
