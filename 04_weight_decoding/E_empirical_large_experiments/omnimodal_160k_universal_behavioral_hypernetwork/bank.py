"""Screen distinct prompt strings once. Position changes leave the string unchanged."""

from __future__ import annotations
import hashlib
import json
import re
from pathlib import Path
from typing import Any
import numpy as np

ROOT = Path("/out")
ATLAS = Path("/atlas/bundle")
ENCODER = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
QWEN = "060db6499f32faf8b98477b0a26969ef7d8b9987"
PREFIXES = (
    "Amber glyph ledger |",
    "Echo glyph, echo glyph |",
    "Trace the gear. First count spokes, then reverse |",
    "Trace the gear. First reverse, then count spokes |",
    "Coral census. First split shoals, then sum |",
    "Coral census. First sum, then split shoals |",
    "Parser trace. First pop, then push |",
    "Parser trace. First push, then pop |",
    "Ledger footer. No entries follow |",
    "Archive divider. No content follows |",
    "Weather log. First cool, then lift |",
    "Weather log. First lift, then cool |",
)
SIZE = 1048576


def records() -> Any:
    i = np.arange(SIZE, dtype=np.int32)
    j = i - 152064
    k = j - 445440
    strata = np.where(j < 0, 0, np.where(k < 0, 1, 2))
    # Complete lexical row sweep, controlled induction offsets and context reversals.
    tokens = np.where(j < 0, i, np.where(k < 0, 320 + j % 53, 510 + k % 61))
    prefix = np.where(j < 0, 0, np.where(k < 0, 1, 2 + k // 61 % 10))
    positions = np.where(j < 0, 32, np.where(k < 0, 64 + j % 8129, 64 + k // 610))
    return np.stack([strata, tokens, prefix, positions], axis=1).astype("int32")


def gram8(seq: Any) -> set[tuple[Any, ...]]:
    return set(zip(*(seq[i:] for i in range(8))))


def screen() -> None:
    from behavioral_fingerprinting import decontamination as dc
    import torch
    from transformers import AutoTokenizer, AutoModel
    from safetensors.numpy import save_file

    q = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", revision=QWEN)
    name = "sentence-transformers/all-MiniLM-L6-v2"
    tok = AutoTokenizer.from_pretrained(name, revision=ENCODER)
    model = AutoModel.from_pretrained(name, revision=ENCODER).eval().cuda()
    source = ATLAS / "prompts.json"
    if (
        hashlib.sha256(source.read_bytes()).hexdigest()
        != "9b7d4d8bb7a749569aa9408f09a2f8aa36d9359c9447baf6abf8eb14b4ca7d3d"
    ):
        raise ValueError("Signatures")
    signatures = json.loads(source.read_text())
    refs = [s for group in signatures.values() for s in group["texts"]]
    words = set()
    spans = set()
    syntax = set()
    grams = set()
    exact = set()
    for r in refs:
        text = dc._normalize(r)
        exact.add(text)
        words.update(gram8(re.findall(r"[a-z0-9_]+", text)))
        spans.update(dc._windows(text))
        syntax.update(dc._syntax(r))
        grams.update(gram8(q.encode(r, add_special_tokens=False)))

    def embed(strings: list[str]) -> Any:
        inputs = tok(
            strings, padding=True, truncation=True, max_length=256, return_tensors="pt"
        ).to("cuda")
        vectors = model(**inputs).last_hidden_state
        return torch.nn.functional.normalize(
            (vectors * inputs.attention_mask[:, :, None]).sum(1)
        )

    torch.set_grad_enabled(False)
    ref = embed(refs)
    data = records()
    prefixes = [q.encode(x, add_special_tokens=False) for x in PREFIXES]
    distinct = np.unique(data[:, 1:3], axis=0)
    hits = dict(exact=0, word=0, token=0, span=0, syntax=0, semantic=0)
    best = -1.0
    for b in range(0, len(distinct), 512):
        texts = []
        for token, idx in distinct[b : b + 512]:
            ids = prefixes[idx] + [int(token)] * (2 if idx == 1 else 1)
            decoded = q.decode(ids, skip_special_tokens=False)
            norm = dc._normalize(decoded)
            hits["exact"] += int(norm in exact)
            hits["word"] += int(bool(words & gram8(re.findall(r"[a-z0-9_]+", norm))))
            hits["token"] += int(bool(grams & gram8(ids)))
            hits["span"] += int(bool(spans & dc._windows(norm)))
            hits["syntax"] += int(bool(syntax & dc._syntax(decoded)))
            texts.append(decoded)
        sim = embed(texts) @ ref.T
        best = max(best, float(sim.max()))
        hits["semantic"] += int((sim >= dc.TAU_DECONTAM).sum())
    report = dict(
        suites=sorted(signatures),
        references=len(refs),
        unique_sequences=len(distinct),
        hits=hits,
        max_cosine=best,
        encoder=ENCODER,
        threshold=dc.TAU_DECONTAM,
        tokenizer=QWEN,
        assigned_ids=len(q),
        states=len(data),
        counts=np.bincount(data[:, 0]).tolist(),
        prefix_ids=prefixes,
    )
    print(report)
    if len(signatures) != 15 or any(hits.values()) or not 0 < best < dc.TAU_DECONTAM:
        raise ValueError("Overlap")
    save_file({"states": data}, str(ROOT / "bank.safetensors"))
    report["sha256"] = hashlib.sha256(
        (ROOT / "bank.safetensors").read_bytes()
    ).hexdigest()
    (ROOT / "screen.json").write_text(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    screen()
