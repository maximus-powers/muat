"""Select disjoint public questions by input only. Never load reserved labels."""

import json
import random
from dataclasses import asdict
from hashlib import sha256
from importlib.resources import files
from itertools import combinations
from pathlib import Path
from typing import Any

GSM = "740312add88f781978c0658806c59bc2815b9866"
ARC = "210d026faf9955653af8916fad021475a3f00453"
ENCODER = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
RECEIVER = "7ae557604adf67be50417f59c2c2f167def9a775"


def digest(text: str) -> str:
    return sha256(text.encode()).hexdigest()


def questions(repo: str, rev: str, part: str) -> list[str]:
    import pyarrow.parquet as pq  # type: ignore[import-untyped]
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        repo, part + "-00000-of-00001.parquet", revision=rev, repo_type="dataset"
    )
    return list(pq.read_table(path, columns=["question"])["question"].to_pylist())


def screen(claims: int) -> dict[str, Any]:
    import numpy as np
    from behavioral_fingerprinting import decontamination as dc
    from sentence_transformers import SentenceTransformer
    from transformers import AutoTokenizer

    if claims != 0:
        raise PermissionError("Screening requires unused claims")
    encoder = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2",
        device="cpu",
        revision=ENCODER,
        trust_remote_code=False,
    )
    tokenizer = AutoTokenizer.from_pretrained(  # type: ignore[no-untyped-call]
        "Qwen/Qwen2.5-0.5B-Instruct", revision=RECEIVER, trust_remote_code=False
    )
    raw = dc.canonical_banks()
    prose = json.loads(
        files("behavioral_fingerprinting").joinpath("open_texts.json").read_text()
    )
    dev = questions("openai/gsm8k", GSM, "main/test")[:64]
    training = questions("openai/gsm8k", GSM, "main/train")
    rng = random.Random(1234)
    demos = [q for _ in dev for q in rng.sample(training, 5)]
    reserved = questions("allenai/ai2_arc", ARC, "ARC-Challenge/test")[:300]
    candidates = {
        "open": dev + demos,
        "P_fit": list(raw["P_fit"]),
        "P_select": list(raw["P_select"]),
        "G_cov": list(raw["G_cov"]),
        "G_cal": list(raw["G_cal"])
        + [
            q
            for k, v in sorted(prose.items())
            if k not in {"time", "geometry"}
            for q in v
        ],
        "reserved": reserved,
    }
    docs = sorted({dc._normalize(q) for group in candidates.values() for q in group})
    vectors = dict(
        zip(docs, encoder.encode(docs, normalize_embeddings=True), strict=True)
    )

    def shingles(q: str) -> set[tuple[int, ...]]:
        ids = tokenizer.encode(dc._normalize(q), add_special_tokens=False)
        return {tuple(ids[i : i + n]) for n in (8, 13) for i in range(len(ids) - n + 1)}

    banks: dict[str, list[str]] = {}
    for name, group in candidates.items():
        other = [s for texts in banks.values() for s in texts]
        if not other:
            banks[name] = group
            continue
        similarity = (
            np.stack([vectors[dc._normalize(s)] for s in group])
            @ np.stack([vectors[dc._normalize(s)] for s in other]).T
        )
        blocked = set().union(*(shingles(s) for s in other))
        banks[name] = [
            s
            for s, m in zip(group, similarity.max(axis=1), strict=True)
            if m < 0.50 and not blocked.intersection(shingles(s))
        ][: {"G_cal": 64, "reserved": 128}.get(name, 32)]
    print({k: len(v) for k, v in banks.items()}, flush=True)
    if (
        len(banks["reserved"]) != 128
        or len(banks["G_cal"]) != 64
        or min(map(len, banks.values())) < 4
    ):
        raise ValueError("Insufficient disjoint inputs")
    reports = {}
    for a, b in combinations(banks, 2):
        report = dc.blinded_preclaim_cpu_decontamination_check(
            {a: banks[a]}, {b: banks[b]}, claims=claims, embed=vectors.__getitem__
        )
        hits = sum(bool(shingles(s) & shingles(t)) for s in banks[a] for t in banks[b])
        if hits:
            raise ValueError("Token overlap")
        reports[a + "/" + b] = {**asdict(report), "token_overlap_count": hits}
    held = banks.pop("reserved")
    banks.pop("open")
    return {
        "banks": banks,
        "reports": reports,
        "encoder": ENCODER,
        "gsm": GSM,
        "arc": ARC,
        "dev": [digest(s) for s in dev],
        "demonstrations": [digest(s) for s in demos],
        "reserved": {str(reserved.index(q)): digest(q) for q in held},
    }


if __name__ == "__main__":
    import sys

    Path(sys.argv[1]).write_text(
        json.dumps(screen(int(sys.argv[2])), indent=2, sort_keys=True) + "\n"
    )
