"""Validate the independent Fit sources and the original probe and prose panels."""

from __future__ import annotations

import gzip
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from metrics import Row, canonical, check, sha

ROOT = Path("/out")
DEST = ROOT / "native1536"
ATLAS = Path("/atlas")
HYPER = Path("/hyper")
PREVIOUS = "376bfb9ce6b40786e84b0b270bbe04e48b959c5c8574ec60c00fd2c4639852f1"
PROSE = "4a1dd907b3cd4410ba4f5b35df16edaf9436768c0decf1e91ee167e2035b9d90"
TOKENIZER = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
TEACHERS = {
    "smollm": (
        "HuggingFaceTB/SmolLM-1.7B",
        "teachers/6",
        "6ae489e54654605c859dec0fe2ba636baf64399dffe01ec44b3311778b269857",
    ),
    "falcon": (
        "tiiuae/Falcon3-1B-Base",
        "teachers/45",
        "96c1b62711ea59cb36cf4ab46cc551fc64b2168ac0a288448026088fb9ec7f4a",
    ),
    "qwen": ("Qwen/Qwen2.5-3B", "native1536/inputs/Qwen2.5-3B", TOKENIZER),
    "phi": (
        "microsoft/Phi-3.5-mini-instruct",
        "native1536/inputs/Phi-3.5-mini-instruct",
        "9e2ae3d66819f163cdcfedba5078f3a3af8118c2712491ed60912f77886bda6f",
    ),
}
COMMON = {"mmlu_pro", "minerva_math", "humaneval"}
WIDTH, HEADS, INNER, VOCAB = 1536, 24, 11008, 152064
SEED = 5101536
DAMPING = 0.1


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_bank(atlas: Row) -> None:
    rows = [atlas["candidates"][r.lower()] for r, _, _ in TEACHERS.values()]
    check(len({row["component"] for row in rows}) == 4, "Teacher ancestry")
    for row in rows:
        check(re.fullmatch("[0-9a-f]{40}", row["revision"]) is not None, "Teacher pin")
        for suite in COMMON:
            s = row["screens"][suite]
            check(
                s["ast_clean"]
                and s["token_clean"]
                and s["provenance"] == "direct"
                and row["identity"] in atlas["routes"][suite],
                "Teacher eligibility",
            )


def sources(name: str, tmp: Path) -> Row:
    from safetensors import safe_open

    prev = ROOT / "frozen/development.json.gz"
    check(digest(prev) == PREVIOUS, "Earlier archive")
    dev = json.loads(gzip.decompress(prev.read_bytes()))
    atlas = dev["atlas"]
    verify_bank(atlas)
    for key, expected in atlas["sources"].items():
        check(digest(ATLAS / "bundle" / key) == expected, "Atlas source")
    repo, relative, tokenizer = TEACHERS[name]
    source = atlas["candidates"][repo.lower()]
    key = repo.replace("/", "__") + ".json"
    cfg = ROOT / "configs" / key
    pin = json.loads((ATLAS / "pins" / key).read_bytes())
    check(
        pin["repo"] == repo
        and pin["revision"] == source["revision"]
        and sha(canonical(pin["shards"])) == source["identity"],
        "Checkpoint identity",
    )
    origin = ROOT / relative
    check(
        digest(cfg) == dev["fitted"]["files"]["configs/" + key]
        and digest(origin / "tokenizer.json") == tokenizer,
        "Configuration or vocabulary",
    )
    (tmp / "config.json").write_bytes(cfg.read_bytes())
    index = {}
    for filename, expected in pin["shards"].items():
        path = origin / filename
        check(
            path.suffix == ".safetensors" and digest(path) == expected, "Teacher shard"
        )
        (tmp / filename).symlink_to(path)
        with safe_open(str(path), framework="pt") as f:
            for k in f.keys():
                check(k not in index, "Duplicate tensor")
                index[k] = filename
    if len(pin["shards"]) > 1:
        (tmp / "model.safetensors.index.json").write_bytes(
            canonical(dict(metadata={}, weight_map=index))
        )
    (tmp / "tokenizer.json").symlink_to(origin / "tokenizer.json")
    for filename in ("screen.json", "bank.safetensors"):
        check(
            digest(HYPER / filename) == dev["fitted"]["source"][filename],
            "Probe source",
        )
    check(
        digest(ROOT / "tokenizer/tokenizer.json") == TOKENIZER
        and digest(ROOT / "prose.json") == PROSE,
        "Development panel",
    )
    return dict(
        repo=repo,
        revision=pin["revision"],
        component=source["component"],
        shards=pin["shards"],
        tokenizer=tokenizer,
        config=digest(cfg),
        trust_remote_code=False,
    )


def queries() -> tuple[Any, Any, Any, Row]:
    import torch
    from safetensors.torch import load_file

    screen = json.loads((HYPER / "screen.json").read_bytes())
    check(
        not any(screen["hits"].values()) and screen["max_cosine"] < screen["threshold"],
        "Probe screen",
    )
    bank = load_file(str(HYPER / "bank.safetensors"))["states"]
    # Cover the lexical variation needed for a full-rank Gram, plus both stress strata.
    sizes = [4096, 512, 512]
    rng = torch.Generator().manual_seed(SEED)
    indices = []
    for tag, count in enumerate(sizes):
        valid = torch.where(
            (bank[:, 0] == tag) & (bank[:, 1] < screen["assigned_ids"])
        )[0]
        indices.append(valid[torch.randperm(len(valid), generator=rng)[:count]])
    chosen = torch.cat(indices)
    sequences = []
    positions = []
    for _, token, j, pos in bank[chosen].tolist():
        prefix = screen["prefix_ids"][j] + ([token] if j == 1 else [])
        sequences.append(torch.tensor([*prefix, token]))
        positions.append(torch.tensor([*range(len(prefix)), pos]))
    pad = torch.nn.utils.rnn.pad_sequence
    return (
        pad(sequences, batch_first=True).cuda(),
        pad(positions, batch_first=True).cuda(),
        torch.tensor([len(s) - 1 for s in sequences], device="cuda"),
        dict(
            bank=screen["sha256"], counts=sizes, indices=sha(canonical(chosen.tolist()))
        ),
    )
