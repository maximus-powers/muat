"""Pool assembly: pinned root-only snapshots, tokenizer and dense screens.

Order of operations:

1. Whole lineage groups of the census pool are assigned to train, val and
   test before any screen runs, so screening can only remove checkpoints,
   never move a group between splits.
2. Tokenizer files alone are fetched first. A checkpoint whose tokenizer
   disagrees with the anchor's on the shared base vocabulary or the chat
   delimiters (on a fixed multi-domain packet), or whose chat template does
   not yield flat token ids, is recorded as `tokenizer_mismatch` and its
   weights are never downloaded.
3. Weights (exact root-level shards only) are fetched and screened at one
   layer for clones and low-rank deltas.
4. The surviving split must still hold at least 6 val and 5 test lineage
   groups, or the run stops.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .census import ANCHOR_REPO, ROOT_SNAPSHOT_FILES, snapshot_files
from .operators import SafetensorsReader, classify_screen, delta_screen, trunk_entries
from .splits import assign_lineage_splits, require_group_floors, split_group_counts
from .tokens import tokenizer_compatibility

SCREEN_LAYER = 14
TOKENIZER_FILES = tuple(
    f for f in ROOT_SNAPSHOT_FILES
    if f not in ("generation_config.json", "model.safetensors.index.json")
)


def fetch(repo: str, sha: str | None, cache: Path, files: list[str]) -> Path:
    """Download exactly the listed root-level files at a pinned commit."""
    from huggingface_hub import snapshot_download

    if any("/" in f or any(c in f for c in "*?[]") for f in files):
        raise ValueError(f"{repo}: only exact root-level file names are allowed")
    return Path(snapshot_download(repo, revision=sha, cache_dir=str(cache),
                                  allow_patterns=list(files)))


def fetch_record(rec: dict[str, Any], cache: Path) -> Path:
    return fetch(rec["repo_id"], rec["commit_sha"], cache, snapshot_files(rec))


def weight_screen(anchor: SafetensorsReader, ckpt: SafetensorsReader) -> str:
    entries = [e for e in trunk_entries() if e[1] == SCREEN_LAYER and e[3] == "linear"]
    return classify_screen([
        delta_screen(ckpt(n).float() - anchor(n).float(), anchor(n))
        for n, *_ in entries
    ])


def screen_pool(
    recs: dict[str, dict[str, Any]], pool: list[str], cache: Path, seed: int
) -> dict[str, Any]:
    """Split, tokenizer pre-screen, dense screen and post-screen group floors."""
    from .generation import load_tokenizer

    split_all = assign_lineage_splits(pool, anchor=ANCHOR_REPO, seed=seed)
    anchor_dir = fetch_record(recs[ANCHOR_REPO], cache)
    anchor_tok = load_tokenizer(anchor_dir)
    anchor = SafetensorsReader(anchor_dir)
    screens: dict[str, str] = {}
    tokenizer_checks: dict[str, dict[str, Any]] = {}
    dirs: dict[str, Path] = {}
    for r in pool:
        rec = recs[r]
        tok_dir = fetch(r, rec["commit_sha"], cache, list(TOKENIZER_FILES))
        try:
            check = tokenizer_compatibility(anchor_tok, load_tokenizer(tok_dir))
        except (ValueError, TypeError, KeyError, OSError) as exc:
            check = {"compatible": False, "examples": [f"load:{type(exc).__name__}"]}
        tokenizer_checks[r] = check
        if not check["compatible"]:
            screens[r] = "tokenizer_mismatch"
            continue
        dirs[r] = fetch_record(rec, cache)
        screens[r] = weight_screen(anchor, SafetensorsReader(dirs[r]))
    kept = [r for r in pool if screens[r] == "dense"]
    counts = split_group_counts(split_all, kept)
    require_group_floors(counts, val=6, test=5)
    return {
        "anchor_dir": anchor_dir,
        "anchor": anchor,
        "dirs": dirs,
        "pool": kept,
        "screens": screens,
        "tokenizer_checks": tokenizer_checks,
        "splits_before_screen": split_all,
        "split_of": {r: split_all[r] for r in kept},
        "group_counts_before_screen": split_group_counts(split_all),
        "group_counts": counts,
    }
