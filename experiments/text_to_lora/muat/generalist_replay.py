"""Read-only replay of the opened panel, before loading a backbone or test gold."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, BinaryIO

from .data import normalize_text
from .generalist_candidates import DECODER, GeneralistConfig
from .generalist_custodian import (
    EXPOSURE_INDEX_PATH,
    OPENED_LEDGER_NAME,
    LabelCustodian,
    load_exposure_index,
)
from .generalist_entry import load_generalist_inputs
from .generalist_panel import CANDIDATE_DIR, CANDIDATE_FILE
from .generalist_runner import reserve_generalist_inputs
from .generalist_scoring import KIND_CODE, VERIFIED_KINDS, infer_scorer_kind
from .runtime import sha256_file

VOLUME_ROOT = Path("/vol")
SOURCE_RUN_ID = "qwen15b_generalist_10b67a8f"
LCB_REVISION = "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"
VERIFIED_COUNTS = {
    "coding": 87,
    "general_knowledge": 96,
    "knowledge_work_if": 93,
    "science_math": 158,
}


@dataclass(frozen=True)
class SourcePins:
    dev_receipts_sha256: str
    opened_ledger_sha256: str
    model_bf16_sha256: str
    config_sha256: str
    model_bytes: int


SOURCE_PINS = SourcePins(
    "8cdf3d6e8944d6a9161893f0d95fc3aa4f1255fc828f2a6d877d25882a4f2ea4",
    "5ac58a14f02db7b7bda53c8fd82ca10e6c5c8acb01939036dc6801abdef41f33",
    "065d2a38a92108db5eb68812428b38c1f1fc9b9ea020568224d9e6663a3f0029",
    "7cbf73d06ebae82aa66c46be28cf66749261ccbf38c90e87c8108d989803d94d",
    3554284644,
)


@dataclass
class Replay:
    source_dir: Path
    pins: SourcePins
    dev: dict[str, Any]
    cfg: GeneralistConfig
    packs: list[dict[str, Any]]
    probes: dict[str, list[str]]
    custodian: LabelCustodian
    witness: dict[str, Any]


def require_equal(label: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        raise ValueError(f"Frozen generalist mismatch: {label}")


def _pinned_json(path: Path, expected: str) -> dict[str, Any]:
    raw = path.read_bytes()
    require_equal(f"{path.name} SHA-256", hashlib.sha256(raw).hexdigest(), expected)
    return json.loads(raw)


@contextmanager
def verified_checkpoint(directory: Path, pins: SourcePins) -> Iterator[BinaryIO]:
    """Hash and deserialize through the same open file descriptor."""
    path = directory / CANDIDATE_FILE
    _pinned_json(directory / "config.json", pins.config_sha256)
    with path.open("rb") as handle:
        require_equal("model size", handle.seek(0, 2), pins.model_bytes)
        handle.seek(0)
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
        require_equal("model SHA-256", digest.hexdigest(), pins.model_bf16_sha256)
        handle.seek(0)
        yield handle


def pre_open_history(
    ledger: dict[str, Any], dev_sha: str, expected_ids: list[str]
) -> tuple[dict[str, Any], list[str]]:
    """Remove exactly one ordered block in memory, retaining every other row.

    The original writer stores digest strings and independently deduplicated
    flat arrays. Reject missing, repeated or ambiguous boundaries.
    """
    runs = ledger["opened_runs"]
    ids, texts = ledger["item_ids"], ledger["texts"]
    require_equal("unique opening", runs.count(dev_sha), 1)
    require_equal("aligned ledger", len(ids), len(texts))
    require_equal("unique ledger IDs", len(set(ids)), len(ids))
    require_equal("unique ledger stems", len(set(texts)), len(texts))
    start = ids.index(expected_ids[0])
    end = start + len(expected_ids)
    require_equal("ordered ledger IDs", ids[start:end], expected_ids)
    pos = runs.index(dev_sha)
    require_equal("opening prefix", start == 0, pos == 0)
    require_equal("opening suffix", end == len(ids), pos == len(runs) - 1)
    return {
        "opened_runs": runs[:pos] + runs[pos + 1 :],
        "item_ids": ids[:start] + ids[end:],
        "texts": texts[:start] + texts[end:],
    }, texts[start:end]


def _verify_items(
    panel: list[dict[str, Any]], inputs: dict[str, Any], stems: list[str]
) -> str:
    """Re-derive each binding from original family rows and pinned scorer code."""
    bindings = {}
    for pack in inputs["packs"]:
        for pillar, family in pack.items():
            for i, row in enumerate(family.test):
                kind = infer_scorer_kind(
                    {"reference": row["response"]}, family_id=family.family_id
                )
                bindings[f"{family.family_id}:test{i}"] = (
                    pillar, family.family_id, kind
                )
    for item in inputs["lcb_items"]:
        if not item["tests"] or not item["has_private_tests"]:
            raise ValueError("LiveCodeBench hidden tests missing")
        bindings[item["item_id"]] = ("coding", item["item_id"], KIND_CODE)
    manifest = []
    for row, stem in zip(panel, stems, strict=True):
        iid = row["item_id"]
        require_equal("ordered stem", normalize_text(row["stem"]), normalize_text(stem))
        pillar, cluster, scorer = bindings[iid]
        verified = scorer in VERIFIED_KINDS
        require_equal("pillar", row["pillar"], pillar)
        require_equal("cluster_id", row["cluster_id"], cluster)
        require_equal("scorer", row["scorer_kind"], scorer)
        require_equal("verified", row["verified"], verified)
        manifest.append([iid, row["stem_sha256"], pillar, cluster, scorer, verified])
    return hashlib.sha256(json.dumps(manifest).encode()).hexdigest()


def rehydrate(
    volume_root: Path,
    source_run_id: str = SOURCE_RUN_ID,
    *,
    pins: SourcePins | None = None,
) -> Replay:
    """Validate immutable inputs and replay reservation without a ledger write."""
    if not source_run_id or "/" in source_run_id or source_run_id.startswith("."):
        raise ValueError("Invalid source run ID")
    if source_run_id == SOURCE_RUN_ID:
        if pins is not None:
            require_equal("production pins", pins, SOURCE_PINS)
        pins = SOURCE_PINS
    elif pins is None:
        raise ValueError("Unknown source requires explicit source pins")
    runs = volume_root / "runs"
    cache = volume_root / "cache"
    source = runs / source_run_id / "generalist"
    if (source / "generalist_confirmatory.json").exists():
        raise ValueError("Source already has confirmatory results")
    dev = _pinned_json(
        source / "generalist_dev_receipts.json", pins.dev_receipts_sha256
    )
    ledger = _pinned_json(cache / OPENED_LEDGER_NAME, pins.opened_ledger_sha256)
    with verified_checkpoint(source / CANDIDATE_DIR, pins):
        pass
    require_equal("frozen candidate", dev["freeze"]["frozen_candidate"], DECODER)
    require_equal(
        "selection seal", dev["freeze"]["test_opened_during_selection"], False
    )
    require_equal("dev seal", dev["test_opened"], False)
    expected = dev["test_reservation"]
    if source_run_id == SOURCE_RUN_ID:
        require_equal("reservation size", len(expected["item_ids"]), 788)
        require_equal(
            "verified counts", expected["verified_by_pillar"], VERIFIED_COUNTS
        )
        require_equal("Gate 0", dev["gate0"]["passed"], False)
    prior, stems = pre_open_history(
        ledger, pins.dev_receipts_sha256, expected["item_ids"]
    )
    require_equal(
        "exposure index SHA-256", sha256_file(EXPOSURE_INDEX_PATH),
        "42181006c1049327087a7e71eaf4b7afc87987ba786f99483f2bb1a1469603e4",
    )
    require_equal(
        "scoring rules SHA-256",
        sha256_file(Path(__file__).with_name("generalist_scoring.py")),
        "a7a52ea7b588fd67606bde5631e37eee589abf0d43afa9788e2c2fa8ee15cfaf",
    )
    require_equal(
        "family and probe registry SHA-256",
        sha256_file(EXPOSURE_INDEX_PATH.with_name("multi_domain_sources.json")),
        "95b84becdf8731b480d15493c7f7ead45ce15a86deabffcc72a1b70cbd4faa83",
    )
    index = load_exposure_index()
    require_equal("exposure index", index["n_items"], expected["exposure_index_items"])
    cfg = GeneralistConfig(**dev["config"])
    inputs = load_generalist_inputs(
        cache, cfg, index, prior, runs_root=runs, n_packs=8,
        lcb_items=40, lcb_revision=LCB_REVISION, read_only=True,
    )
    custodian, public, report = reserve_generalist_inputs(index, **inputs)
    require_equal("reservation fields", report.keys(), expected.keys())
    for key in expected:
        require_equal(key, report[key], expected[key])
    panel = custodian.reservation
    require_equal("ordered IDs", [r["item_id"] for r in panel], expected["item_ids"])
    manifest_sha = _verify_items(panel, inputs, stems)
    witness = {
        **asdict(pins),
        "source_run_id": source_run_id,
        "lcb_revision": LCB_REVISION,
        "seed": cfg.seed,
        "n_packs": len(public),
        "n_lcb": len(inputs["lcb_items"]),
        "n_prior_opened_items": len(prior["item_ids"]),
        "opened_ledger_size": len(ledger["item_ids"]),
        "exposure_index_items": index["n_items"],
        "ordered_ids_matched": len(panel),
        "ordered_stems_matched": len(stems),
        "verified_by_pillar": report["verified_by_pillar"],
        "n_verified": sum(report["verified_by_pillar"].values()),
        "disjoint_hits": report["disjoint_hits"],
        "n_dropped": report["n_dropped"],
        "replayed_item_bindings_sha256": manifest_sha,
        "gate0_passed": dev["gate0"]["passed"],
    }
    return Replay(
        source, pins, dev, cfg, public, inputs["probe_prompts"], custodian, witness
    )


def verify_generalist_resume_rehydration(
    volume_root: Path = VOLUME_ROOT,
    source_run_id: str = SOURCE_RUN_ID,
    *,
    pins: SourcePins | None = None,
) -> dict[str, Any]:
    """CPU witness for a read-only volume. Keep HF caches on writable scratch."""
    return rehydrate(volume_root, source_run_id, pins=pins).witness
