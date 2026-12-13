"""Test-label custody and the historical exposure index for the generalist.

`LabelCustodian` takes the confirmatory test items before any `dev` work and
returns only their public reservation (item ids, prompts, prompt digests,
pillar, preregistered cluster, scorer kind). Gold targets and hidden test
assertions live in a closure that raises until `unseal` is called with the
dev freeze receipt digest.

The exposure index (`splits/exposed_eval_index.json`) is a committed
one-way manifest of benchmark items already scored in earlier evaluations in
this repository. It is mandatory: sampling refuses to start without it.
Items opened by each confirmatory pass are appended to a ledger on the run
volume at test opening, and later runs exclude them as well.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .data import normalize_text, sha256_text
from .generalist_data import extract_instance_stem
from .generalist_scoring import infer_scorer_kind
from .runtime import write_json_atomic

EXPOSURE_INDEX_PATH = (
    Path(__file__).resolve().parent.parent / "splits" / "exposed_eval_index.json"
)
EXPOSURE_INDEX_SCHEMA = "exposed_eval_index/v1"
OPENED_LEDGER_NAME = "generalist_opened_items.json"


class SealedLabelError(PermissionError):
    """Raised when test gold is requested before the dev freeze completes."""


class LabelCustodian:
    """Holds sealed test gold; exposes only the public reservation."""

    def __init__(self, items: Sequence[Mapping[str, Any]]) -> None:
        ids = [str(it["item_id"]) for it in items]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate item ids in the test reservation.")
        sealed = {str(it["item_id"]): dict(it["gold"]) for it in items}
        state: dict[str, str | None] = {"freeze_sha256": None}
        self.reservation: list[dict[str, Any]] = []
        for it in items:
            prompt = str(it["prompt"])
            stem = str(it.get("stem") or extract_instance_stem(prompt))
            fam = str(it.get("family_id") or it["sub_benchmark"])
            self.reservation.append(
                {
                    "item_id": str(it["item_id"]),
                    "pillar": str(it["pillar"]),
                    "cluster_id": str(it["cluster_id"]),
                    "sub_benchmark": str(it["sub_benchmark"]),
                    "prompt": prompt,
                    "stem": stem,
                    "prompt_sha256": sha256_text(normalize_text(prompt)),
                    "stem_sha256": sha256_text(normalize_text(stem)),
                    "scorer_kind": infer_scorer_kind(it["gold"], family_id=fam),
                }
            )

        def _gold(item_id: str) -> dict[str, Any]:
            if state["freeze_sha256"] is None:
                raise SealedLabelError(
                    "Test gold is sealed until the dev freeze receipt is written."
                )
            return dict(sealed[item_id])

        def _unseal(freeze_sha256: str) -> None:
            if not freeze_sha256 or len(freeze_sha256) != 64:
                raise ValueError("unseal needs the 64-hex dev freeze receipt digest.")
            state["freeze_sha256"] = freeze_sha256

        def _status() -> str | None:
            return state["freeze_sha256"]

        self._gold: Callable[[str], dict[str, Any]] = _gold
        self._unseal: Callable[[str], None] = _unseal
        self._status: Callable[[], str | None] = _status

    @property
    def sealed(self) -> bool:
        return self._status() is None

    @property
    def unsealed_by(self) -> str | None:
        return self._status()

    def unseal(self, freeze_sha256: str) -> None:
        self._unseal(freeze_sha256)

    def gold(self, item_id: str) -> dict[str, Any]:
        return self._gold(item_id)

    def prompt_digests(self) -> set[str]:
        return {r["prompt_sha256"] for r in self.reservation}

    def stem_digests(self) -> set[str]:
        return {r["stem_sha256"] for r in self.reservation}


def assert_reservation_disjoint(
    custodian: LabelCustodian, **pools: Sequence[str]
) -> dict[str, int]:
    """Reserved test prompts and stems must not reappear in any named pool."""
    reserved = custodian.prompt_digests() | custodian.stem_digests()
    hits: dict[str, int] = {}
    for name, texts in pools.items():
        pool_digests = {sha256_text(normalize_text(t)) for t in texts} | {
            sha256_text(normalize_text(extract_instance_stem(t))) for t in texts
        }
        hits[name] = len(reserved & pool_digests)
    bad = {k: v for k, v in hits.items() if v}
    if bad:
        raise ValueError(f"Reserved test prompts overlap other pools: {bad}")
    return hits


def load_exposure_index(path: Path = EXPOSURE_INDEX_PATH) -> dict[str, Any]:
    """Load the committed exposure index; fail closed when it is absent."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Exposure index {path} is required before sampling a test panel."
        )
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("schema") != EXPOSURE_INDEX_SCHEMA:
        raise ValueError(f"Unexpected exposure index schema {doc.get('schema')!r}.")
    ids = list(doc["canonical_item_ids"])
    if len(ids) != len(set(ids)) or len(ids) != int(doc["n_items"]):
        raise ValueError("Exposure index item ids are duplicated or miscounted.")
    return doc


def exposed_livecodebench_ids(index: Mapping[str, Any]) -> set[str]:
    """LiveCodeBench question ids listed in the index (`livecodebench:<qid>`)."""
    prefix = "livecodebench:"
    return {
        i[len(prefix) :] for i in index["canonical_item_ids"] if i.startswith(prefix)
    }


def load_opened_ledger(volume_dir: Path) -> dict[str, Any]:
    path = volume_dir / OPENED_LEDGER_NAME
    if not path.is_file():
        return {"item_ids": [], "texts": [], "opened_runs": []}
    return json.loads(path.read_text(encoding="utf-8"))


def record_opened_items(
    volume_dir: Path,
    reservation: Sequence[Mapping[str, Any]],
    *,
    run_label: str,
) -> dict[str, Any]:
    """Append the reservation opened by this run to the volume ledger."""
    ledger = load_opened_ledger(volume_dir)
    new_ids = [r["item_id"] for r in reservation]
    new_texts = [str(r.get("stem") or r["prompt"]) for r in reservation]
    ids = list(dict.fromkeys([*ledger["item_ids"], *new_ids]))
    texts = list(dict.fromkeys([*ledger["texts"], *new_texts]))
    doc = {
        "item_ids": ids,
        "texts": texts,
        "opened_runs": [*ledger["opened_runs"], run_label],
    }
    write_json_atomic(volume_dir / OPENED_LEDGER_NAME, doc)
    return doc
