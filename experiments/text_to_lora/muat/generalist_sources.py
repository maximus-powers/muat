"""Validation and loading of the committed family and probe registry."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

PILLARS: tuple[str, ...] = (
    "coding",
    "science_math",
    "general_knowledge",
    "knowledge_work_if",
)
SOURCE_REQUIRED_FIELDS: tuple[str, ...] = (
    "dataset_id",
    "config",
    "split",
    "prompt_field",
    "response_field",
    "revision",
)
FORBIDDEN_MULTI_DOMAIN_GROUPS: frozenset[str] = frozenset(
    {
        "mmmlu",
        "openbookqa",
        "winogrande",
        "swag",
        "essential_terms_science",
        "miscellaneous_science_qa",
        "winograd_wsc",
        "mwsc",
        "winomt",
    }
)

_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
_SPLITS_DIR = Path(__file__).resolve().parent.parent / "splits"


def validate_multi_domain_sources(doc: Mapping[str, Any]) -> dict[str, Any]:
    """Fail-closed validation of `splits/multi_domain_sources.json`."""
    families = list(doc.get("families") or [])
    if len(families) != 32:
        raise ValueError(f"Expected 32 families (8 x 4), got {len(families)}.")
    ids = [str(f.get("family_id")) for f in families]
    groups = [str(f.get("source_group_id")) for f in families]
    if len(set(ids)) != len(ids) or len(set(groups)) != len(groups):
        raise ValueError("family_id and source_group_id must be unique.")

    per_pillar: dict[str, int] = {p: 0 for p in PILLARS}
    for fam in families:
        pillar = str(fam.get("pillar"))
        if pillar not in per_pillar:
            raise ValueError(f"Unknown pillar {pillar!r} in {fam.get('family_id')}")
        per_pillar[pillar] += 1
        grp = str(fam.get("source_group_id"))
        if grp in FORBIDDEN_MULTI_DOMAIN_GROUPS:
            raise ValueError(f"Forbidden benchmark-linked source group: {grp!r}")
        for key in SOURCE_REQUIRED_FIELDS:
            if key not in fam:
                raise ValueError(f"{fam.get('family_id')} missing required key {key!r}")
        if str(fam["split"]).lower() in ("test", "eval"):
            raise ValueError(f"{fam['family_id']} uses a test/eval split.")
        if bool(fam.get("gated", False)):
            raise ValueError(f"{fam['family_id']} is gated.")
        if not _SHA40_RE.fullmatch(str(fam["revision"])):
            raise ValueError(f"{fam['family_id']} has unpinned revision.")

    if any(count != 8 for count in per_pillar.values()):
        raise ValueError(f"Expected 8 families per pillar, got {per_pillar}.")

    probes = dict(doc.get("probe_sources") or {})
    if set(probes) != set(PILLARS):
        raise ValueError("probe_sources must cover all 4 pillars.")
    probe_groups: set[str] = set()
    for pillar, src in probes.items():
        for key in SOURCE_REQUIRED_FIELDS:
            if key not in src:
                raise ValueError(f"probe_sources[{pillar}] missing key {key!r}")
        if str(src["split"]).lower() in ("test", "eval"):
            raise ValueError(f"probe_sources[{pillar}] uses a test/eval split.")
        if bool(src.get("gated", False)):
            raise ValueError(f"probe_sources[{pillar}] is gated.")
        if not _SHA40_RE.fullmatch(str(src["revision"])):
            raise ValueError(f"probe_sources[{pillar}] has unpinned revision.")
        pgrp = str(src.get("source_group_id") or "")
        if pgrp in set(groups) or pgrp in FORBIDDEN_MULTI_DOMAIN_GROUPS:
            raise ValueError(f"probe_sources[{pillar}] overlaps forbidden/train group.")
        probe_groups.add(pgrp)

    return {
        "n_families": len(families),
        "families_per_pillar": per_pillar,
        "n_packs": 8,
        "n_probe_sources": len(probes),
        "probe_groups_disjoint": len(probe_groups) == len(PILLARS),
    }


def load_multi_domain_sources(path: Path | None = None) -> dict[str, Any]:
    """Load and validate `splits/multi_domain_sources.json`."""
    target = path or (_SPLITS_DIR / "multi_domain_sources.json")
    doc = json.loads(target.read_text(encoding="utf-8"))
    validate_multi_domain_sources(doc)
    return doc
