"""Shared billing registry lookup for the Modal runner (stdlib only).

Loaded by file path from `modal_runner.py`, so it carries no relative
imports. A run is never launched unmetered by accident: when a registry
exists but the guard cannot be imported or has no sub-cap for the study,
`resolve_billing_guard` raises.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any


def registry_candidates(
    repo_root: Path, relpath: Path, anchor: Path | None = None
) -> list[Path]:
    """Shared billing registry locations, most authoritative first."""
    name = relpath.name
    paths = [repo_root / relpath, repo_root / ".local_agent_state" / name]
    if anchor is not None:
        paths[:0] = [anchor, anchor.parent.parent / ".local_agent_state" / name]
    return list(dict.fromkeys(paths))


def resolve_billing_guard(
    study_id: str, repo_root: Path, relpath: Path
) -> tuple[Any | None, Path | None]:
    """`(guard, registry)`; `(None, None)` only when no registry exists anywhere."""
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    try:
        from model_zoo.muat_lib.harness import billing_guard as bg
    except ImportError as exc:
        if any(p.is_file() for p in registry_candidates(repo_root, relpath)):
            raise RuntimeError(f"Billing guard import failed: {exc}") from exc
        return None, None
    anchor = Path(bg.CANONICAL_ANCHOR_SHARED_BILLING_REGISTRY_PATH)
    resolved = bg.resolve_shared_billing_registry_path(repo_root)
    found = [
        p
        for p in [resolved, *registry_candidates(repo_root, relpath, anchor)]
        if p.is_file()
    ]
    if not found:
        print("No shared billing registry found; launching without reservation.")
        return None, None
    guard = bg.ProjectBillingGuard(found[0])
    if study_id not in guard.load_registry().get("study_subcaps_usd", {}):
        raise RuntimeError(f"Study {study_id!r} has no sub-cap in {found[0]}.")
    return guard, found[0]
