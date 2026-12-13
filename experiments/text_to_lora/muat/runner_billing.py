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


def reserve_run(
    repo_root: Path, relpath: Path, effective_study: str, mode: str,
    timeout_sec: int, actual_timeout: int, rate_usd: float, aid: str,
) -> tuple[Any, str]:
    """Reserve exactly the resources declared on the selected worker."""
    guard, registry = resolve_billing_guard(effective_study, repo_root, relpath)
    entry_id = ""
    n_workers = 2 if mode == "preflight" else 1
    if guard is not None:
        from model_zoo.muat_lib.harness.billing_guard import BatchReservationSpec

        cap = float(guard.load_registry()["study_subcaps_usd"][effective_study])
        spec = BatchReservationSpec(
            study_id=effective_study,
            stage=f"t2l_{mode.replace('-', '_')}",
            decorated_timeout_sec=timeout_sec,
            n_workers=n_workers,
            rate_usd_per_hr=rate_usd,
        )
        entry_id = guard.reserve_batch(
            spec,
            study_subcap_usd=cap,
            actual_worker_timeout_sec=actual_timeout,
            app_id=aid,
        )
        if not entry_id:
            raise RuntimeError("Billing reservation returned no entry id.")
        print(f"Reserved {entry_id} against {registry} for {effective_study}.")
    return guard, entry_id
