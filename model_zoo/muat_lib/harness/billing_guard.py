"""Single Canonical Billing Guard for S2..S6, Wave-5+, & Prior-Inc Ablations.

Enforces both per-study sub-caps and the $50.00 all-time total project ceiling over
a single serialized JSON ledger registry:
1. Pre-reserves exact upper bound (timeout_sec + overhead_sec) * n_workers * rate / 3600
   BEFORE dispatching any Modal batch.
2. Retains full upper-bound reservation on failure until provider billing settles.
3. Deduplicates settled provider apps by app_id union while preserving unsettled
   in-flight / failed reservations.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class BillingCapExceededError(RuntimeError):
    """Raised fail-closed before dispatch when worst-case spend exceeds any cap."""


@dataclass(frozen=True)
class BatchReservationSpec:
    """Worst-case Modal worker batch reservation bound to actual decorated timeout."""

    study_id: str
    stage: str
    decorated_timeout_sec: int
    n_workers: int
    rate_usd_per_hr: float
    container_overhead_sec: float = 30.0

    @property
    def upper_bound_usd(self) -> float:
        """Exact worst-case USD cost for this worker batch."""
        if self.decorated_timeout_sec <= 0 or self.n_workers <= 0:
            raise ValueError("decorated_timeout_sec and n_workers must be positive.")
        total_sec = (
            float(self.decorated_timeout_sec) + float(self.container_overhead_sec)
        ) * float(self.n_workers)
        return round(total_sec * float(self.rate_usd_per_hr) / 3600.0, 6)


class ProjectBillingGuard:
    """Single-registry fail-closed billing guard across per-study & $50 project caps."""

    def __init__(
        self,
        registry_path: Path,
        *,
        global_project_cap_usd: float = 50.0,
        historical_closed_spend_usd: float = 17.646122,
    ) -> None:
        self.registry_path = registry_path
        self.global_project_cap_usd = float(global_project_cap_usd)
        self.historical_closed_spend_usd = float(historical_closed_spend_usd)

    def load_registry(self) -> dict[str, Any]:
        """Load or initialize the serialized billing registry JSON."""
        if not self.registry_path.exists():
            return {
                "schema_version": "muat_shared_billing_registry_v1",
                "global_project_cap_usd": self.global_project_cap_usd,
                "historical_closed_spend_usd": self.historical_closed_spend_usd,
                "study_subcaps_usd": {},
                "provider_settled_apps": {},
                "entries": [],
            }
        return json.loads(self.registry_path.read_text(encoding="utf-8"))

    def save_registry(self, data: dict[str, Any]) -> None:
        """Persist canonical sorted JSON billing registry."""
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self.registry_path.write_text(
            json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    def compute_effective_spend(
        self,
        data: dict[str, Any],
        study_id: str | None = None,
    ) -> float:
        """Compute effective spend under by-app provider settlement + open reservations."""
        settled: dict[str, dict[str, Any]] = data.get("provider_settled_apps", {})
        entries: list[dict[str, Any]] = data.get("entries", [])

        total = 0.0
        counted_apps: set[str] = set()
        for app_id, meta in settled.items():
            if study_id is not None and meta.get("study_id") != study_id:
                continue
            total += float(meta["cost_usd"])
            counted_apps.add(app_id)

        for ent in entries:
            if study_id is not None and ent.get("study_id") != study_id:
                continue
            app_id = str(ent.get("app_id") or "")
            if app_id and app_id in counted_apps:
                continue
            status = ent.get("status", "RESERVED")
            if status in ("RESERVED", "FAILED_RETAINED_FULL_RESERVATION"):
                total += float(ent["reserved_upper_bound_usd"])
            elif status == "COMPLETED_LOCAL":
                total += float(
                    ent.get("metered_upper_usd", ent["reserved_upper_bound_usd"])
                )
            if app_id:
                counted_apps.add(app_id)

        if study_id is None:
            total += float(
                data.get("historical_closed_spend_usd", self.historical_closed_spend_usd)
            )
        return round(total, 6)

    def reserve_batch(
        self,
        spec: BatchReservationSpec,
        *,
        study_subcap_usd: float,
        actual_worker_timeout_sec: int,
        app_id: str = "",
    ) -> str:
        """Assert worker timeout binding, check caps fail-closed, and persist reservation."""
        if spec.decorated_timeout_sec != actual_worker_timeout_sec:
            raise ValueError(
                f"Reservation timeout {spec.decorated_timeout_sec}s != actual worker "
                f"timeout {actual_worker_timeout_sec}s"
            )
        data = self.load_registry()
        data.setdefault("study_subcaps_usd", {})[spec.study_id] = float(study_subcap_usd)

        study_now = self.compute_effective_spend(data, study_id=spec.study_id)
        proj_now = self.compute_effective_spend(data, study_id=None)
        batch_ub = spec.upper_bound_usd

        if study_now + batch_ub > float(study_subcap_usd) + 1e-9:
            raise BillingCapExceededError(
                f"Study {spec.study_id} worst-case ${study_now + batch_ub:.6f} exceeds "
                f"study sub-cap ${study_subcap_usd:.2f}"
            )
        global_cap = float(data.get("global_project_cap_usd", self.global_project_cap_usd))
        if proj_now + batch_ub > global_cap + 1e-9:
            raise BillingCapExceededError(
                f"Total project worst-case ${proj_now + batch_ub:.6f} exceeds "
                f"global project cap ${global_cap:.2f}"
            )

        entry_id = f"{spec.study_id}_{spec.stage}_{int(time.time() * 1000)}"
        data.setdefault("entries", []).append(
            {
                "app_id": app_id,
                "container_overhead_sec": spec.container_overhead_sec,
                "entry_id": entry_id,
                "n_workers": spec.n_workers,
                "rate_usd_per_hr": spec.rate_usd_per_hr,
                "reserved_upper_bound_usd": batch_ub,
                "stage": spec.stage,
                "started_unix": round(time.time(), 3),
                "status": "RESERVED",
                "study_id": spec.study_id,
                "timeout_sec": spec.decorated_timeout_sec,
            }
        )
        self.save_registry(data)
        return entry_id

    def finalize_batch(
        self,
        entry_id: str,
        *,
        succeeded: bool,
        worker_elapsed_secs: list[float] | None = None,
        app_id: str = "",
        error_summary: str = "",
    ) -> dict[str, Any]:
        """Finalize a batch entry; retains full reservation if succeeded is False."""
        data = self.load_registry()
        for ent in data.get("entries", []):
            if ent["entry_id"] != entry_id:
                continue
            if app_id:
                ent["app_id"] = app_id
            if not succeeded:
                ent["status"] = "FAILED_RETAINED_FULL_RESERVATION"
                ent["metered_upper_usd"] = ent["reserved_upper_bound_usd"]
                ent["failed_unix"] = round(time.time(), 3)
                ent["error_summary"] = error_summary[:300]
            else:
                elapsed = worker_elapsed_secs or []
                ovh = float(ent.get("container_overhead_sec", 30.0))
                rate = float(ent["rate_usd_per_hr"])
                metered_sec = sum(float(s) + ovh for s in elapsed)
                metered_usd = round(metered_sec * rate / 3600.0, 6)
                ent["status"] = "COMPLETED_LOCAL"
                ent["worker_elapsed_secs"] = [round(float(s), 4) for s in elapsed]
                ent["metered_upper_usd"] = min(
                    metered_usd, float(ent["reserved_upper_bound_usd"])
                )
                ent["completed_unix"] = round(time.time(), 3)
            self.save_registry(data)
            return dict(ent)
        raise KeyError(f"Unknown reservation entry_id: {entry_id}")
