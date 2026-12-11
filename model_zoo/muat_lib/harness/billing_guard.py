"""Single Canonical Billing Guard for S1-R+, S2..S6, Wave-5+, & Prior-Inc Ablations.

Enforces both per-study sub-caps and the $50.00 all-time total project ceiling over
a single serialized JSON ledger registry:
1. Pre-reserves exact upper bound (timeout_sec + overhead_sec) * n_workers * rate / 3600
   BEFORE dispatching any Modal batch.
2. Retains full upper-bound reservation on failure.
3. Reconciles `max(provider_settled, sum(local_obligations_for_app_id))` per non-empty
   `app_id` before summing across apps (never collapsing empty-`app_id` reservations).
4. Serializes `check + reserve`, `finalize`, and provider sync across concurrent
   processes and git worktrees via an exclusive OS file lock (`fcntl.flock`) + atomic
   `tmp -> os.replace` write.
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import math
import os
import subprocess
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Explicit one-time external verifier & historical app ID attribution table
KNOWN_EXTERNAL_APP_STUDY_MAP: dict[str, str] = {
    # S1-R independent review apps (booked once per ID)
    "ap-LPFKggHl7oCEa8cktFyyIO": "s1r",
    "ap-7lHodJH5BxR0anVEJJvuUw": "s1r",
    "ap-gMvB8STt9Rn1tqZYB7D71R": "s1r",
    "ap-bGNhLwHKvLTtaeEu96d54Z": "s1r",
    "ap-tnvX23nyozFcSBEZ0EgjXB": "s1r",
    "ap-mSA5ZM8syAaRcclNhNJ1rm": "s1r",
    "ap-siTihGqMVk7R8kh052lRvn": "s1r",
    "ap-gf5QjyiH6SWMER6heYrZ1i": "s1r",
    "ap-4DgOqxlLzwFmWNLSuqX1f8": "s1r",
    "ap-HtO6YUIcw2bzIjBITNiXna": "s1r",
    "ap-B1phO8R3hX3kszKoYPusX3": "s1r",
    "ap-AUYCLonCAiSvEs2XADZeSX": "s1r",
    "ap-o2y73vdqIJ12WMuQpnimIu": "s1r",
    "ap-6bcgdGyO5wHWficO9cpKgh": "s1r",
    # Wave-5+ & prior Lean wave independent review apps (booked once per ID)
    "ap-231GNefmvoE9WyOIItBXR6": "lean_waves",
    "ap-OSEvZTVznqmXxlOF4DSjOE": "lean_waves",
    "ap-5PxYC0vTZcs7ZHyyX1WFav": "lean_waves",
    "ap-qi3P0OoZK7U32hQkVSYlXV": "lean_waves",
    "ap-jEvn0bf8REEseSFePIYajq": "lean_waves",
    "ap-ElPqlZ76KjnHuddR8d7K6Z": "lean_waves",
    "ap-GyoAIuKVBs8oE4wpETlJGr": "lean_waves",
    "ap-ITe4TfScU43sfXaR1FeM0k": "lean_waves",
    "ap-d1WjwgPhgIlV1uL4RCkUcc": "lean_waves",
    "ap-1GwKCk0nRwpjUvQqkcANih": "lean_waves",
    "ap-Euw4weKiKVbRbd85DCXxQI": "lean_waves",
    # Prior-Inc-1..4 ablation lane independent review apps (booked once per ID)
    "ap-vrZBfgnBuuKu0ev1ztANnA": "ablation_lane",
    "ap-xiqhB56nyesDgJA07pPZ2W": "ablation_lane",
    "ap-dL5vTNknKo7OYfxyY33a6n": "ablation_lane",
    "ap-zABGyHDrZvTyaqRbj0iERV": "ablation_lane",
    # Real-HF pilot independent review & reconciled pilot CPU diagnostic apps (booked once per ID)
    "ap-dIi9tvYrc2KxAT8YSH8tJf": "real_hf_pilot",
    "ap-Dgh2EDmId4fFALZd0NVfB2": "real_hf_pilot",
    "ap-uORKIxlnY9wMaDDNfv41Px": "real_hf_pilot",
    "ap-WDg071rcq3TR2XT7n2HXdE": "real_hf_pilot",
    "ap-a8HmclQVysqTouDjWOI1SC": "real_hf_pilot",
    "ap-4U2HiqgspcoAgoLvoumiBu": "real_hf_pilot",
    "ap-AYSlskzFrCzxSCBZoj0KvX": "real_hf_pilot",
    "ap-8v9VRMQb8aKdICCo53hFJ7": "real_hf_pilot",
    "ap-7catCCBWjsUrHKsX0vSIhf": "real_hf_pilot",
    "ap-yNzb8sd9VJGIpiJF6RdEfC": "real_hf_pilot",
    "ap-F627onGj9tKKNGMLa02mXp": "real_hf_pilot",
    "ap-CqAwLrnr3SoTMjEht6CUDN": "real_hf_pilot",
    "ap-OCs5j0YlHgy5fBwNdJrzTj": "real_hf_pilot",
    "ap-uZqH1HWNftzzkRhONwbsE9": "real_hf_pilot",
    "ap-VHlKJ3oMLolxsAWuNdB7qb": "real_hf_pilot",
    "ap-v8HGfEKe2BHN3zUnmhRFc5": "real_hf_pilot",
    "ap-zN0WVQ1FliXNlwMUsakYr3": "real_hf_pilot",
    "ap-hccLDUlX69e6t4AG7RCMJO": "real_hf_pilot",
    # Independent fresh-context Gemini-4-Neon adversarial verifier apps (booked once per ID)
    "ap-NgfpTc7zQpo9IESFqEf1ZI": "neon_independent_verifiers",
    "ap-4sOmypAx8iIloe7yxADFkY": "neon_independent_verifiers",
    "ap-T4Lfr56ce6oPKxSjPkli9K": "neon_independent_verifiers",
    "ap-pk69X1Sal1SUJEx7XdL1kN": "neon_independent_verifiers",
    "ap-KriCgdOjM8uJ9ZitjBRzTE": "neon_independent_verifiers",
    "ap-6BHep5GWvR4hQ2wf8FL9XF": "neon_independent_verifiers",
    "ap-t42Op8eTAux0oebE7T4WMl": "neon_independent_verifiers",
    "ap-18KLF3nmiUKWHRuhmckGx6": "neon_independent_verifiers",
    "ap-bJRgwzVo8oeXSyt1L8gcHB": "neon_independent_verifiers",
    "ap-RmBT5RpKVfZZal8oG8ZmZT": "neon_independent_verifiers",
    "ap-3I8fET6cKcq7L3LuQT2y2b": "neon_independent_verifiers",
    "ap-G7DjvuAUq3GQmuwpCzk4ZT": "neon_independent_verifiers",
    "ap-x0QFkvV8wsKfdgMH9VqAPL": "neon_independent_verifiers",
    "ap-wd0sb1RHn8SwTxz7OgdCZk": "neon_independent_verifiers",
    "ap-7thIopWq7agIj5hRDzk8E6": "neon_independent_verifiers",
    "ap-F9nsGmpx3SCDEWWd8BZCSc": "neon_independent_verifiers",
    "ap-pCyN0H9UY8t5OYla6JHDkj": "neon_independent_verifiers",
    "ap-fvuG2pp5BMYoc4uiTJjLVn": "neon_independent_verifiers",
    "ap-tajVGnhyGDRJybcLa46kQJ": "neon_independent_verifiers",
    "ap-CBm8VRmiDEvXl5FrXNSPpa": "neon_independent_verifiers",
    "ap-1Nv2dlYipxL4cgpdHkUsie": "neon_independent_verifiers",
    # Lane B Multi-Scale B=1..10 Complexity Sweep apps (booked once per ID)
    "ap-71Iaur902O9FQFXvg9DZHD": "lane_b_b10_multiscale",
    "ap-gsAYeRy4oOaoS5jIloLA4v": "lane_b_b10_multiscale",
    "ap-ObJSpWTDo5mK0XmjMSlJNQ": "lane_b_b10_multiscale",
    "ap-6VXIz3jewYgqlhu4NA82Bk": "lane_b_b10_multiscale",
    "ap-2ma4fNorxh3ocNOEDQp66q": "lane_b_b10_multiscale",
    "ap-dgXd3D19b6wVJK43bE0SoF": "lane_b_b10_multiscale",
    "ap-rTbUWshEVvwVrFNiOfKTWt": "lane_b_b10_multiscale",
    "ap-IMXwS5uuV22imwDAVSOpu0": "lane_b_b10_multiscale",
    "ap-OjRijG4wZ8hG9i566TUFhT": "lane_b_b10_multiscale",
    "ap-vluwVzO2HeDHtMES22dd9E": "lane_b_b10_multiscale",
    "ap-0TJ6eMZL96zr4r9MbQl6CZ": "lane_b_b10_multiscale",
    # Lane C Full-Checkpoint INT8/INT4 Training -> FP32 Transfer apps (booked once per ID)
    "ap-IqoZ9yOkcLKfwBSVomLXmb": "lane_c_full_quant_transfer",
    "ap-T4uCeuAVN9AnS40dNc1e3H": "lane_c_full_quant_transfer",
    "ap-N8wdZ0sUPmQVtWqZJ3HKtZ": "lane_c_full_quant_transfer",
    "ap-YgIYXsNM1oGX27zNUvHaqR": "lane_c_full_quant_transfer",
    "ap-Vy9ncO7BHxvEfF2L8LdYsC": "lane_c_full_quant_transfer",
    "ap-1TafNh5A2gvbsRaLSE4nwI": "lane_c_full_quant_transfer",
    "ap-DS65VGrnWwHBmqgnM7UV8M": "lane_c_full_quant_transfer",
    "ap-w9j4EgZ6uYx2vDCTAobva0": "lane_c_full_quant_transfer",
    "ap-9wB4LgVKnaLM6fwTkts8Pb": "lane_c_full_quant_transfer",
    "ap-qqFFgkVqvLdPrmN79TzCjg": "lane_c_full_quant_transfer",
    "ap-WDUQOorpYeiwFwFBxpVUyX": "lane_c_full_quant_transfer",
    "ap-gNzkxAks15CoCScMD2A7RS": "lane_c_full_quant_transfer",
    "ap-yp2Eoi6DcLHXLtSfMNcFmX": "lane_c_full_quant_transfer",
    "ap-1JWRpKaog3Q9tSTGRp1K5j": "lane_c_full_quant_transfer",
    "ap-6MZAvtu5qlSpMKnfI8FEjP": "lane_c_full_quant_transfer",
    # Docs & related-works library builder apps (booked once per ID)
    "ap-1M9m60A2pVHjo1KT1rmRki": "docs_infra",
    "ap-61Nk5UCf1SLup4Hk0rvHZy": "docs_infra",
    # Archived S1 & wide-30k external review apps
    "ap-6Smh09mJy1upMgXpfBB7bc": "s_prior",
    "ap-L9tZoPEhQ4J7MS14TTJqOC": "s_prior",
    "ap-xIBxMRgluVsEHRJnEJeaNJ": "s_prior",
    "ap-uVB1N8GPRdFWW7PC1pEWJz": "s_prior",
    "ap-R5VSq78O8xZ62jw1pZyzXl": "s_prior",
    "ap-tqNuUrmd7brmas0khCAQ1a": "s_prior",
    "ap-BxOv2Y4KJ1blkFZE1kTgh7": "s_prior",
    "ap-ZShPibgj7mfWwLFAEqH0Qd": "s_prior",
    "ap-eHTizcH6zdakiaRe3EzmNA": "s_prior",
    "ap-IO5oNLHpJFg0pLHqSKMPiP": "s_prior",
    "ap-hwAi99JR4q9uOJJ2ELLYNf": "s_prior",
    "ap-Pj30LQCg6FeAJVKiS53OPo": "s_prior",
    "ap-VqwhfYcQ1QFog4AddkhHKo": "s_prior",
    "ap-N9pvvJmNJUSTe9vSCV5vfD": "s_prior",
    "ap-I6hs9tMEhay4xoaN2SXi3P": "s_prior",
    "ap-zokrs3VaOdrV3ZNnZJT1ov": "s_prior",
    "ap-yoUlo1QJFj8LETpaMxgKYF": "s_prior",
    "ap-kVAwfnSsvGuvUAhDF3BdrJ": "s_prior",
    "ap-wkiL5YbRCvWID0VndeklsW": "s_prior",
    "ap-6HeHAZDnSMm3lMr75yag13": "s_prior",
    "ap-5Hpf1jNDvt5kIPW8MPVEVp": "s_prior",
    "ap-RcGac9BYbV8SvNPQEzzi7G": "s_prior",
    "ap-dx8edWmnTwgdwAglMnllcZ": "s_prior",
    "ap-Z7MMaZTHgMQinU02e8A4DZ": "s_prior",
    "ap-oJXqRs3ywNLemnWtaUwBaC": "s_prior",
    "ap-7JXjBtwD7bRv6qyQgiBiSZ": "s_prior",
    "ap-dkINC03ZSySAOPN5X1b03O": "s_prior",
}


SHARED_BILLING_REGISTRY_RELPATH = "milestones/shared_project_billing_registry.json"
CANONICAL_ANCHOR_SHARED_BILLING_REGISTRY_PATH = Path(
    "/home/agent/projects/muat/milestones/shared_project_billing_registry.json"
)


def resolve_shared_billing_registry_path(repo_root: Path | None = None) -> Path:
    """Resolve the single cross-worktree OS-locked shared billing registry path."""
    env_override = os.environ.get("MUAT_AUTHORITATIVE_BILLING_REGISTRY", "").strip()
    if env_override:
        return Path(env_override).resolve()
    if CANONICAL_ANCHOR_SHARED_BILLING_REGISTRY_PATH.exists():
        return CANONICAL_ANCHOR_SHARED_BILLING_REGISTRY_PATH.resolve()
    base = repo_root.resolve() if repo_root is not None else Path.cwd().resolve()
    return (base / SHARED_BILLING_REGISTRY_RELPATH).resolve()

DEFAULT_STUDY_SUBCAPS_USD: dict[str, float] = {
    "c1e": 2.50,
    "s_prior": 4.50,
    "s1r": 4.75,
    "lean_waves": 1.50,
    "ablation_lane": 3.75,
    "docs_infra": 0.25,
    "real_zoo_census": 0.45,
    "real_hf_pilot": 5.55,
    "neon_independent_verifiers": 0.75,
    "lane_b_b10_multiscale": 2.50,
    "lane_c_full_quant_transfer": 2.50,
}

APPROVED_ALLOCATION_TRANSFERS: list[dict[str, Any]] = [
    {
        "amount_usd": 0.25,
        "approved_at_commit": "6c78b8511e6a404ab9d51ad2b52b4ea0ef3aed17",
        "authority": (
            "Max $50.00 global cap + Astra co-signed $0.25 contingency transfer "
            "(ap-gf5QjyiH6SWMER6heYrZ1i)"
        ),
        "from_study_id": "ablation_lane",
        "from_subcap_after_usd": 3.75,
        "from_subcap_before_usd": 4.00,
        "to_study_id": "s1r",
        "to_subcap_after_usd": 4.75,
        "to_subcap_before_usd": 4.50,
    },
    {
        "amount_usd": 1.75,
        "approved_at_commit": "b069cfe",
        "authority": (
            "Max $12.00 Real-HF / $50.00 global standing autonomy + Astra co-signed "
            "$4.25 real_hf_pilot sub-cap with one-app-one-study 15-CPU reconciliation"
        ),
        "from_study_id": "real_hf_12p00_envelope",
        "from_subcap_after_usd": 7.30,
        "from_subcap_before_usd": 9.05,
        "to_study_id": "real_hf_pilot",
        "to_subcap_after_usd": 4.25,
        "to_subcap_before_usd": 2.50,
    },
    {
        "amount_usd": 1.30,
        "approved_at_commit": "1ef31de279d2811e8b06b4dcf944686db84ac90e",
        "authority": (
            "Max $12.00 Real-HF / $50.00 global standing autonomy: $1.30 allocation "
            "from real_hf_12p00_envelope ($7.30 -> $6.00) to real_hf_pilot ($4.25 -> $5.55) "
            "preserving full $1.169167 failed reservation on ap-I4TeCP8d7QugPqfQ0sYJVO "
            "(Saeid PEFT sidecar num_labels=0 fix in v1.2.4; combined Real-HF+lanes caps $11.75 <= $12.00)"
        ),
        "from_study_id": "real_hf_12p00_envelope",
        "from_subcap_after_usd": 6.00,
        "from_subcap_before_usd": 7.30,
        "to_study_id": "real_hf_pilot",
        "to_subcap_after_usd": 5.55,
        "to_subcap_before_usd": 4.25,
    },
]


def classify_project_modal_app(app_id: str, description: str) -> str | None:
    """Classify a Modal `app_id` + description across empirical, Lean, & ablation lanes."""
    aid = app_id.strip()
    if aid in KNOWN_EXTERNAL_APP_STUDY_MAP:
        return KNOWN_EXTERNAL_APP_STUDY_MAP[aid]
    dl = description.strip().lower()
    if (
        "neon-verifier" in dl
        or "neon_verifier" in dl
        or "neon-audit" in dl
        or "neon_audit" in dl
    ):
        return "neon_independent_verifiers"
    if "lane-b" in dl or "lane_b" in dl or "multiscale-b10" in dl or "multiscale_b10" in dl:
        return "lane_b_b10_multiscale"
    if (
        "lane-c" in dl
        or "lane_c" in dl
        or "full-quant-transfer" in dl
        or "full_ckpt_quant" in dl
    ):
        return "lane_c_full_quant_transfer"
    if (
        "related-works" in dl
        or "related_works" in dl
        or "verify-docs-and-dashboard" in dl
    ):
        return "docs_infra"
    if "lean-wave" in dl or "lean_wave" in dl or "verify-lean" in dl or "verify_lean" in dl:
        return "lean_waves"
    if "real-hf-zoo-cpu-census" in dl or "real_zoo_census" in dl or "real-zoo-census" in dl:
        return "real_zoo_census"
    if "real-hf-pilot" in dl or "real_hf_pilot" in dl:
        return "real_hf_pilot"
    if "ablation-lane" in dl or "ablation_lane" in dl or "prior-inc" in dl:
        return "ablation_lane"
    for rung in ("s6", "s5", "s4", "s3", "s2"):
        if f"{rung}-" in dl or f"{rung}_" in dl or f"zoo1-{rung}" in dl:
            return rung
    if "s1r" in dl or "s1-r" in dl or "s1_r" in dl:
        return "s1r"
    if (
        "s-c1e" in dl
        or "s_c1e" in dl
        or "s-ladder" in dl
        or "s_ladder" in dl
        or "s1-" in dl
        or "s1_" in dl
        or "wide-30k" in dl
        or "wide_30k" in dl
        or "scaling-curve-review" in dl
    ):
        return "s_prior"
    if "c1e" in dl or "c1-e" in dl:
        return "c1e"
    return None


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


def _entry_local_obligation_usd(ent: Mapping[str, Any]) -> float:
    """Return conservative local obligation for a ledger entry."""
    status = str(ent.get("status", "RESERVED"))
    if status == "COMPLETED_LOCAL":
        val = float(ent.get("metered_upper_usd", ent["reserved_upper_bound_usd"]))
    else:
        val = float(ent["reserved_upper_bound_usd"])
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"Invalid entry obligation USD in {ent!r}")
    return val


class ProjectBillingGuard:
    """Single-registry fail-closed billing guard across per-study & $50 project caps."""

    def __init__(
        self,
        registry_path: Path,
        *,
        global_project_cap_usd: float = 50.0,
        historical_closed_spend_usd: float = 10.705772,
        lock_path: Path | None = None,
    ) -> None:
        self.registry_path = registry_path.resolve()
        self.lock_path = (
            lock_path.resolve()
            if lock_path is not None
            else self.registry_path.with_suffix(self.registry_path.suffix + ".lock")
        )
        self.global_project_cap_usd = float(global_project_cap_usd)
        self.historical_closed_spend_usd = float(historical_closed_spend_usd)

    @contextlib.contextmanager
    def _exclusive_registry_lock(self) -> Iterator[None]:
        """Acquire an exclusive OS file lock serializing check+reserve across worktrees."""
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def _load_registry_unlocked(self) -> dict[str, Any]:
        if not self.registry_path.exists():
            return {
                "schema_version": "muat_shared_billing_registry_v2",
                "global_project_cap_usd": self.global_project_cap_usd,
                "historical_closed_spend_usd": self.historical_closed_spend_usd,
                "study_subcaps_usd": dict(DEFAULT_STUDY_SUBCAPS_USD),
                "allocation_transfers": list(APPROVED_ALLOCATION_TRANSFERS),
                "provider_settled_apps": {},
                "entries": [],
            }
        return json.loads(self.registry_path.read_text(encoding="utf-8"))

    def _save_registry_unlocked(self, data: dict[str, Any]) -> None:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.registry_path.with_suffix(self.registry_path.suffix + ".tmp")
        tmp_path.write_text(
            json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        tmp_path.replace(self.registry_path)

    def load_registry(self) -> dict[str, Any]:
        """Load or initialize the serialized billing registry JSON under lock."""
        with self._exclusive_registry_lock():
            return self._load_registry_unlocked()

    def save_registry(self, data: dict[str, Any]) -> None:
        """Persist canonical sorted JSON billing registry atomically under lock."""
        with self._exclusive_registry_lock():
            self._save_registry_unlocked(data)

    def compute_effective_spend(
        self,
        data: dict[str, Any],
        study_id: str | None = None,
    ) -> float:
        """Reconcile `sum_{app_id} max(provider_settled, sum(local_obligations))`."""
        settled: dict[str, dict[str, Any]] = data.get("provider_settled_apps", {})
        entries: list[dict[str, Any]] = data.get("entries", [])

        # Fail-closed one-app-one-study invariant check across local entries & provider settled rows
        studies_by_app: dict[str, set[str]] = {}
        for raw_aid, meta in settled.items():
            aid_chk = str(raw_aid).strip()
            if aid_chk and meta.get("study_id"):
                studies_by_app.setdefault(aid_chk, set()).add(str(meta["study_id"]))
        for ent in entries:
            aid_chk = str(ent.get("app_id") or "").strip()
            if aid_chk and ent.get("study_id"):
                studies_by_app.setdefault(aid_chk, set()).add(str(ent["study_id"]))
        split_apps = {
            aid_k: sorted(s_set)
            for aid_k, s_set in studies_by_app.items()
            if len(s_set) > 1
        }
        if split_apps:
            raise ValueError(
                f"One-app-one-study violation (split study_id attribution): {split_apps!r}"
            )

        settled_by_app: dict[str, float] = {}
        for raw_aid, meta in settled.items():
            aid = str(raw_aid).strip()
            if not aid:
                raise ValueError(f"Empty app_id in provider_settled_apps: {meta!r}")
            if study_id is not None and meta.get("study_id") != study_id:
                continue
            c_val = float(meta["cost_usd"])
            if not math.isfinite(c_val) or c_val < 0.0:
                raise ValueError(f"Invalid settled cost_usd for {aid}: {meta!r}")
            settled_by_app[aid] = round(settled_by_app.get(aid, 0.0) + c_val, 8)

        local_by_app: dict[str, float] = {}
        unattributed_local_total = 0.0
        for ent in entries:
            if study_id is not None and ent.get("study_id") != study_id:
                continue
            ob = _entry_local_obligation_usd(ent)
            aid = str(ent.get("app_id") or "").strip()
            if aid:
                local_by_app[aid] = round(local_by_app.get(aid, 0.0) + ob, 8)
            else:
                unattributed_local_total += ob

        all_app_ids = set(settled_by_app.keys()) | set(local_by_app.keys())
        total = unattributed_local_total + sum(
            max(settled_by_app.get(aid, 0.0), local_by_app.get(aid, 0.0))
            for aid in all_app_ids
        )

        if study_id is None:
            total += float(
                data.get("historical_closed_spend_usd", self.historical_closed_spend_usd)
            )
        return round(total, 6)

    def record_settled_provider_apps(
        self,
        apps: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Atomically merge settled Modal provider rows (`{app_id: {cost_usd, study_id}}`)."""
        with self._exclusive_registry_lock():
            data = self._load_registry_unlocked()
            local_study_by_app = {
                str(e.get("app_id") or "").strip(): str(e["study_id"])
                for e in data.get("entries", [])
                if str(e.get("app_id") or "").strip() and e.get("study_id")
            }
            settled = data.setdefault("provider_settled_apps", {})
            for raw_aid, meta in apps.items():
                aid = str(raw_aid).strip()
                if not aid:
                    continue
                c_val = float(meta["cost_usd"])
                if not math.isfinite(c_val) or c_val < 0.0:
                    raise ValueError(f"Invalid provider cost_usd for {aid}: {meta!r}")
                eff_study = (
                    KNOWN_EXTERNAL_APP_STUDY_MAP.get(aid)
                    or local_study_by_app.get(aid)
                    or str(meta["study_id"])
                )
                settled[aid] = {
                    "cost_usd": round(c_val, 8),
                    "description": str(meta.get("description", "")),
                    "study_id": eff_study,
                }
            self._save_registry_unlocked(data)
            return data

    def sync_from_modal_billing_cli(
        self,
        period: str = "this week",
    ) -> dict[str, Any]:
        """Query `modal billing report --json`, classify all project lanes, and persist."""
        proc = subprocess.run(
            [
                "modal",
                "billing",
                "report",
                "--for",
                period,
                "--resolution",
                "h",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            raise RuntimeError(f"Modal billing report failed: {proc.stderr}")
        rows = json.loads(proc.stdout)
        if not isinstance(rows, list):
            raise TypeError("Malformed Modal billing JSON list!")

        agg: dict[str, dict[str, Any]] = {}
        for row in rows:
            oid = str(row.get("object_id", "")).strip()
            desc = str(row.get("description", ""))
            c_val = float(row.get("cost", 0.0))
            if not oid or not math.isfinite(c_val) or c_val < 0.0:
                raise RuntimeError(f"Invalid Modal billing row: {row!r}")
            fam = classify_project_modal_app(oid, desc)
            if fam is None:
                continue
            prev = agg.get(oid)
            agg[oid] = {
                "cost_usd": round((prev["cost_usd"] if prev else 0.0) + c_val, 8),
                "description": desc,
                "study_id": fam,
            }
        return self.record_settled_provider_apps(agg)

    def import_historical_study_ledgers(self, repo_root: Path) -> dict[str, Any]:
        """Idempotently import all historical local study ledgers under exclusive lock."""
        m6 = repo_root.resolve() / "milestones/06_empirical_and_open_llms"
        sources: tuple[tuple[str, Path], ...] = (
            ("c1e", m6 / "zoo1_c1e_billing_ledger.json"),
            ("s_prior", m6 / "zoo1_s_c1e_billing_ledger.json"),
            ("s_prior", m6 / "zoo1_wide_30k_dev_exploration_billing_ledger.json"),
            ("s1r", m6 / "zoo1_s1r_billing_ledger.json"),
        )
        with self._exclusive_registry_lock():
            data = self._load_registry_unlocked()
            subcaps = data.setdefault("study_subcaps_usd", {})
            for sid, cap_val in DEFAULT_STUDY_SUBCAPS_USD.items():
                subcaps[sid] = float(cap_val)
            data["allocation_transfers"] = list(APPROVED_ALLOCATION_TRANSFERS)

            entries: list[dict[str, Any]] = data.setdefault("entries", [])
            by_eid: dict[str, dict[str, Any]] = {
                str(e["entry_id"]): e for e in entries if "entry_id" in e
            }
            for study_id, lpath in sources:
                if not lpath.exists():
                    continue
                raw_doc = json.loads(lpath.read_text(encoding="utf-8"))
                for raw_ent in raw_doc.get("entries", []):
                    eid = str(raw_ent["entry_id"])
                    norm_ent = {
                        **raw_ent,
                        "app_id": str(raw_ent.get("app_id") or "").strip(),
                        "entry_id": eid,
                        "study_id": study_id,
                    }
                    if eid in by_eid:
                        by_eid[eid].update(norm_ent)
                    else:
                        entries.append(norm_ent)
                        by_eid[eid] = norm_ent

            # Reconcile one-app-one-study attribution across local entries & provider rows,
            # preserving all reservations and local obligations untouched!
            for ent in entries:
                aid = str(ent.get("app_id") or "").strip()
                stg = str(ent.get("stage") or "").strip()
                if (
                    aid in KNOWN_EXTERNAL_APP_STUDY_MAP
                ):
                    ent["study_id"] = KNOWN_EXTERNAL_APP_STUDY_MAP[aid]
                elif stg.startswith("real_hf_pilot_") or stg == "ablation_stage2_22branch_dfit_only_cpu_audit":
                    ent["study_id"] = "real_hf_pilot"

            local_study_by_app: dict[str, str] = {}
            for ent in entries:
                aid = str(ent.get("app_id") or "").strip()
                if aid and ent.get("study_id"):
                    local_study_by_app[aid] = str(ent["study_id"])

            settled_map: dict[str, dict[str, Any]] = data.setdefault(
                "provider_settled_apps", {}
            )
            for aid, meta in settled_map.items():
                if aid in KNOWN_EXTERNAL_APP_STUDY_MAP:
                    meta["study_id"] = KNOWN_EXTERNAL_APP_STUDY_MAP[aid]
                elif aid in local_study_by_app:
                    meta["study_id"] = local_study_by_app[aid]

            self._save_registry_unlocked(data)
            return data

    def sync_all_sources(
        self,
        repo_root: Path,
        period: str = "this week",
    ) -> dict[str, Any]:
        """Import historical local ledgers, sync Modal provider rows, & summarize."""
        _ = self.import_historical_study_ledgers(repo_root)
        data = self.sync_from_modal_billing_cli(period=period)
        subcaps = data.get("study_subcaps_usd", DEFAULT_STUDY_SUBCAPS_USD)
        by_study = {
            sid: self.compute_effective_spend(data, study_id=sid)
            for sid in sorted(subcaps.keys())
        }
        all_time_total = self.compute_effective_spend(data, study_id=None)
        return {
            "all_time_total_project_effective_usd": all_time_total,
            "allocation_transfers": data.get("allocation_transfers", []),
            "effective_by_study_usd": by_study,
            "global_project_cap_usd": float(
                data.get("global_project_cap_usd", self.global_project_cap_usd)
            ),
            "historical_closed_spend_usd": float(
                data.get("historical_closed_spend_usd", self.historical_closed_spend_usd)
            ),
            "registry_path": str(self.registry_path),
            "study_subcaps_usd": dict(subcaps),
        }

    def reserve_batch(
        self,
        spec: BatchReservationSpec,
        *,
        study_subcap_usd: float,
        actual_worker_timeout_sec: int,
        app_id: str = "",
    ) -> str:
        """Serialize check+reserve under exclusive lock and persist reservation."""
        if spec.decorated_timeout_sec != actual_worker_timeout_sec:
            raise ValueError(
                f"Reservation timeout {spec.decorated_timeout_sec}s != actual worker "
                f"timeout {actual_worker_timeout_sec}s"
            )
        with self._exclusive_registry_lock():
            data = self._load_registry_unlocked()
            data.setdefault("study_subcaps_usd", {})[spec.study_id] = float(
                study_subcap_usd
            )

            study_now = self.compute_effective_spend(data, study_id=spec.study_id)
            proj_now = self.compute_effective_spend(data, study_id=None)
            batch_ub = spec.upper_bound_usd

            if study_now + batch_ub > float(study_subcap_usd) + 1e-9:
                raise BillingCapExceededError(
                    f"Study {spec.study_id} worst-case ${study_now + batch_ub:.6f} exceeds "
                    f"study sub-cap ${study_subcap_usd:.2f}"
                )
            global_cap = float(
                data.get("global_project_cap_usd", self.global_project_cap_usd)
            )
            if proj_now + batch_ub > global_cap + 1e-9:
                raise BillingCapExceededError(
                    f"Total project worst-case ${proj_now + batch_ub:.6f} exceeds "
                    f"global project cap ${global_cap:.2f}"
                )

            now_ms = int(time.time() * 1000)
            seq = len(data.get("entries", []))
            entry_id = f"{spec.study_id}_{spec.stage}_{now_ms}_{seq}"
            data.setdefault("entries", []).append(
                {
                    "app_id": app_id.strip(),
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
            self._save_registry_unlocked(data)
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
        """Finalize a batch entry under lock; retains full reservation on failure."""
        with self._exclusive_registry_lock():
            data = self._load_registry_unlocked()
            for ent in data.get("entries", []):
                if ent["entry_id"] != entry_id:
                    continue
                if app_id.strip():
                    ent["app_id"] = app_id.strip()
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
                self._save_registry_unlocked(data)
                return dict(ent)
        raise KeyError(f"Unknown reservation entry_id: {entry_id}")
