"""Replay training and reused development diagnostics from saved CPU tensors."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import torch

from .decoder import GramBank
from .development import evaluate_development
from .pipeline import STOPPED, EvalSplitAccessGuard
from .saved_artifacts import (
    EXPECTED_SHAPE,
    dictionary_name,
    read_artifact,
    read_products,
    recover_pool,
    run_directory,
)
from .saved_comparison import compare_baseline
from .splits import lineage_group

SOURCE_RUN = "qwen15b_fullweight_5698c6e_dev"
SOURCE_HISTORY = {
    "app_id": "ap-3XgTwYIReBj5g9lIXospop",
    "benchmark_rows_loaded_for_reservation_and_deduplication": True,
    "test_items_dropped_before_bank_assembly": True,
    "benchmark_forward_passes": 0,
    "judge_calls": 0,
    "benchmark_scores": 0,
    "optional_imported_exposure_manifests": 0,
    "tau_0.1": "Cholesky observed a non-SPD input at leading minor 5715",
    "tau_2.0": "not generated",
}


def _load(data: bytes):
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)


def _development_bank(data, indices, n_atoms):
    bank = GramBank(**_load(data))
    if bank.H.shape[1:] != (n_atoms, EXPECTED_SHAPE[0]):
        raise ValueError("unexpected atom or target count")
    # Select both target axes together to exclude test rows from every statistic.
    idx = torch.tensor(indices, dtype=torch.long)
    return GramBank(
        bank.names, bank.G.double(), bank.H[:, :, idx].double(),
        bank.T[:, idx[:, None], idx[None, :]].double(),
    )


def _evaluate(products, pool, train, val):
    coords = _load(products.pop("behavioral_coords"))
    if tuple(coords.shape) != EXPECTED_SHAPE:
        raise ValueError(f"unexpected b_all shape {tuple(coords.shape)}")
    indices = train + val
    banks = {}
    for stem, data in products.items():
        kind = dictionary_name(stem.removeprefix("gram_bank_"))
        if kind in banks:
            raise ValueError(f"duplicate dictionary {kind}")
        banks[kind] = _development_bank(data, indices, len(train))
    if "dense" not in banks or len(banks) < 2:
        raise ValueError("need dense and at least one protected dictionary")
    if any(b.names != banks["dense"].names for b in banks.values()):
        raise ValueError("inconsistent tensor ordering")
    roster = [pool[i] for i in indices]
    groups = [lineage_group(r) for r in roster]
    report, _ = evaluate_development(
        banks, coords[indices], roster, list(range(len(train))),
        list(range(len(train), len(indices))), groups, gate_all=True,
    )
    # Public row indices always refer to the original screened pool.
    for ablation in report["factorial_ablation"].values():
        folds = ablation["training_lolo"]
        folds["indices"] = train
        ablation["val"]["indices"] = val
        for row in folds["dictionary_span"]["rows"]:
            row["index"] = train[row["index"]]
    report["b_all_shape"] = list(coords.shape)
    report["available_dictionaries"] = sorted(banks)
    report["selected_protected_among_available"] = report["decoded_kinds"][1]
    return report


@torch.no_grad()
def analyze_saved_banks(
    run_id: str, baseline_run_id: str = "", *, volume: Path = Path("/vol")
) -> dict[str, Any]:
    """Read immutable artifacts and return JSON. Never open a benchmark panel."""
    with EvalSplitAccessGuard(("test",)):
        products, provenance = read_products(run_directory(volume, run_id))
        baseline = None
        if baseline_run_id:
            path = run_directory(volume, baseline_run_id) / "report.json"
            baseline = json.loads(read_artifact(path, provenance["artifacts"]))
        pool, splits, train, val = recover_pool(
            provenance["cache_identity"]["pool_sha256"], baseline
        )
        report = _evaluate(products, pool, train, val)
        report.update({
            **provenance,
            "run_id": run_id,
            "analysis_scope": "partial_development_replay_common_dictionaries",
            "full_grid_tau_selection": False,
            "validates_revised_regularization": False,
            "pool": pool, "splits": splits,
            "train": train, "val": val,
            "groups": [lineage_group(r) for r in pool],
            "evaluation": {"status": STOPPED, "frozen": None, "iut": None},
        })
        if run_id == SOURCE_RUN:
            report["source_run_history"] = SOURCE_HISTORY
        if baseline is not None:
            report["baseline_run_id"] = baseline_run_id
            report["baseline_comparison"] = compare_baseline(report, baseline)
        return json.loads(json.dumps(report, allow_nan=False))
