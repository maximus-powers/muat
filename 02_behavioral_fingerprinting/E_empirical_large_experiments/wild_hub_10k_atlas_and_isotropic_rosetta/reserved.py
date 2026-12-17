"""Scoring continuation. No import-time prompts, file requests, claims or mounts."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from barrier import reserve
from custody import claim_key
from score_frozen import config, export, read, verify

Row = dict[str, Any]


def evaluate_after_authorization(
    root: Path,
    state: Path,
    claims: Any,
    volume: Any,
    owner: str,
    auth: str,
    bound: str,
    call_id: str,
) -> str:
    import torch

    if "L4" not in torch.cuda.get_device_name():
        raise ValueError("L4 required")
    cfg = config(root)
    checked = read(root / "results/development.json")["controls"]["validation"]
    if checked["fpr"] > cfg["maximum_fpr"] or checked["recall"] < cfg["minimum_recall"]:
        raise ValueError("open screening controls")
    key = claim_key(root)
    claim = reserve(
        state, claims, volume, key, auth, owner, bound, lambda: verify(root), call_id
    )
    from charts import extract
    from extended_headers import extend
    from range_check import resolve
    from survey import inspect_candidate
    from worker import measure

    open_headers = read(root / "headers.json")
    selected = [r for r in read(root / "manifest.json") if r["stage"] == 2]
    with ThreadPoolExecutor(8) as pool:
        headers = list(pool.map(resolve, pool.map(inspect_candidate, selected)))
    headers = extend(open_headers + headers)[len(open_headers) :]
    records = []
    with torch.inference_mode():
        for base in open_headers + headers:
            if "base" in base or base["status"] != "eligible":
                continue
            adapters = [
                r
                for r in headers
                if r.get("base_sha") == base["revision"]
                and r.get("base") == base["repo"]
                and r["status"] == "eligible"
            ]
            if base["stage"] == 1 and not adapters:
                continue
            measured = measure([base, *adapters], seed=928743)
            records.extend(measured[1:] if base["stage"] == 1 else measured)
        rows, charts = score(root, headers, records, extract)
    if claims[key] != claim or verify(root) != bound:
        raise ValueError("claim drift")
    export(
        root,
        state / "outputs",
        claim,
        rows,
        charts,
        lock=state / "lock.json",
    )
    volume.commit()
    return str(read(state / "outputs/heldout_receipt.json")["claim_commitment_sha256"])


def score(
    root: Path, headers: list[Row], records: list[Row], extract: Callable[..., Row]
) -> tuple[list[Row], Row]:
    """Score a complete set of attempts before any output can be committed."""
    from analyze import analyze
    from behavioral_fingerprinting.wild_10k_atlas_cartographer import benchmark
    from develop import dispositions, measured_donors
    from diagnostics import annotate
    from eligibility import eligibility

    donors = measured_donors(records, headers)
    controls = read(root / "results/development.json")["controls"]
    for row in donors:
        annotate(row, controls["threshold"], controls["residual"])
    rows = dispositions(headers, records)
    analyze(read(root / "manifest.json"), rows, config(root), reserved=True)
    matrix = eligibility(donors)
    for row in rows:
        if row["status"] == "measured":
            row["eligibility"] = matrix[row["repo"]]
    views = extract(read(root / "controls.json"), continuation=True)
    if views["panel"] != read(root / "results/charts.json")["panel"]:
        raise ValueError("anchor drift")
    return rows, benchmark(views)
