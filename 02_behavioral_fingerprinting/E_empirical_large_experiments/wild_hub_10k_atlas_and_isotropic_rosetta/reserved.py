"""Scoring continuation. No import-time prompts, file requests, claims or mounts."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from barrier import reserve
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
    key = root.name + ":template_aware_v1:stage2"
    claim = reserve(
        state, claims, volume, key, auth, owner, bound, lambda: verify(root), call_id
    )
    from behavioral_fingerprinting.wild_10k_atlas_cartographer import benchmark
    from charts import extract
    from develop import dispositions
    from diagnostics import annotate
    from eligibility import eligibility
    from extended_headers import extend
    from range_check import resolve
    from survey import inspect_candidate
    from worker import measure

    open_headers = read(root / "headers.json")
    selected = [r for r in read(root / "manifest.json") if r["stage"] == 2]
    with ThreadPoolExecutor(8) as pool:
        headers = list(pool.map(resolve, pool.map(inspect_candidate, selected)))
    headers = extend(open_headers + headers)[len(open_headers) :]
    controls = read(root / "results/development.json")["controls"]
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
        for r in records:
            if "fingerprint" in r:
                annotate(r, controls["threshold"], controls["residual"])
        matrix = eligibility(records)
        for row in records:
            if "fingerprint" in row:
                row["eligibility"] = matrix[row["repo"]]
        views = extract(read(root / "controls.json"), continuation=True)
        if views["panel"] != read(root / "results/charts.json")["panel"]:
            raise ValueError("anchor drift")
        charts = benchmark(views)
    if claims[key] != claim or verify(root) != bound:
        raise ValueError("claim drift")
    export(
        root,
        state / "outputs",
        claim,
        dispositions(headers, records),
        charts,
        lock=state / "lock.json",
    )
    volume.commit()
    return str(read(state / "outputs/heldout_receipt.json")["claim_commitment_sha256"])
