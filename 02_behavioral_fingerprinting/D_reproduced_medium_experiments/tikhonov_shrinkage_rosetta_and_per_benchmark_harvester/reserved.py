"""Build the continuation only after durable single-use custody."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from paths import ATLAS

from barrier import reserve
from custody import emit, make_receipt, read
from score_frozen import replay, summarize, verify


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
    key = root.name + ":template_aware_v1:stage2"
    claim = reserve(
        state, claims, volume, key, auth, owner, bound, lambda: verify(root), call_id
    )
    from charts import extract

    from compare import compare

    with torch.inference_mode():
        views = extract(
            read(ATLAS / "controls.json"), continuation=True, study_seed=928745
        )
        frozen = read(ATLAS / "results/charts.json")
        if views["panel"] != frozen["panel"] or views["digests"] != frozen["digests"]:
            raise ValueError("bridge identity")
        charts = compare(views)
    lock = state / "lock.json"
    if read(lock) != claim or claims[key] != claim or verify(root) != bound:
        raise ValueError("custody drift")
    out = state / "outputs"
    out.mkdir()
    (out / "heldout_lock.json").write_bytes(lock.read_bytes())
    emit(out / "heldout_vectors.json", charts)
    emit(out / "heldout_summary.json", summarize(charts, 96))
    receipt = make_receipt(out, bound)
    emit(out / "heldout_receipt.json", receipt)
    replay(root, out, bound)
    volume.commit()
    return str(receipt["claim_commitment_sha256"])
