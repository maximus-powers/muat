"""Atomic run-scoped tensor snapshots and clean NSE targets."""

import hashlib
import os
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from nse import nse_main as nse

from .reporting import PauseRun


def digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().numpy().tobytes()).hexdigest()


@contextmanager
def atomic(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            yield tmp
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def save_tensor(path, payload):
    with atomic(path) as file:
        torch.save(payload, file)


@torch.no_grad()
def restore(weights, values):
    for weight, saved in zip(weights, values, strict=True):
        weight.copy_(saved)


def check_budget(deadline, estimate=0):
    if time.monotonic() + estimate >= deadline:
        raise PauseRun()


def precompute_nse(model, tok, rows, hp, templates, root, deadline, persist):
    template = str(root / "nse_cache" / "nse_layer_{}_clamp_{}_case_{}.npz")
    layer = hp.layers[-1]
    for index, row in enumerate(rows):
        path = Path(template.format(layer, hp.clamp_norm_factor, int(row["case_id"])))
        if path.is_file():
            with np.load(path, allow_pickle=False) as saved:
                if saved["v_star"].shape != (model.config.hidden_size,):
                    raise ValueError("Invalid cached NSE target")
            continue
        check_budget(deadline)
        request = {"case_id": row["case_id"], **row["requested_rewrite"]}
        target = nse.compute_z(model, tok, request, hp, layer, templates)
        with atomic(path) as file:
            np.savez(file, v_star=target.detach().cpu().numpy())
        if (index + 1) % 100 == 0:
            persist()
    persist()
    return template


def load_state(path, identity, output, weights, total, anchor_at, runtime):
    """Verify every causal prefix before restoring any weights or runtime state."""
    if not path.exists():
        if output.get("completed_batch"):
            raise ValueError("Missing batch state")
        return None
    state = torch.load(path, map_location="cpu", weights_only=True)
    if any(state[key] != value for key, value in identity.items()):
        raise ValueError("Incompatible batch state")
    batch = state["completed_batch"]
    if not output.get("completed_batch", 0) <= batch <= total:
        raise ValueError("Stale batch state")
    if state["seed"] != 42 + batch:
        raise ValueError("Incompatible batch seed")
    if state["pool_total"] > output["pool_total"]:
        raise ValueError("Candidate pool shrank")
    saved = state["anchor_digests"]
    known = output["anchor_digests"]
    if len(saved) != batch or saved[:len(known)] != known:
        raise ValueError("Inconsistent anchor history")
    if any(anchor_at(b) != saved[b - 1] for b in range(1, batch + 1)):
        raise ValueError("Saved anchor selection changed")
    restore(weights, state["weights"])
    for key in (
        "completed_batch", "checkpoints", "ranks", "anchor_digests", "elapsed_sec",
        "batch_sec", "cov_refresh_sec", "svd_sec",
    ):
        output[key] = state[key]
    for key in (
        "pool_surviving_min", "trace", "refresh_count", "refresh_triggered",
        "yoneda_probe_sec", "yoneda_composite_drift", "woodbury_max_rel_diff",
        "woodbury_frobenius_rel_diff", "dev_drifts", "evaluation_sec",
        "woodbury_cache_rel_diff",
    ):
        if key in state:
            output[key] = state[key]
    for key in (
        "cached_projectors", "last_refresh_sensor_state", "last_build",
        "woodbury_gram", "woodbury_inverse", "dev_sensor_state",
    ):
        if key in state:
            runtime[key] = state[key]
    return state["cache_c"]
