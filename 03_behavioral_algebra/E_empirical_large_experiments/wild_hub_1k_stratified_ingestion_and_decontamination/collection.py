"""Collect the ingestion cohort under its own custody checks."""

import json
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import torch
from behavioral_algebra.wild_hub_ingestor import Row
from measure import Battery, measurement_error, prefetch
from safetensors.torch import load_file


@torch.inference_mode()
def collect(rows: list[Row], seed: int, pilot: bool = False) -> Row:
    if any(r["stage"] != 1 for r in rows) or seed != 771341:
        import modal
        from runtime import CLAIMS, KEY, STATE
        from score_frozen import verify
        from stage2_scorer.evaluate_heldout import input_id

        claim = CLAIMS[KEY]
        if (
            claim != json.loads((STATE / "lock.json").read_text())
            or claim["input"] != input_id(modal.current_input_id())
            or claim["binding"] != verify()
        ):
            raise RuntimeError("unreserved collection")
    started = time.perf_counter()
    cpu = time.process_time()
    if "L4" not in torch.cuda.get_device_name():
        raise RuntimeError("L4 required")
    eligible = [r for r in rows if r["status"] == "eligible"]
    full = [r for r in eligible if "base" not in r]
    if pilot:
        full = [r for r in full if r["repo"] == "HuggingFaceTB/SmolLM2-135M"]
    prior: list[torch.Tensor] = []
    results = []
    with (
        tempfile.TemporaryDirectory(dir="/dev/shm") as folder,
        ThreadPoolExecutor(3) as pool,
    ):
        import shutil

        for base in sorted(full, key=lambda r: r["stratum"] != "reference"):
            group = [base] + [r for r in eligible if r.get("base") == base["repo"]]
            if pilot:
                group = group[:2]
            model = None
            backbone_error = "infrastructure"
            jobs = {}
            for i, row in enumerate(group):
                for j in range(i, min(i + 3, len(group))):
                    if j not in jobs:
                        jobs[j] = pool.submit(prefetch, group[j], Path(folder))
                record: Row = {"repo": row["repo"]}
                try:
                    path = jobs.pop(i).result()
                    if i == 0:
                        model = Battery(path, seed)
                        model.logits(0, 16)
                        torch.cuda.synchronize()
                    else:
                        if model is None:
                            raise ValueError("no_backbone")
                        model.prepare(path)
                        start = time.perf_counter()
                        model.swapper.swap(
                            load_file(str(path / row["file"])),
                            row["scale"],
                            row["rank"],
                        )
                        torch.cuda.synchronize()
                        record["swap_s"] = time.perf_counter() - start
                    record.update(model.measure(prior))
                except (
                    ValueError,
                    KeyError,
                    RuntimeError,
                    TypeError,
                    OSError,
                    requests.RequestException,
                ) as exc:
                    if "device-side assert" in str(exc) or "out of memory" in str(exc):
                        raise
                    record.update(measurement_error(exc))
                    if i == 0 and model is None:
                        backbone_error = record["error"]
                    elif i and model is None and record["reason"] == "no_backbone":
                        record["error"] = backbone_error
                finally:
                    if model is not None:
                        model.swapper.clear()
                    shutil.rmtree(Path(folder) / row["revision"], ignore_errors=True)
                results.append(record)
                print(
                    row["repo"],
                    record.get("gate", record.get("error")),
                    record.get("gate_s"),
                    record.get("swap_s"),
                    flush=True,
                )
            del model
        if list(Path(folder).iterdir()):
            raise RuntimeError("retained files")
    return {
        "rows": results,
        "gpu_seconds": time.perf_counter() - started,
        "cpu_seconds": time.process_time() - cpu,
        "retained_blobs": 0,
    }
