"""Measure one synthetic, warmed MPS condition in a fresh supervised process."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import threading
import time
from pathlib import Path

import psutil
import torch
from weight_decoding.from_scratch_heads import ARMS, FromScratchDecoder
from weight_decoding.rematerialized_sharding import rematerialized_sharded_step

CAPACITIES = (250000, 1000000, 4000000, 16000000, 64000000, 256000000)


class Samples:
    def __init__(self):
        self.peak = [0, 0, 0]
        self.process = psutil.Process()
        self.done = threading.Event()
        self.count = 0
        self.boundaries = 0
        self.error = None

    def capture(self):
        try:
            while not self.done.is_set():
                sample = [
                    self.process.memory_info().rss,
                    torch.mps.driver_allocated_memory(),
                    torch.mps.current_allocated_memory(),
                ]
                self.peak = [max(x, y) for x, y in zip(sample, self.peak, strict=True)]
                self.count += 1
                self.done.wait(0.01)
        except (OSError, RuntimeError, psutil.Error) as exc:
            self.error = exc

    def boundary(self, size: int):
        self.boundaries = max(size, self.boundaries)


def benchmark(capacity: int):
    torch.manual_seed(20261215)
    model = FromScratchDecoder(ARMS[4], capacity, host=True).place("mps", torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, foreach=False)
    data = torch.randn(8, 256, 3, 16, 16).to("mps")
    logp = (torch.randn(8, 256, 10) / 2).log_softmax(-1).to("mps")
    graph = model.graph("Conv5-Wide")

    def kl(logits, _):
        return (4 * logp.exp() * (logp - (logits / 2).log_softmax(-1))).sum(-1).mean()

    sampler = Samples()
    times = []
    thread = threading.Thread(target=sampler.capture, daemon=True)
    thread.start()
    try:
        for i in range(40):
            torch.mps.synchronize()
            start = time.perf_counter()
            loss = rematerialized_sharded_step(
                (data, logp), graph, kl, optimizer, observe=sampler.boundary
            )
            torch.mps.synchronize()
            elapsed = time.perf_counter() - start
            if i >= 10:
                times.append(elapsed)
            if (i + 1) % 5 == 0:
                print(
                    capacity,
                    i + 1,
                    round(elapsed, 4),
                    float(loss),
                    sampler.peak,
                    flush=True,
                )
    finally:
        sampler.done.set()
        thread.join()
    if sampler.error is not None:
        raise sampler.error
    if not sampler.count or not all(sampler.peak):
        raise RuntimeError("Invalid memory sample")
    bank_bytes = [p.numel() * p.element_size() for p in model.bank.parameters()]
    count = sum(p.numel() for p in model.parameters())
    return {
        "protocol_v2_sha256": os.environ["MUAT_PROTOCOL_SHA256"],
        "torch": torch.__version__,
        "graph": "Conv5-Wide",
        "batch": 8,
        "probes": 256,
        "arm": ARMS[4],
        "synthetic": True,
        "capacity": capacity,
        "trainable_parameters": count,
        "parameter_mib": count * 4 / (2**20),
        "staging": "host-staged layer-sharded streaming",
        "overlap_measured": False,
        "warmup": 10,
        "seconds": times,
        "median_seconds": statistics.median(times),
        "samples": sampler.count,
        "rss_peak": sampler.peak[0],
        "driver_peak": sampler.peak[1],
        "mps_tensor_peak": sampler.peak[2],
        "saved_boundary_bytes": sampler.boundaries,
        "host_resident_shard_bytes": sum(bank_bytes),
        "largest_shard_bytes": max(bank_bytes),
        "optimizer_moment_bytes": sum(
            v.numel() * v.element_size()
            for state in optimizer.state.values()
            for k, v in state.items()
            if k in ("exp_avg", "exp_avg_sq")
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capacity", type=int, choices=CAPACITIES)
    args = parser.parse_args()
    dest = Path(os.environ["MUAT_RUN"]) / "memory.json"
    result = benchmark(args.capacity)
    payload = json.dumps(result, indent=2, sort_keys=True, allow_nan=False).encode()
    temp = dest.with_suffix(".tmp")
    temp.write_bytes(payload)
    temp.replace(dest)
    print("receipt", hashlib.sha256(payload).hexdigest())
