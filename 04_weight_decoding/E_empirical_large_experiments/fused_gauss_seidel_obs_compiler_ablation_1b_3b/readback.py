"""Independently load all open weights and count fixed-shape network FLOPs."""

from __future__ import annotations

import time

import modal
from cloud import APP, IMAGE, RO
from runtime import Record


@APP.function(
    image=IMAGE,
    volumes={"/vol": RO},
    serialized=True,
    gpu="L4",
    timeout=900,
    memory=16384,
    retries=0,
    single_use_containers=True,
)
def check() -> Record:
    start = time.monotonic()
    import torch
    from experiment import restore
    from receiver import Receiver
    from runtime import HERE, STATE, digest, read
    from torch.utils.flop_counter import FlopCounterMode

    RO.reload()
    data = read(HERE / "results/validation.json")
    with torch.inference_mode():
        net = Receiver()
        totals = {}
        for arm, row in data["arms"].items():
            if arm == "base":
                continue
            name = arm + ".safetensors"
            if digest(STATE / "open" / name) != data["artifacts"][name]:
                raise ValueError("Changed saved tensors")
            restore(net, arm)
            hidden = (
                net.model.model(**net.tokens(net.select), use_cache=False)
                .last_hidden_state[:, -1]
                .float()
            )
            preds = (hidden @ net.head[:10].T).argmax(1).tolist()
            if preds != row["predictions"]:
                raise ValueError("Restored predictions changed")
            if arm in ("single", "parallel", "greedy", "four", "fused"):
                torch.cuda.reset_peak_memory_stats()
                with FlopCounterMode(display=False) as counter:
                    net.trace(net.state)
                totals[arm] = counter.get_total_flops() * row["traces"]
        if len(set(totals.values())) != 1 or min(totals.values()) <= 0:
            raise ValueError("Unequal network budgets")
    return {
        "call": modal.current_function_call_id(),
        "seconds": time.monotonic() - start,
        "network_flops": totals,
        "matched_update_hashes": len(data["artifacts"]),
        "changed_predictions": 0,
    }


if __name__ == "__main__":
    from runtime import HERE, canonical

    with modal.enable_output(), APP.run():
        (HERE / "results/readback.json").write_text(canonical(check.remote()))
