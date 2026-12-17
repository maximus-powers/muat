"""One L4 development fit. Write checkpoints exclusively, with no confirmation access."""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any

import modal
from runtime import IMAGE, ROOT, STATE, VOL

app = modal.App("muat-functional-meta-kl-development")


@app.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    gpu="L4",
    cpu=1,
    memory=4096,
    serialized=True,
    retries=0,
    timeout=1800,
    single_use_containers=True,
)
def develop() -> dict[str, Any]:
    start, cpu = time.perf_counter(), time.process_time()
    from pathlib import Path

    import torch
    from experiment import diagnostics, evaluate, fit_networks
    from panel import development, protocol
    from weight_decoding import functional_meta_kl_compiler as compiler

    VOL.reload()
    checkpoint = STATE / "pooled_development.pt"
    if checkpoint.exists():
        raise FileExistsError(checkpoint)
    if "L4" not in torch.cuda.get_device_name():
        raise RuntimeError("L4 required")
    banks = development()
    cfg = protocol()
    nets, curves = fit_networks(banks, "cuda")
    report = evaluate(nets, banks, cfg["validation_seeds"], "cuda")
    report["diagnostics"] = diagnostics(report)
    torch.cuda.synchronize()
    STATE.mkdir(exist_ok=True, parents=True)
    with checkpoint.open("xb") as f:
        torch.save(
            {
                n: {k: t.cpu() for k, t in net.state_dict().items()}
                for n, net in nets.items()
            },
            f,
        )
    VOL.commit()
    sources = [
        Path("/root/experiment") / name
        for name in ("experiment.py", "panel.py", "develop.py", "runtime.py")
    ]
    sources.extend(
        [
            Path(compiler.__file__),
            Path("/root/configs/functional_meta_kl_compiler_ablation.json"),
        ]
    )
    return {
        "validation": report,
        "training": {
            "curves": curves,
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "source_sha256": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources
            },
            "torch": torch.__version__,
            "device": torch.cuda.get_device_name(),
            "input": modal.current_input_id(),
            "gpu_seconds": time.perf_counter() - start,
            "cpu_seconds": time.process_time() - cpu,
        },
    }


if __name__ == "__main__":
    with app.run():
        call = develop.spawn()
        print(call.object_id, flush=True)
        data = call.get()
    data["training"]["call"] = call.object_id
    for key, values in data.items():
        with (ROOT / "results" / (key + ".json")).open("x") as f:
            json.dump(values, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
    print(data["training"], data["validation"]["diagnostics"])
