"""Only open training and validation. Never imports the referee."""

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import modal
from runtime import IMAGE, ROOT, VOL

app = modal.App("muat-wire-decoder-development")
STATE = Path("/vol/refinement_state/wire_conditioned_equivariant_search_decoder")


@app.function(
    image=IMAGE,
    gpu="L4",
    cpu=1,
    memory=4096,
    retries=0,
    timeout=1800,
    serialized=True,
    single_use_containers=True,
    volumes={"/vol": VOL},
)
def development() -> dict[str, Any]:
    start = time.monotonic()
    import torch
    import weight_decoding.wire_equivariant_decoder as decoder
    from benchmark import evaluate, train
    from probes import CONFIGS
    from probes import ROOT as mounted

    if torch.cuda.get_device_name() != "NVIDIA L4":
        raise ValueError("Device drift")
    files = [
        mounted / "benchmark.py",
        mounted / "probes.py",
        Path(decoder.__file__),
        CONFIGS / "wire_equivariant_decoder_ablation.json",
        CONFIGS / "decontamination_certificate.json",
    ]
    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    VOL.reload()
    torch.set_float32_matmul_precision("highest")
    torch.cuda.reset_peak_memory_stats()
    run = str(modal.current_input_id())
    folder = STATE / "open" / run
    folder.mkdir(parents=True)
    loss = train(folder, "cuda")
    VOL.commit()
    print("Open fit", loss, flush=True)
    with torch.no_grad():
        validation = evaluate(folder, "cuda")
    torch.cuda.synchronize()
    checkpoints = {
        str(p.relative_to(STATE)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in folder.glob("*.safetensors")
    }
    return {
        "input": run,
        "seconds": time.monotonic() - start,
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "fit": loss,
        "validation": validation,
        "checkpoints": checkpoints,
        "source": sources,
    }


@app.local_entrypoint()
def main() -> None:
    start = time.monotonic()
    call = development.spawn()
    result = call.get()
    result.update(call=call.object_id, roundtrip_seconds=time.monotonic() - start)
    with (ROOT / "results/development.json").open("x") as f:
        json.dump(result, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    print(call.object_id, result["seconds"], result["validation"]["twin_max"])
