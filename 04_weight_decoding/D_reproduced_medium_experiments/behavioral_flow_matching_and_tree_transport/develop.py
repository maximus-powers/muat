"""Only open fit, selection and validation data are available to this job."""

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import modal

sys.path.insert(
    0, str(Path(__file__).resolve().parent) if modal.is_local() else "/root/study"
)
from runtime import IMAGE, ROOT, STATE, VOL

app = modal.App("behavioral-flow-development")


@app.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    gpu="L4",
    cpu=1.0,
    memory=4096,
    retries=0,
    timeout=900,
    serialized=True,
    single_use_containers=True,
)
def develop() -> dict[str, Any]:
    before = time.monotonic()
    import torch
    from evaluation import compare
    from fitting import train
    from panels import opened, settings, tokens
    from safetensors.torch import save
    from weight_decoding.behavioral_flow_transport import GRAPHS

    device = torch.cuda.get_device_name()
    if device != "NVIDIA L4":
        raise RuntimeError(device)
    cfg = settings()
    torch.manual_seed(cfg["seed"])
    data = tokens(opened(), "cuda")
    field, diff, priors, losses = train(data["P_fit"][0])
    weights = {
        **{"flow." + k: v for k, v in field.state_dict().items()},
        **{"diff." + k: v for k, v in diff.state_dict().items()},
        "prior": priors,
    }
    blob = save(weights)
    digest = hashlib.sha256(blob).hexdigest()
    results = compare(
        field,
        diff,
        priors,
        data,
        cfg["seed"] + 1000,
        ("G_val_unseen", GRAPHS["G_val_unseen"]),
    )
    torch.cuda.synchronize()
    VOL.reload()
    path = STATE / "development" / (digest + ".safetensors")
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        with path.open("xb") as file:
            file.write(blob)
        VOL.commit()
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Checkpoint drift")
    return {
        "validation": results,
        "fit": {
            "losses": losses,
            "checkpoint": digest,
            "input": modal.current_input_id(),
            "torch": str(torch.__version__),
            "gpu": device,
            "seconds": time.monotonic() - before,
        },
    }


@app.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    cpu=1.0,
    retries=0,
    serialized=True,
    single_use_containers=True,
)
def reader(checkpoint: str) -> dict[str, Any]:
    before = time.monotonic()
    VOL.reload()
    blob = (STATE / "development" / (checkpoint + ".safetensors")).read_bytes()
    if hashlib.sha256(blob).hexdigest() != checkpoint:
        raise ValueError("Durability failure")
    return {
        "sha256": checkpoint,
        "bytes": len(blob),
        "reader": modal.current_input_id(),
        "seconds": time.monotonic() - before,
    }


@app.local_entrypoint()
def main() -> None:
    start = time.monotonic()
    result = develop.remote()
    result["durability"] = reader.remote(result["fit"]["checkpoint"])
    result["durability"]["writer"] = result["fit"]["input"]
    for key, value in result.items():
        (ROOT / "results" / (key + ".json")).write_text(
            json.dumps(value, sort_keys=True, allow_nan=False, indent=2) + "\n"
        )
    print(
        result["fit"]["gpu"],
        result["fit"]["seconds"],
        result["durability"],
        "wall_seconds",
        time.monotonic() - start,
    )
