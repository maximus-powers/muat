"""Run only the open fit and validation protocol on one L4."""

import time
from pathlib import Path
from typing import Any

import modal
from runtime import VOL, mounted_image

app = modal.App("rosetta-development")


@app.function(
    image=mounted_image(),
    volumes={"/vol": VOL},
    cpu=2,
    memory=12288,
    gpu="L4",
    timeout=1800,
    retries=0,
    serialized=True,
    include_source=False,
    single_use_containers=True,
)
def development() -> dict[str, Any]:
    start = time.monotonic()
    VOL.reload()
    import torch
    from collect import open_data
    from models import verify_snapshots

    verify_snapshots()
    torch.backends.cudnn.allow_tf32 = False
    data = open_data()
    data["runtime"] = {
        "device": torch.cuda.get_device_name(),
        "seconds": time.monotonic() - start,
        "input_id": modal.current_input_id(),
    }
    return data


if __name__ == "__main__":
    import pickle

    with modal.enable_output(), app.run():
        data = development.remote()
        print(data["runtime"])
        Path("/tmp/rosetta-open.pkl").write_bytes(pickle.dumps(data))
