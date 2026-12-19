"""Repeat the network isolation check on one synthetic case with no writable volumes."""

from __future__ import annotations

import json
import sys
from typing import Any

import modal


def run(name: str) -> None:
    if not name.startswith("muat-study46-replica-"):
        raise ValueError("replication volumes only")
    volume = modal.Volume.from_name(name)
    app = modal.App("muat-study46-isolation")

    @app.function(
        serialized=True,
        image=modal.Image.debian_slim(),
        block_network=True,
        retries=0,
        nonpreemptible=False,
        gpu="L40S",
        timeout=120,
        single_use_containers=True,
        volumes={"/atlas": volume.with_mount_options(read_only=True)},
    )
    def trial() -> dict[str, Any]:
        import os
        import socket
        import subprocess
        import sys
        from pathlib import Path

        sys.path.insert(0, "/atlas/runtime")
        import metrics

        device = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
        ).strip()
        try:
            with socket.create_connection(("huggingface.co", 443), timeout=3):
                raise ValueError("network accessible")
        except OSError as error:
            return dict(
                metrics.smoke(),
                gpu=device,
                network_failure=type(error).__name__,
                call=os.environ.get("MODAL_TASK_ID"),
                code_sha256=metrics.sha(Path(metrics.__file__).read_bytes()),
            )

    with app.run():
        print(
            json.dumps(
                dict(trial.remote(), app=app.app_id, block_network=True), sort_keys=True
            )
        )


if __name__ == "__main__":
    run(sys.argv[1])
