"""Registration is inert. Production confirmation has no automatic entry point."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import modal

from custody import ENTRY, FINAL, OUTPUT, claim, evaluate, publish, state
from metrics import Row, canonical, require, sha

STUDY = "muat-study46-omnimodal-160k-atlas-vol"
SPOOL = "muat-study46-stage2-spool"
REGISTRY = "muat-study46-independent-audit"


def register(app: modal.App, image: modal.Image) -> Any:
    volume = modal.Volume.from_name(STUDY)
    spool = modal.Volume.from_name(SPOOL)
    audits = modal.Volume.from_name(REGISTRY).with_mount_options(read_only=True)

    @app.function(
        serialized=True,
        image=image,
        volumes={
            "/atlas": volume.with_mount_options(read_only=True),
            "/spool": spool,
            "/audit": audits,
        },
        retries=0,
        nonpreemptible=False,
        block_network=True,
        gpu="L40S",
        max_containers=1,
        single_use_containers=True,
        timeout=900,
    )
    def worker(rec: Row) -> str:
        return sha(
            evaluate(
                Path("/study"),
                Path("/atlas"),
                Path("/spool"),
                Path("/audit"),
                spool,
                rec,
            )
        )

    @app.function(
        serialized=True,
        image=image,
        volumes={"/atlas": volume, "/spool": spool, "/audit": audits},
        retries=0,
        nonpreemptible=True,
        max_containers=1,
        single_use_containers=True,
        timeout=1800,
    )
    def coordinator(token: str, execution: str) -> str:
        root = Path("/atlas")
        transfers = Path("/spool")
        rec = claim(
            Path("/study"),
            root,
            transfers,
            Path("/audit"),
            volume,
            spool,
            token,
            execution,
        )
        result = worker.remote(rec)
        spool.reload()
        require(
            state(root, transfers) == [1, 1, 1, 1, 0]
            and (transfers / ENTRY).read_bytes() == canonical(rec),
            "entry",
        )
        payload = (transfers / OUTPUT).read_bytes()
        require(sha(payload) == result, "worker output")
        publish(root, FINAL, payload, volume)
        publish(
            root,
            "confirmation/heldout.sha256",
            (result + "  heldout.json\n").encode(),
            volume,
        )
        return str(result)

    return coordinator
