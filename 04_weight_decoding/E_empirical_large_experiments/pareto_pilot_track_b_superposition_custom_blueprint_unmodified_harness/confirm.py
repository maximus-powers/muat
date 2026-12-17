"""Read-only preflight by default. Confirmation requires a separate approval."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import modal
from cloud import app, im, vol


def validate() -> tuple[str, dict[str, Any]]:
    from concurrent.futures import ThreadPoolExecutor

    from panel import check, digest, probes, rows
    from score_frozen import sha
    from seal import verify, verify_development

    root = Path("/opt/study")
    binding = verify(root, Path("/opt/packages"), Path("/opt/config.json"))
    manifest = json.loads((root / "dev_freeze_manifest.json").read_text())
    verify_development(manifest)
    cfg = manifest["config"]
    public = rows(cfg)
    if (
        digest(public) != manifest["open_digest"]
        or probes(public) != manifest["banks"]
        or check(manifest["banks"], public) != manifest["overlap"]
    ):
        raise ValueError("Open artifact mismatch")

    def check_model(key: str) -> None:
        folder = (
            Path("/cache") / ("sources" if key in cfg["models"] else "candidates") / key
        )
        files = manifest["models"][key]
        names = {p.name for p in folder.iterdir() if p.name != "checksums.json"}
        if set(files) != names or any(
            sha(folder / name) != value for name, value in files.items()
        ):
            raise ValueError("Model artifact mismatch " + key)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(check_model, manifest["models"]))
    return binding, manifest


@app.function(
    image=im,
    volumes={"/cache": vol.read_only()},
    timeout=1800,
    serialized=True,
    include_source=False,
)
def preflight() -> dict[str, Any]:
    from seal import inventory

    register = modal.Dict.from_name(
        "muat-blueprint-confirmation", create_if_missing=False
    )

    binding, _ = validate()
    return dict(binding=binding, **inventory(register, Path("/cache/confirmation")))


@app.function(
    image=im,
    volumes={"/cache": vol.read_only()},
    gpu="L4",
    cpu=4,
    memory=24576,
    timeout=2400,
    block_network=True,
    restrict_modal_access=True,
    serialized=True,
    include_source=False,
    single_use_containers=True,
)
def evaluate_once(
    arm: str, panel: dict[str, Any], prose: list[str], claim: dict[str, str]
) -> dict[str, Any]:
    from harness import evaluate
    from seal import verify

    root = Path("/opt/study")
    binding = verify(root, Path("/opt/packages"), Path("/opt/config.json"))
    if (
        claim["binding"] != binding
        or claim["authorization"] != "confirm:" + binding
        or json.loads(Path("/cache/confirmation/exclusive.lock").read_text()) != claim
    ):
        raise PermissionError("Invalid evaluation claim")
    cfg = json.loads(Path("/opt/config.json").read_text())
    if arm not in cfg["arms"]:
        raise ValueError("Unbound arm")
    folder = (
        Path("/cache") / ("sources" if arm in cfg["models"] else "candidates") / arm
    )
    return evaluate(folder, cfg, panel, prose)


@app.function(
    image=im,
    volumes={"/cache": vol},
    timeout=7200,
    retries=0,
    max_containers=1,
    serialized=True,
    include_source=False,
)
def confirm(authorization: str) -> dict[str, Any]:
    from panel import check, rows
    from score_frozen import canonical, summarize
    from seal import confirmation_prose, reserve

    folder = Path("/cache/confirmation")
    register = modal.Dict.from_name(
        "muat-blueprint-confirmation", create_if_missing=False
    )
    approvals = modal.Dict.from_name("muat-blueprint-approval", create_if_missing=False)
    binding, manifest = validate()
    cfg = manifest["config"]
    owner = modal.current_input_id() or ""
    vol.reload()
    if approvals.get(binding) != authorization:
        raise PermissionError("Missing separate approval")
    reserve(register, vol, folder, binding, authorization, owner)
    if approvals.get(binding) != authorization:
        raise PermissionError("Approval changed")
    claim = {"owner": owner, "binding": binding, "authorization": authorization}
    panel = rows(cfg, confirmation=True)
    prose = confirmation_prose()
    overlap = check(manifest["banks"], {**panel, "prose": prose})
    arms = cfg["arms"]
    results = evaluate_once.map(
        arms, [panel] * len(arms), [prose] * len(arms), [claim] * len(arms)
    )
    records = dict(zip(arms, results, strict=True))
    payload = canonical(
        {
            "claim": claim,
            "records": records,
            "overlap": overlap,
            "summary": summarize(records, cfg, cfg["confirmation_count"]),
        }
    )
    with (folder / "confirmation.json").open("x") as stream:
        json.dump(payload, stream, sort_keys=True, allow_nan=False)
    vol.commit()
    return dict(payload["summary"])


if __name__ == "__main__":
    with modal.enable_output(), app.run():
        if os.environ.get("MUAT_CONFIRM_AUTHORIZATION"):
            print(confirm.remote(os.environ["MUAT_CONFIRM_AUTHORIZATION"]))
        else:
            print(preflight.remote())
