"""Restricted confirmation entrypoint. No task loading during preflight."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from gates import LOCK, mounted, owns, reserve, sealed, verify_weights
from score_frozen import (
    ARMS,
    OUTPUT,
    RECEIPT,
    SIZES,
    export,
    get,
    identity,
    replay,
    verify,
)


def measure(study: Path, root: Path, cfg: dict[str, Any], check: Any) -> dict[str, Any]:
    check()
    verify_weights(study, root)

    import gc
    import shutil
    import tempfile

    import torch
    from behavioral_fingerprinting.decontamination import scan_overlap
    from datasets import load_dataset  # type: ignore[import-untyped]

    from checkpoints import PATCH, copy_checked, guards, load
    from harness import evaluate, prepare
    from panel import banks
    from score_frozen import digest

    check()
    names = cfg["confirmation_tasks"]
    n = cfg["confirmation_items"]
    manager, tasks, audit = prepare(names, n, cfg["confirmation_start"])
    check()
    prose = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    texts = [row["text"] for row in prose if 256 <= len(row["text"]) <= 512][:12]
    if len(texts) != 12 or not scan_overlap(banks(), {"prose": texts}).passed:
        raise ValueError("Guard leakage")
    payload: dict[str, Any] = {}
    for size in SIZES:
        compiled = root / "open" / "transfer" / ("compiled_" + size)
        info = get(study / f"results/validate_{size}.json")["info"]
        payload[size] = {}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "model"
            copy_checked(compiled / "checkpoint", folder, info["checkpoint"])
            for arm in ARMS:
                check()
                shutil.copyfile(compiled / (arm + ".safetensors"), folder / PATCH)
                if digest(folder / PATCH) != info["patches"][arm]:
                    raise ValueError(arm)
                model, tok = load(folder)
                guard = guards(model, tok, texts[:8], [s[:80] for s in texts[8:]])
                del model, tok
                gc.collect()
                torch.cuda.empty_cache()
                check()
                scores = evaluate(
                    folder, names, n, manager, tasks, start=cfg["confirmation_start"]
                )
                payload[size][arm] = {"guard": guard, "scores": scores, "audit": audit}
                gc.collect()
                torch.cuda.empty_cache()
    return payload


def recover(
    root: Path,
    claims: Any,
    approvals: Any,
    expected: str,
    auth: str,
    cfg: dict[str, Any],
) -> dict[str, str]:
    lock = get(root / LOCK)
    record = identity(expected, auth, lock["owner"], lock["call_id"])
    owns(
        root, claims, approvals, record, lambda: lock["owner"], lambda: lock["call_id"]
    )
    files = replay(root / OUTPUT, expected, cfg, persisted=record)
    return {name: data.decode() for name, data in files.items()}


def execute(action: str, expected: str, auth: str) -> dict[str, Any]:
    import modal
    import torch

    from runtime import NAME

    study = Path("/opt/study")
    root = Path("/vol")
    vol = modal.Volume.from_name(NAME)
    claims = modal.Dict.from_name(NAME + "-claims")
    vol.reload()
    if action != "export":
        sealed(root, claims)
    manifest = mounted(study, root, expected)
    cfg = manifest["settings"]
    if action == "preflight":
        if torch.cuda.is_available():
            raise ValueError("Requires CPU")
        return {**sealed(root, claims), "binding": expected, "gpu": 0}
    approvals = modal.Dict.from_name(NAME + "-approvals")
    if action == "export":
        return recover(root, claims, approvals, expected, auth, cfg)
    if action != "score":
        raise ValueError(action)

    def owner() -> str:
        return str(modal.current_input_id())

    def call_id() -> str:
        return str(modal.current_function_call_id())

    claim = reserve(root, vol, claims, approvals, expected, auth, owner, call_id)

    def check() -> None:
        owns(root, claims, approvals, claim, owner, call_id)

    payload = measure(study, root, cfg, check)
    check()
    files = export(payload, claim, cfg)
    (root / OUTPUT).mkdir()
    for name, data in files.items():
        with (root / OUTPUT / name).open("xb") as f:
            f.write(data)
    vol.commit()
    vol.reload()
    check()
    commitment = json.loads(files[RECEIPT])["claim_commitment_sha256"]
    replay(root / OUTPUT, expected, cfg, persisted=claim, commitment=commitment)
    return {"persisted": sorted(files), "claim_commitment_sha256": commitment}


def main() -> None:
    import modal

    from runtime import NAME, image

    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("action", choices=["preflight", "score", "export"])
    parser.add_argument("--approved-binding", required=True)
    parser.add_argument("--authorization", default="")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    verify(here, args.approved_binding)
    scoring = args.action == "score"
    if args.action != "preflight" and not args.authorization:
        raise ValueError("Missing authority")
    vol = modal.Volume.from_name(NAME)
    app = modal.App(NAME + "-confirmation")
    worker = app.function(
        image=image(),
        volumes={"/vol": vol if scoring else vol.read_only()},
        gpu="L4" if scoring else None,
        timeout=86400 if scoring else 2400,
        retries=0,
        single_use_containers=True,
        serialized=True,
        cpu=4,
        memory=49152 if scoring else 12288,
    )(execute)
    with modal.enable_output(), app.run():
        call = worker.spawn(args.action, args.approved_binding, args.authorization)
        print(call.object_id, flush=True)
        response = call.get()
    if args.action == "export":
        folder = here / "results" / OUTPUT
        folder.mkdir()
        for key, value in response.items():
            if Path(key).name != key:
                raise ValueError(key)
            (folder / key).write_text(value)
        replay(
            folder,
            args.approved_binding,
            get(here / "dev_freeze_manifest.json")["settings"],
        )
    else:
        print(json.dumps(response, sort_keys=True))


if __name__ == "__main__":
    main()
