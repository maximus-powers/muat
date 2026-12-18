"""Inspect or register without dispatch, recover once under approval, or export."""

from __future__ import annotations

import argparse
import getpass
from collections.abc import Callable
from pathlib import Path
from typing import Any

import modal
from weight_decoding import resilient_stage2_custody as ledger

from confirmation import register_functions
from modal_runs import images
from score_frozen import canonical, file_sha, require, sha
from stage2_recovery.assembly import RECEIPT, export, verify_export
from stage2_recovery.coordinator import ANCHOR
from stage2_recovery.records import (
    AUDIT,
    BINDING,
    CLAIM,
    CPU,
    ENTRY_VOLUME,
    FOLDER,
    GPU,
    IMAGE,
    INDEX,
    KEY,
    PREFIX,
    REFEREE,
    REGISTRY,
    STUDY,
    TOKEN_HASH,
    VOLUME,
    WORKER,
    Plan,
    Record,
)
from stage2_recovery.runtime import check, cpu_image


class Undecorated:
    """Extract the frozen nested worker without registering any v2 function."""

    def function(self, **options: Any) -> Any:
        return lambda fn: fn


def guarded_worker(
    plan: Plan,
    spool: ledger.Volume,
    original: Callable[[str, str], Record],
    cache_root: Path = Path("/cache"),
    spool_root: Path = Path("/spool"),
) -> Callable[[], Record]:
    """Serialize only the wrapper and frozen launcher into the unchanged live image."""
    key, identity, pin = WORKER, CLAIM, plan.pin
    claim = f"{PREFIX}/claims/{pin}/"
    intent, expected = claim + f"{INDEX}.intent", canonical(key)
    shard_hash = file_sha(STUDY, "shard.py")

    def worker_body() -> dict[str, Any]:
        import sys
        from pathlib import Path
        from uuid import uuid4

        import modal

        spool.reload()
        root = spool_root.resolve(strict=True)
        marker = "worker_entry/" + pin + ".json"
        consumed = "Worker execution authorization already consumed; refusing redelivered attempt"
        if (root / marker).exists() or (root / marker).is_symlink():
            raise RuntimeError(consumed)

        # The live image has no checkout. Import the verified helpers from /cache.
        frozen = cache_root / "stage1/frozen_v2"
        sys.path[:0] = [str(cache_root / "lib"), str(frozen)]
        try:
            from weight_decoding.resilient_stage2_custody import publish_exclusive

            from score_frozen import canonical, file_sha, require, sha, verified
        finally:
            del sys.path[:2]

        dispatch = verified(root, "dispatch.json")
        require(
            {p.name for p in root.iterdir()} == {"dispatch.json"}
            and dispatch == verified(cache_root, claim + "plan.json")
            and verified(cache_root, intent) == expected
            and file_sha(frozen, "shard.py") == shard_hash,
            "Missing recovery intent or altered shard",
        )
        call = modal.current_function_call_id()
        require(bool(call), "Missing worker call ID")
        attempt = str(uuid4())
        body = canonical(
            {
                "attempt_id": attempt,
                "binding": pin,
                "call_id": call,
                "dispatch_sha256": sha(dispatch),
            }
        )
        witness = attempt + ".sha256"
        try:
            publish_exclusive(root, Path(marker), body)
        except FileExistsError as exc:
            raise RuntimeError(consumed) from exc
        # Distinct filenames also expose overlapping writers across Volume snapshots.
        publish_exclusive(root, Path(witness), sha(body).encode())
        spool.commit()
        spool.reload()
        require(
            {p.name for p in root.iterdir()}
            == {"dispatch.json", "worker_entry", witness}
            and {p.name for p in (root / "worker_entry").iterdir()} == {pin + ".json"}
            and verified(root, marker) == body
            and verified(root, witness) == sha(body).encode()
            and verified(root, "dispatch.json") == dispatch,
            "Ambiguous or missing worker entry",
        )
        return {"attempt_id": attempt, "payload": original(key, identity)}

    return worker_body


def register(
    app: Any, cache: Any, referee: Any, spool: Any, plan: Plan
) -> tuple[Any, Any, Any]:
    recipes = images()
    live = recipes["live"]
    original = register_functions(Undecorated(), cache, referee, recipes)["score_live"]
    decorate_worker = app.function(
        name="recover_live",
        image=live,
        volumes={"/cache": cache.read_only(), "/spool": spool},
        serialized=True,
        include_source=False,
        **GPU,
    )
    worker = decorate_worker(guarded_worker(plan, spool, original))

    decorate_cpu = app.function(
        name="coordinator",
        image=cpu_image(plan),
        volumes={"/cache": cache, "/referee": referee.read_only(), "/spool": spool},
        serialized=True,
        include_source=False,
        **CPU,
    )

    def run(pin: str, token: str) -> str:
        from pathlib import Path

        import modal

        from custody import from_id
        from score_frozen import require
        from stage2_recovery.coordinator import coordinate
        from stage2_recovery.entry import EntrySpool
        from stage2_recovery.records import REGISTRY, STUDY, Plan
        from stage2_recovery.runtime import mount

        cache.reload()
        root = mount(Path("/cache"), cache)
        audit = mount(Path("/referee"), referee)
        entry = mount(Path("/spool"), spool)
        owner = modal.current_function_call_id()
        require(
            len({root, audit, entry}) == 3
            and bool(owner)
            and bool(modal.current_input_id()),
            "Detached coordinator and independent audit required",
        )
        return coordinate(
            Plan.load(STUDY, pin),
            root,
            cache,
            audit,
            token,
            str(owner),
            lambda: modal.Dict.from_name(REGISTRY, create_if_missing=True),
            worker.spawn,
            from_id,
            EntrySpool(entry, spool),
        )

    return decorate_cpu(run), worker, live


def registration(plan: Plan) -> None:
    from modal_proto.api_pb2 import VOLUME_FS_VERSION_V2

    app = modal.App("muat-study45-recovery-registration")
    with (
        modal.Volume.ephemeral(version=VOLUME_FS_VERSION_V2) as cache,
        modal.Volume.ephemeral(version=VOLUME_FS_VERSION_V2) as referee,
        modal.Volume.ephemeral(version=VOLUME_FS_VERSION_V2) as spool,
    ):
        cpu, worker, live = register(app, cache, referee, spool, plan)
        with app.run():
            require(
                cpu.object_id
                and worker.object_id
                and cpu.object_id != worker.object_id
                and live.object_id == IMAGE,
                "Incomplete registration or changed image",
            )
            print(
                app.app_id,
                cpu.object_id,
                worker.object_id,
                live.object_id,
                "Registered one CPU coordinator and one A100-80GB worker. No calls submitted.",
            )


def recover(plan: Plan) -> None:
    from modal_proto.api_pb2 import VOLUME_FS_VERSION_V2

    token = getpass.getpass("Scoped human recovery token: ")
    if sha(token.encode()) != TOKEN_HASH:
        raise PermissionError("Wrong human recovery scope")
    cache = modal.Volume.from_name(VOLUME)
    referee = modal.Volume.from_name(REFEREE)
    require(
        b"".join(referee.read_file(AUDIT)) == plan.audit, "Incorrect recovery audit"
    )
    spool = modal.Volume.from_name(
        ENTRY_VOLUME, version=VOLUME_FS_VERSION_V2, create_if_missing=True
    )
    app = modal.App("muat-study45-recovery")
    coordinator, _, live = register(app, cache, referee, spool, plan)
    with app.run(detach=True):
        require(live.object_id == IMAGE, "Changed live image")
        call = coordinator.spawn(plan.pin, token)
        print(app.app_id, call.object_id, flush=True)
        print("Receipt SHA-256", call.get())


def download(plan: Plan, dest: Path) -> None:
    cache = modal.Volume.from_name(VOLUME)
    referee = modal.Volume.from_name(REFEREE)
    require(
        b"".join(referee.read_file(AUDIT)) == plan.audit, "Incorrect recovery audit"
    )
    registry = modal.Dict.from_name(REGISTRY)
    anchor = registry.get(ANCHOR)
    require(isinstance(anchor, str), "No committed receipt")

    def read(name: str) -> bytes:
        return b"".join(cache.read_file(PREFIX + "/" + name))

    require(
        sha(read(RECEIPT)) == anchor
        and registry.get(KEY) == sha(read(f"claims/{plan.pin}/plan.json")),
        "Reservation mismatch",
    )
    print(export(plan, read, anchor, dest))
    print("Receipt SHA-256", anchor)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--check-registration", action="store_true")
    mode.add_argument("--smoke-ephemeral", action="store_true")
    mode.add_argument("--register-and-recover", action="store_true")
    mode.add_argument("--export", type=Path)
    mode.add_argument("--verify", type=Path)
    parser.add_argument("--binding")
    parser.add_argument("--receipt-sha256")
    args = parser.parse_args()
    if (args.register_and_recover or args.export or args.verify) and not args.binding:
        parser.error("Supply the independently approved --binding")
    if bool(args.verify) != (args.receipt_sha256 is not None):
        parser.error("Use --receipt-sha256 with --verify only")
    plan = Plan.load(STUDY, args.binding or file_sha(STUDY, FOLDER + "/" + BINDING))
    if args.preflight:
        check(plan)
    elif args.check_registration:
        registration(plan)
    elif args.smoke_ephemeral:
        from stage2_recovery.smoke import smoke

        smoke(plan)
    elif args.verify:
        print(verify_export(plan, args.verify, args.receipt_sha256))
    elif args.export:
        download(plan, args.export)
    elif args.register_and_recover:
        recover(plan)


if __name__ == "__main__":
    main()
