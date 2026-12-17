"""Run the synthetic recovery on an isolated, ephemeral Modal Volume v2."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import modal
from modal_proto import api_pb2

from pilot.custody import sha
from reserved_coordinator import STUDY as REMOTE_STUDY
from stage2_recovery import commit
from stage2_recovery.custody import (
    COMMITMENT,
    EXECUTION,
    LOCK,
    V1_LOCK,
    Registry,
    Store,
    inspect_custody,
)
from stage2_recovery.publication import write_new
from stage2_recovery.records import (
    BINDING,
    HERE,
    RECOVERY_KEY,
    REPLAYED,
    STUDY,
    Plan,
    Record,
)
from stage2_recovery.run_recovery import VOLUMES, cpu_image, mount_root

MOUNT = Path("/fixture")


def exercise(volume: modal.Volume, claims: modal.Dict, pin: str) -> Record:
    from stage2_recovery.test_recovery import generate, synthetic_registry

    root = mount_root(MOUNT, volume)
    if root.parent != VOLUMES or any(root.iterdir()) or claims.len():
        raise ValueError("Expected an empty mounted test Volume and Dict")
    Plan.load(REMOTE_STUDY, pin)
    with TemporaryDirectory(dir="/tmp") as directory:
        plan, base = generate(Path(directory))
        fixture, approval = synthetic_registry(plan)
        for key, value in fixture.claims.items():
            if not claims.put(key, value, skip_if_exists=True):
                raise FileExistsError("Test claim exists")
        registry = Registry(claims, fixture.approvals)
        for name in ("state", "spool"):
            for path in (base / name).rglob("*"):
                if path.is_file():
                    dest = root / path.relative_to(base)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    write_new(dest, path.read_bytes())
        state = root / "state"
        spool = Store(root / "spool")
        artifacts = state / "artifacts"
        empty = artifacts / "fc-test0/bigcodebench"
        empty.mkdir(parents=True)
        existing = artifacts / "fc-test0/logs/upstream.log"
        existing.parent.mkdir()
        write_new(existing, b"synthetic")
        try:
            write_new(existing, b"replacement")
        except FileExistsError:
            pass
        else:
            raise RuntimeError("Exclusive creation did not reject a duplicate")
        original = sha(state / V1_LOCK)
        volume.commit()
        volume.reload()
        mounted = Store(state)
        status = inspect_custody(plan, registry, mounted, spool)
        checksum = commit.finalize(plan, registry, volume, state, spool, approval)
        volume.reload()
        count = len(list(artifacts.glob("*/receipt.json")))
        if (
            status["verified_transfers"] != 104
            or count != 104
            or (empty / "bigcodebench.jsonl").read_bytes() != b"{}\n"
            or existing.read_bytes() != b"synthetic"
            or sha(state / V1_LOCK) != original
            or claims.get(EXECUTION) != sha(state / LOCK)
            or claims.get(COMMITMENT) != checksum
            or commit.export(plan, registry, mounted, approval) != checksum
        ):
            raise ValueError("Synthetic recovery failed after reload")
        registry.verify_lock(plan, mounted, claims.get(RECOVERY_KEY))
        return {
            "call_id": modal.current_function_call_id(),
            "mount": str(root),
            "binding_sha256": pin,
            "receipts": count,
            "synthetic_commitment": checksum,
            "replay": REPLAYED,
        }


def main() -> None:
    app = modal.App("track-a-synthetic-recovery")
    with (
        modal.Volume.ephemeral(version=api_pb2.VOLUME_FS_VERSION_V2) as eph_vol,
        modal.Dict.ephemeral() as claims,
    ):
        job = app.function(
            image=cpu_image(STUDY, synthetic=True),
            volumes={str(MOUNT): eph_vol},
            gpu=None,
            retries=0,
            timeout=900,
            serialized=True,
            include_source=False,
        )(exercise)
        with app.run():
            print(json.dumps(job.remote(eph_vol, claims, sha(HERE / BINDING))))


if __name__ == "__main__":
    main()
