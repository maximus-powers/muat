"""Full-size synthetic payloads and disposable custody. Never access result handles."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import modal
from weight_decoding import resilient_stage2_custody as ledger

from custody import ORIGINAL_CLAIM
from score_frozen import (
    DIRECTIVE,
    FROZEN_PATH,
    GROUPS,
    SCOPE,
    SPOOL,
    canonical,
    file_sha,
    require,
    sha,
    verified,
)
from stage2_recovery.assembly import COMMITMENT, RECEIPT, REPLAY, export, verify_export
from stage2_recovery.coordinator import ANCHOR, Registry, coordinate
from stage2_recovery.entry import EntrySpool
from stage2_recovery.history import DIRECTORY, TOKEN, history
from stage2_recovery.records import (
    AUDIT,
    CLAIM,
    FAILED,
    FROZEN,
    INDEX,
    KEY,
    NAMES,
    PLAN,
    PREFIX,
    STUDY,
    Plan,
    Record,
)
from stage2_recovery.run_recovery import guarded_worker
from stage2_recovery.runtime import cpu_image

OWNER = "fc-" + "0" * 26
REPLACEMENT = "fc-" + "1" * 26
V1_FREEZE = "449a0cb4555d03b17d310147352cc054965cdc0b6f83eb9455393494df302b89"
V1_SCORER = "152f356fbba3f94c344d1796532c6e9a374e16f6fdbab510a3f32f5f6dcc329e"


def seed(cache: Path, plan: Plan) -> None:
    """Reconstruct reservation bytes using only repository metadata."""
    require(not any(cache.iterdir()), "Expected an empty fixture")
    manifest = json.loads(verified(STUDY, "dev_freeze_manifest.json"))

    def put(name: str, body: bytes) -> None:
        ledger.publish_exclusive(cache, Path(name), body)

    for name in [*manifest["files"], *FROZEN]:
        put(FROZEN_PATH + "/" + name, verified(STUDY, name))
    for name, digest in manifest["packages"].items():
        local = name.split("/src/")[1]
        path = next(Path(d) / local for d in sys.path if (Path(d) / local).is_file())
        require(sha(path.read_bytes()) == digest, "Wrong test package")
        put("lib/" + local, path.read_bytes())
    (cache / "stage1/frozen").mkdir()
    for prefix, scope, claim, freeze, scorer in (
        ("", SCOPE.removesuffix("_v2"), ORIGINAL_CLAIM, V1_FREEZE, V1_SCORER),
        (
            SPOOL + "/",
            SCOPE,
            CLAIM,
            FROZEN["dev_freeze_manifest.json"],
            FROZEN["scorer_binding.json"],
        ),
    ):
        approval = {
            "scope": scope,
            "token_sha256": sha(f"human:{DIRECTIVE}:{scope}".encode()),
            "binding": {
                "claim_key": scope,
                "freeze_manifest_sha256": freeze,
                "scorer_binding_sha256": scorer,
            },
        }
        reservation = canonical(
            {
                "approval": approval,
                "claim": claim,
                "execution": claim,
                "options": ledger.worker_options(),
                "workers": NAMES,
            }
        )[:-1]
        for base in (
            "tokens/" + TOKEN,
            "bindings/" + sha(scope.encode()),
            "claims/" + claim + "/plan.json",
        ):
            put(prefix + base, reservation)
    put(SPOOL + "/prepared/fixture", b"synthetic")
    for i, row in enumerate(plan.workers):
        stem = f"{SPOOL}/{DIRECTORY}/{i}"
        put(stem + ".intent", canonical(row["worker"])[:-1])
        put(stem + ".json", canonical([PLAN, i, row["call_id"]])[:-1])


def payload(worker: str, manifest: Record) -> Record:
    group = worker.split("/")[1]
    scores: Record = {}
    for task in GROUPS[group]:
        if task == "G_heldout":
            scores[task] = {
                "eos": [1] * 64,
                "repetition": [0.0] * 64,
                "perplexity": 1.5,
                "nll_count": 128,
            }
        else:
            value: object = {"plus": ["pass", "pass"], "hard": ["pass"]}.get(group, 1)
            scores[task] = {str(i): value for i in manifest["panels"][task]["heldout"]}
    return {"worker": worker, "claim": CLAIM, "scores": scores}


def exercise(
    plan: Plan,
    cache: Path,
    volume: ledger.Volume,
    audit: Path,
    review: ledger.Volume,
    registry: Registry,
    entry: EntrySpool,
    *,
    interrupt: bool = False,
) -> str:
    checks = TestCase()
    manifest = json.loads(verified(STUDY, "dev_freeze_manifest.json"))
    seed(cache, plan)
    volume.commit()
    volume.reload()
    spool = cache / PREFIX
    path = f"claims/{plan.pin}/{INDEX}"
    attached: list[str] = []
    spawned: list[str] = []
    opened: list[str] = []

    launches: list[str] = []

    def shard(worker: str, identity: str) -> Record:
        checks.assertEqual((worker, identity), (NAMES[INDEX], CLAIM))
        launches.append(worker)
        if interrupt and len(launches) == 1:
            raise InterruptedError("Preempted in the launcher")
        return payload(worker, manifest)

    class MockCall:
        def __init__(self, call: str, worker: str) -> None:
            self.object_id = call
            self.worker = worker

        def get(self) -> Record:
            checks.assertEqual(
                json.loads(verified(spool, path + ".json"))[2], REPLACEMENT
            )
            if self.object_id != REPLACEMENT:
                opened.append(self.object_id)
                return payload(self.worker, manifest)

            def deliver() -> Record:
                worker = guarded_worker(plan, entry.volume, shard, cache, entry.root)
                with patch(
                    "modal.current_function_call_id", return_value=self.object_id
                ):
                    return worker()

            if interrupt:
                with checks.assertRaises(InterruptedError):
                    deliver()
            return deliver()

    def attach(call: str) -> MockCall:
        checks.assertNotEqual(call, FAILED)
        checks.assertFalse(opened)
        attached.append(call)
        return MockCall(call, NAMES[plan.calls.index(call)])

    def launch() -> MockCall:
        checks.assertEqual(verified(spool, path + ".intent"), canonical(NAMES[INDEX]))
        checks.assertFalse(spawned or opened)
        spawned.append(REPLACEMENT)
        return MockCall(REPLACEMENT, NAMES[INDEX])

    def attempt() -> str:
        with patch("stage2_recovery.coordinator.inputs", autospec=True):
            return coordinate(
                plan,
                cache,
                volume,
                audit,
                f"human:{DIRECTIVE}:{KEY}",
                OWNER,
                lambda: registry,
                launch,
                attach,
                entry,
            )

    with checks.assertRaises(ValueError):
        attempt()
    checks.assertFalse(spool.exists() or attached or spawned or opened)
    checks.assertIsNone(registry.get(KEY))
    ledger.publish_exclusive(audit, Path(AUDIT), plan.audit)
    review.commit()
    review.reload()
    if interrupt:
        with checks.assertRaisesRegex(
            RuntimeError,
            "^Worker execution authorization already consumed; refusing redelivered attempt$",
        ):
            attempt()
        volume.reload()
        history(cache, plan)
        entry.volume.reload()
        marker = json.loads(verified(entry.root, f"worker_entry/{plan.pin}.json"))
        entry.verify(
            verified(spool, f"claims/{plan.pin}/plan.json"),
            plan.pin,
            REPLACEMENT,
            marker["attempt_id"],
        )
        checks.assertEqual(spawned, [REPLACEMENT])
        checks.assertEqual(launches, [NAMES[INDEX]])
        checks.assertEqual(attached, [c for c in plan.calls if c != FAILED])
        checks.assertFalse(opened)
        checks.assertFalse((spool / COMMITMENT).exists() or (spool / RECEIPT).exists())
        checks.assertIsNone(registry.get(ANCHOR))
        return "Same call ID redelivery rejected. Shard entries = 1, mock originals opened = 0, commitment = False."
    anchor = attempt()
    volume.reload()
    history(cache, plan)
    checks.assertEqual(registry.get(ANCHOR), anchor)
    with checks.assertRaises(FileExistsError):
        attempt()
    with checks.assertRaises(FileExistsError):
        ledger.publish_exclusive(spool, Path(RECEIPT), b"duplicate")
    checks.assertEqual(file_sha(spool, RECEIPT), anchor)
    checks.assertEqual(attached, [c for c in plan.calls if c != FAILED])
    checks.assertEqual(spawned, [REPLACEMENT])
    checks.assertEqual(launches, [NAMES[INDEX]])
    checks.assertCountEqual(opened, attached)
    receipt = json.loads(verified(spool, RECEIPT))
    entry.verify(
        verified(spool, f"claims/{plan.pin}/plan.json"),
        plan.pin,
        REPLACEMENT,
        receipt["attempt_id"],
    )
    with TemporaryDirectory() as temp:
        dest = Path(temp) / "fixture"
        checks.assertEqual(
            export(plan, lambda n: verified(spool, n), anchor, dest), REPLAY
        )
        cmd = ["python3.13", "-S", "score_frozen.py"]
        checks.assertEqual(
            subprocess.check_output(cmd, cwd=dest, text=True).strip(), REPLAY
        )
        with (dest / "heldout/scores.json").open("ab") as stream:
            stream.write(b" ")
        checks.assertEqual(
            subprocess.run(cmd, cwd=dest, check=False, capture_output=True).returncode,
            1,
        )
        with checks.assertRaises(ValueError):
            verify_export(plan, dest, anchor)
    return (
        "Missing audit, second use and exclusive overwrite rejected. "
        "195 mock reattachments, 1 mock replacement. "
        + REPLAY
        + " One-byte tamper exit 1."
    )


def smoke(plan: Plan) -> None:
    for interrupt in (True, False):
        fixture(plan, interrupt)


def fixture(plan: Plan, interrupt: bool) -> None:
    from modal_proto.api_pb2 import VOLUME_FS_VERSION_V2

    app = modal.App("muat-study45-recovery-fixture")
    with (
        modal.Volume.ephemeral(version=VOLUME_FS_VERSION_V2) as cache,
        modal.Volume.ephemeral(version=VOLUME_FS_VERSION_V2) as audit,
        modal.Volume.ephemeral(version=VOLUME_FS_VERSION_V2) as spool,
        modal.Dict.ephemeral() as registry,
    ):

        @app.function(
            image=cpu_image(plan),
            gpu=None,
            retries=0,
            nonpreemptible=True,
            volumes={"/fixture": cache, "/review_fixture": audit, "/spool": spool},
            timeout=900,
            serialized=True,
            include_source=False,
        )
        def test(pin: str) -> str:
            from pathlib import Path

            from stage2_recovery.entry import EntrySpool
            from stage2_recovery.records import STUDY, Plan
            from stage2_recovery.runtime import mount

            return exercise(
                Plan.load(STUDY, pin),
                mount(Path("/fixture"), cache),
                cache,
                mount(Path("/review_fixture"), audit),
                audit,
                registry,
                EntrySpool(mount(Path("/spool"), spool), spool),
                interrupt=interrupt,
            )

        with app.run():
            print(test.remote(plan.pin))
