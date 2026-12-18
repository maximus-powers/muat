"""Single-use coordination. Only the independent registry supplies approval."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from weight_decoding import resilient_stage2_custody as ledger

from inputs import verify_inputs
from score_frozen import SCOPE, canonical, read, require, sha, verify, verify_payload

STANDING = "human:88988207-ed6b-428e-923a-8d3985c20ef1:" + SCOPE
TEST_TOKEN = "human:00000000-0000-4000-8000-000000000044:synthetic"


def exclusive(root: Path, relative: str, body: bytes) -> None:
    try:
        ledger.publish_exclusive(root, Path(relative), body)
    except FileExistsError:
        # Reuse only an identical complete publication on resume.
        if ledger._read(root, Path(relative)) != body:
            raise ValueError("Conflicting publication") from None


def coordinate(
    study: Path,
    cache: Path,
    spool: Path,
    volume: ledger.Volume,
    transfers: ledger.Volume,
    registry: Path,
    token: str,
    execution: str,
    spawn: Callable[[str], Any],
    reattach: Callable[[str], Any],
) -> bytes:
    dev, freeze, scorer = verify(study)
    scope = dev["scope"]
    synthetic = scope == "synthetic"
    require(
        dev["status"] == ("test" if synthetic else "frozen"), "Development incomplete"
    )
    expected = TEST_TOKEN if synthetic else STANDING
    binding = ledger.Binding(scope, freeze, scorer)
    audit = read(registry / "referee.json")
    require(
        canonical(audit)
        == canonical(
            {
                "binding": asdict(binding),
                "verdict": "pass",
                "independent": True,
                "preclaim": True,
            }
        ),
        "Missing independent preclaim decision",
    )
    approval = ledger.Authorization(scope, sha(expected.encode()), binding)
    approval.validate(token, scope, binding)
    require(bool(execution.strip()), "Missing execution ID")
    claim = sha(canonical(asdict(binding)))
    cache = cache.resolve(strict=True)
    spool = spool.resolve(strict=True)
    volume.reload()
    transfers.reload()
    workers = tuple(dev["workers"])
    verify_inputs(study, cache, dev)
    exclusive(cache, "approvals/" + claim, canonical(audit))
    exclusive(cache, "executions/" + claim, canonical({"execution": execution}))
    exclusive(cache, "locks/" + claim, canonical(asdict(binding)))
    volume.commit()
    receipts = ledger.CoordinatorLedger(cache, volume).coordinate(
        claim_sha256=claim,
        execution_id=execution,
        scope=scope,
        binding=binding,
        token=token,
        approval=approval,
        workers=workers,
        spawn=spawn,
        from_id=reattach,
    )
    transfers.reload()
    results = []
    for worker, receipt in zip(workers, receipts, strict=True):
        blob = ledger._read(spool, Path("outputs") / sha(worker.encode()))
        if blob is None or sha(blob) != receipt:
            raise ValueError("Uncommitted worker payload")
        import json

        payload = json.loads(blob)
        require(
            payload["worker"] == worker
            and canonical(payload) == blob
            and payload["execution"] == execution,
            "Worker mismatch",
        )
        verify_payload(dev, worker, payload)
        results.append({"worker": worker, "payload": payload, "sha256": receipt})
    body = canonical(
        {
            "scope": scope,
            "manifest": freeze,
            "scorer": scorer,
            "execution": execution,
            "results": results,
        }
    )
    exclusive(cache, "commitments/" + claim, body)
    volume.commit()
    return body


def fixture(root: Path) -> None:
    root.mkdir(exist_ok=True)
    dev = canonical(
        {
            "status": "test",
            "scope": "synthetic",
            "files": {},
            "workers": ["fixture/a", "fixture/b"],
        }
    )
    (root / "inputs.json").write_bytes(
        canonical({"workers": ["fixture/a", "fixture/b"]})
    )
    (root / "dev_freeze_manifest.json").write_bytes(dev)
    binding = canonical(
        {
            "scope": "synthetic",
            "manifest_sha256": sha(dev),
            "files": {"score_frozen.py": sha((root / "score_frozen.py").read_bytes())},
        }
    )
    (root / "scorer_binding.json").write_bytes(binding)
    (root / "referee.json").write_bytes(
        canonical(
            {
                "independent": True,
                "preclaim": True,
                "verdict": "pass",
                "binding": asdict(ledger.Binding("synthetic", sha(dev), sha(binding))),
            }
        )
    )


def synthetic_worker(
    root: Path, worker: str, execution: str, volume: ledger.Volume
) -> str:
    require(worker in {"fixture/a", "fixture/b"}, "Only synthetic workers")
    payload = canonical(
        {"worker": worker, "execution": execution, "scores": [0, 1] * 32}
    )
    receipt = ledger.publish_exclusive(
        root, Path("outputs") / sha(worker.encode()), payload
    )
    volume.commit()
    return receipt


def reattach_modal(call_id: str) -> Any:
    """The ledger reads object_id before get, so resolve the lazy handle now."""
    import modal

    return modal.FunctionCall.from_id(call_id).hydrate()
