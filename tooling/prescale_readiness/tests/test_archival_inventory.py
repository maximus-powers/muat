"""Check the archival inventory offline without opening any Modal volumes."""

import gzip
import json
from hashlib import sha256
from pathlib import Path

from tooling.prescale_readiness._circuit_pins import ATOMIC, PLACEMENT, SHOOTOUT
from tooling.prescale_readiness.replay import digest, read

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]


def canonical_sha256(data: object) -> str:
    return sha256(
        (json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n").encode()
    ).hexdigest()


def test_volume_archival_inventory() -> None:
    inventory = read(HERE / "volume_archival_inventory.json")
    assert inventory["schema_version"] == 1
    assert inventory["access"] == "read_only"
    assert inventory["destination"] == "Hugging Face"
    assert inventory["publication"] == "explicit_human_approval_required"
    earlier = inventory["earlier"]
    assert earlier["volume"] == "muat-refinement-vol"
    files = earlier["files_sha256"]
    assert len(files) == 11
    for name, pin in files.items():
        file = (ROOT / name).resolve()
        assert file.is_relative_to(ROOT) and digest(file) == pin
        if file.name != "heldout_receipt.json":
            assert earlier["volume"] in file.read_text()
        else:
            assert any(
                key in files
                for key in (
                    str(Path(name).with_name("durability.json")),
                    str(Path(name).with_name("dev_freeze_manifest.json")),
                )
            )

    studies = inventory["studies"]
    assert set(studies) == {"43", "44", "45"}
    completed, incomplete = [1, 1, 1, 1, 1], [1, 1, 1, 1, 0]
    counts = ["approvals", "claims", "executions", "locks", "commitments"]
    atomic = ROOT / ATOMIC
    receipt = digest(atomic / "heldout_receipt.json")
    assert receipt == (atomic / "heldout_commitment.sha256").read_text()
    assert studies["43"] == {
        "path": str(ATOMIC),
        "volumes": {
            "checkpoints_and_transcripts": "muat-study43-atomic-routers-vol",
            "audit": "muat-study43-independent-audit",
        },
        "count_order": counts,
        "custody": {"v1": incomplete, "v2": completed},
        "commitment_file_sha256": digest(atomic / "heldout_commitment.sha256"),
        "receipt_sha256": receipt,
        "transcripts_sha256": read(atomic / "heldout_receipt.json")[
            "transcripts_sha256"
        ],
    }

    # Reconstruct the canonical claim and preclaim record specified by custody.py.
    placement = ROOT / PLACEMENT
    manifest = placement / "dev_freeze_manifest.json"
    binding = {
        "claim_key": read(manifest)["scope"],
        "freeze_manifest_sha256": digest(manifest),
        "scorer_binding_sha256": digest(placement / "scorer_binding.json"),
    }
    audit = {
        "binding": binding,
        "verdict": "pass",
        "independent": True,
        "preclaim": True,
    }
    with gzip.open(placement / "heldout.json.gz") as stream:
        content = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            content.update(block)
        size = stream.tell()
    assert content.hexdigest() == (placement / "heldout.sha256").read_text().strip()
    assert studies["44"] == {
        "path": str(PLACEMENT),
        "volumes": {
            "checkpoints_and_commitment": "muat-study44-circuit-placement-vol",
            "worker_outputs": "muat-study44-circuit-placement-spool",
            "audit": "muat-study44-independent-audit",
        },
        "count_order": counts,
        "custody": {"v1": completed},
        "claim_sha256": canonical_sha256(binding),
        "audit_sha256": canonical_sha256(audit),
        "commitment_sha256": content.hexdigest(),
        "uncompressed_bytes": size,
    }

    shootout = ROOT / SHOOTOUT
    claim = shootout / "heldout/claim.json"
    recovery = read(shootout / "recovery_receipt.json")
    commitment = sha256(
        claim.read_bytes() + (shootout / "heldout/scores.json").read_bytes()
    ).hexdigest()
    assert recovery["heldout_commitment"] == commitment
    assert (shootout / "heldout/commitment.sha256").read_text() == commitment + "\n"
    assert studies["45"] == {
        "path": str(SHOOTOUT),
        "volumes": {
            "checkpoints_and_commitment": "muat-study45-flagship-shootout-vol",
            "audit_v2": "muat-study45-independent-audit-v2",
            "audit_v2_recovery": "muat-study45-independent-audit-v2-recovery",
            "recovery_spool": read(
                ROOT / SHOOTOUT / "stage2_recovery/recovery_binding.json"
            )["worker_entry_volume"],
        },
        "count_order": ["tokens", "bindings", "claims", "plans", "commitments"],
        "custody": {"v1": incomplete, "v2": incomplete, "v2_recovery": completed},
        "commitment_sha256": commitment,
        "audit_v2_sha256": read(claim)["audit_sha256"],
        "audit_v2_recovery_sha256": recovery["audit_sha256"],
    }
