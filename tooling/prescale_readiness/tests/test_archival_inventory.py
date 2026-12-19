"""Check the archival inventory offline without opening any Modal volumes."""

import gzip
import json
from hashlib import sha256
from pathlib import Path

from tooling.prescale_readiness._circuit_pins import ATOMIC, PLACEMENT, SHOOTOUT
from tooling.prescale_readiness._omnimodal_pins import FLAGSHIP, HUB_ATLAS, OMNIMODAL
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
    assert set(studies) == {"43", "44", "45", "46", "47"}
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


def test_atlas_custody() -> None:
    inventory = read(HERE / "volume_archival_inventory.json")
    atlas = ROOT / HUB_ATLAS
    receipt = read(atlas / "heldout.json")
    assert digest(atlas / "heldout.json") == OMNIMODAL[HUB_ATLAS]["heldout.json"]
    assert digest(atlas / "SHA256SUMS") == OMNIMODAL[HUB_ATLAS]["SHA256SUMS"]
    binding = receipt["binding"]
    claim = {
        "binding": binding,
        "execution": receipt["execution"],
        "input": read(atlas / "dev_freeze_manifest.json")["cases_sha256"],
    }
    audit = dict(binding=binding, independent=True, preclaim=True, verdict="pass")
    volumes = {
        "atlas": "muat-study46-omnimodal-160k-atlas-vol",
        "worker_outputs": "muat-study46-stage2-spool",
        "dispatch": "muat-study46-stage2-dispatch",
        "audit": "muat-study46-independent-audit",
    }
    confirmation = (atlas / "confirmation.py").read_text()
    for key in ("atlas", "worker_outputs", "audit"):
        assert f'"{volumes[key]}"' in confirmation
    assert inventory["studies"]["46"] == {
        "path": str(HUB_ATLAS),
        "volumes": volumes,
        "roots": {
            "atlas": ["/bundle", "/freeze", "/confirmation"],
            "worker_outputs": ["/confirmation"],
            "dispatch": ["/"],
            "audit": ["/"],
        },
        "count_order": ["claims", "intents", "entries", "outputs", "exports"],
        "custody": {"confirmation": [1, 1, 1, 1, 1]},
        "manifest_sha256": digest(atlas / "manifest.json"),
        "checksums_sha256": OMNIMODAL[HUB_ATLAS]["SHA256SUMS"],
        "claim_sha256": canonical_sha256(claim),
        "audit_sha256": canonical_sha256(audit),
        "commitment_sha256": OMNIMODAL[HUB_ATLAS]["heldout.json"],
    }


def test_flagship_custody() -> None:
    inventory = read(HERE / "volume_archival_inventory.json")
    suite = ROOT / FLAGSHIP
    binding = read(suite / "stage2_recovery/recovery_binding.json")
    production = binding["production"]
    with gzip.open(suite / "heldout.json.gz") as stream:
        receipt = json.load(stream)
    recovery = receipt["recovery"]
    expected = OMNIMODAL[FLAGSHIP]["heldout.json.gz"]
    assert digest(suite / "heldout.json.gz") == expected
    commitment = {
        "claim_sha256": canonical_sha256(recovery),
        "sha256": expected,
        "state": binding["export_state"],
    }
    assert production["state"] == recovery["production_state"] == "1/1/1/1/0"
    assert binding["export_state"] == recovery["export_state"] == "1/1/1/1/1"
    assert len(production["records"]) == 119
    assert canonical_sha256(receipt["referee"]) == production["referee_sha256"]
    assert inventory["studies"]["47"] == {
        "path": str(FLAGSHIP),
        "volumes": {
            "prestage": "muat-study47-clean-flagship-vol",
            "compiled": "muat-study47-stage1-muat-vol",
            "production": production["volume"],
            "audit": production["audit"].split(":")[0],
            "recovery": binding["volume"],
            "recovery_audit": binding["audit"].split(":")[0],
        },
        "roots": {
            "prestage": ["/prestage_v1"],
            "compiled": ["/muat_v1"],
            "production": ["/"],
            "audit": ["/"],
            "recovery": ["/"],
            "recovery_audit": ["/"],
        },
        "count_order": ["claim", "reservation", "run", "outputs", "commitment"],
        "custody": {"production": [1, 1, 1, 1, 0], "recovery": [1, 1, 1, 1, 1]},
        "prestage_sha256": digest(suite / "prestage.sha256"),
        "compiled_sha256": digest(suite / "compiled.sha256"),
        "records_sha256": production["records_sha256"],
        "audit_sha256": production["referee_sha256"],
        "recovery_audit_sha256": canonical_sha256(recovery["referee"]),
        "commitment_sha256": expected,
        "commitment_file_sha256": canonical_sha256(commitment),
    }


def test_shared_archive_ledger() -> None:
    inventory = read(HERE / "volume_archival_inventory.json")
    studies = inventory["studies"]
    # This shared source list is a remote snapshot, not a scoring commitment.
    assert inventory["archive_ledger"] == {
        "volume": "muat-hf-private-vault-ledger-vol",
        "source_list": "/source_volumes.json",
        "source_list_sha256": "dd72c8a0aced05d740809d247dc54d3afe3c4eab8996bb450c28f746c04f92d4",
        "listed_sources": [
            studies["46"]["volumes"]["atlas"],
            studies["47"]["volumes"]["compiled"],
        ],
    }
