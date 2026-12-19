"""Verify local commitments and optionally compare read-only archive mounts."""

import gzip
import json
import os
from hashlib import sha256
from pathlib import Path

import pytest

from tooling.prescale_readiness._circuit_pins import ATOMIC, PLACEMENT, SHOOTOUT
from tooling.prescale_readiness._decoding_pins import (
    DECODING_STUDIES,
    HYPERNETWORK,
    PRODUCT_KEYS,
    WHOLE_MODEL,
)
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
    assert set(studies) == {str(n) for n in range(43, 51)}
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


@pytest.mark.parametrize(
    ("number", "path"), [("48", PRODUCT_KEYS), ("49", HYPERNETWORK)]
)
def test_decoding_custody(number: str, path: Path) -> None:
    row = read(HERE / "volume_archival_inventory.json")["studies"][number]
    folder = ROOT / path
    assert row["path"] == str(path)
    assert row["count_order"] == [
        "claim",
        "reservation",
        "run",
        "outputs",
        "commitment",
    ]
    assert row["roots"] == {key: ["/"] for key in row["volumes"]}
    pins = DECODING_STUDIES[path]
    assert (
        row["checksums_sha256"] == digest(folder / "SHA256SUMS") == pins["SHA256SUMS"]
    )
    assert (
        row["commitment_sha256"]
        == digest(folder / "heldout.json.gz")
        == pins["heldout.json.gz"]
    )
    assert (
        row["export_checksum_sha256"]
        == digest(folder / "heldout.sha256")
        == pins["heldout.sha256"]
    )
    with gzip.open(folder / "heldout.json.gz") as stream:
        receipt = json.load(stream)
    claim = {key: receipt[key] for key in ("binding", "execution", "referee")}
    audit = canonical_sha256(receipt["referee"])
    completed = [1] * 5
    if path == PRODUCT_KEYS:
        assert row["volumes"] == {
            "development": "muat-study48-ultra-circuit-engine-vol",
            "production": "muat-study48-stage2-prod-vol",
            "audit": "muat-study48-independent-audit",
            "transport": "muat-study48-stage2-transport-v2",
            "recovery": "muat-study48-stage2-recovery-vol",
            "recovery_audit": "muat-study48-independent-audit-v2",
        }
        assert row["custody"] == {"production": [1, 1, 1, 0, 0], "recovery": completed}
        assert (
            row["audit_sha256"]
            == "a2416e2de1c8f6c7cb7577dbc57215fbd667a0a42f57f0df5791c816c11ea709"
        )
        assert (
            row["production_claim_sha256"]
            == "123c5b0a5d6ce12f6302b43fd5d5db19d7182defcb504ca88cd7f4cfa4341004"
        )
        assert row["recovery_audit_sha256"] == audit
        assert row["recovery_claim_sha256"] == canonical_sha256(claim)
        assert row["development_manifest_sha256"] == digest(folder / "raw.sha256")
        commitment = dict(
            binding=claim["binding"],
            kind=receipt["kind"],
            sha256=pins["heldout.json.gz"],
        )
        assert row["commitment_file_sha256"] == canonical_sha256(commitment)
    else:
        assert row["volumes"] == {
            "development": "muat-study49-omnimodal-160k-hypernet-vol",
            "production": "muat-study49-stage2-prod-vol",
            "audit": "muat-study49-independent-audit",
        }
        assert row["custody"] == {"production": completed}
        assert row["development_manifest_sha256"] == digest(folder / "volume.sha256")
        assert row["audit_sha256"] == audit
        # These two records omit the line terminator used in the audit.
        for key, value in (
            ("production_claim_sha256", claim),
            ("commitment_file_sha256", dict(**claim, results=pins["heldout.json.gz"])),
        ):
            assert (
                row[key]
                == sha256(
                    json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest()
            )


def test_whole_model_confirmation_closed() -> None:
    row = read(HERE / "volume_archival_inventory.json")["studies"]["50"]
    folder = ROOT / WHOLE_MODEL
    volume = "muat-study51-from-scratch-truth-test-vol"
    assert row["path"] == str(WHOLE_MODEL)
    assert row["volumes"] == {"development": volume}
    assert row["roots"] == {"development": ["/", "/frozen", "/native1536/frozen"]}
    assert (
        row["checksums_sha256"]
        == digest(folder / "SHA256SUMS")
        == DECODING_STUDIES[WHOLE_MODEL]["SHA256SUMS"]
    )
    assert row["eligible"] is read(folder / "scoreboard.json")["eligible"] is False
    stage = read(folder / "splits_manifest.json")["stage2"]
    assert stage["enabled"] is False and row["stage2"] == "permanently closed"
    assert row["count_order"] == [
        "claims",
        "dispatches",
        "reads",
        "evaluations",
        "exports",
    ]
    assert row["custody"] == {"stage2": [0] * 5}
    assert stage["counts"] == dict.fromkeys(row["count_order"], 0)
    manifests = {}
    for name in ("volume.sha256", "trained_volume.sha256", "full_volume.sha256"):
        pin, location = (folder / name).read_text().split()
        source, relative = location.split(":/")
        assert source == volume
        manifests[relative] = pin
    assert row["manifests_sha256"] == manifests


@pytest.mark.skipif(
    "MUAT_ARCHIVE_ROOT" not in os.environ, reason="requires read-only archive mounts"
)
@pytest.mark.parametrize("number", ["48", "49", "50"])
def test_live_decoding_archive(number: str) -> None:
    root = Path(os.environ["MUAT_ARCHIVE_ROOT"])
    row = read(HERE / "volume_archival_inventory.json")["studies"][number]
    mounts = {key: root / name for key, name in row["volumes"].items()}
    for key, folder in mounts.items():
        assert all((folder / d.lstrip("/")).is_dir() for d in row["roots"][key])
    dev = mounts["development"]
    if number == "50":
        for name, expected in row["manifests_sha256"].items():
            assert digest(dev / name) == expected
        return
    assert digest(dev / "SHA256SUMS") == row["development_manifest_sha256"]
    for key, counts in row["custody"].items():
        run = mounts[key]
        audit = "recovery_audit" if key == "recovery" else "audit"
        assert digest(mounts[audit] / "referee.json") == row[audit + "_sha256"]
        assert digest(run / "claim.json") == row[key + "_claim_sha256"]
        claim = read(run / "claim.json")
        assert claim["referee"] == read(mounts[audit] / "referee.json")
        assert [
            int((run / f"{step}.json").is_file()) for step in row["count_order"]
        ] == counts
        if not counts[-1]:
            assert not (run / "heldout.json.gz").exists()
            continue
        assert digest(run / "commitment.json") == row["commitment_file_sha256"]
        assert digest(run / "heldout.json.gz") == row["commitment_sha256"]
        assert digest(run / "heldout.sha256") == row["export_checksum_sha256"]
        if key == "recovery":
            records = read(run / "outputs.json")["records"]
            assert len(records) == 18
            for directory in (
                run / "records",
                mounts["transport"] / claim["execution"],
            ):
                assert {p.name: digest(p) for p in directory.glob("*.json")} == records
