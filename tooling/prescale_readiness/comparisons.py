"""Replay saved comparison exports. Never import scoring workers or recovery code."""

import json
from hashlib import sha256
from importlib import import_module
from pathlib import Path

from ._export_pins import EXPORTS
from .replay import Record, canonical, check, digest, entries, read, study_imports

ATLAS = Path(
    "02_behavioral_fingerprinting/D_reproduced_medium_experiments/multimodal_rosetta_stone_and_relational_atlas"
)
FLOW = Path(
    "04_weight_decoding/D_reproduced_medium_experiments/behavioral_flow_matching_and_tree_transport"
)
META = Path(
    "04_weight_decoding/D_reproduced_medium_experiments/functional_meta_kl_cross_species_compiler"
)
WIRE = Path(
    "04_weight_decoding/D_reproduced_medium_experiments/wire_conditioned_equivariant_search_decoder"
)
HELD_OUT = (WIRE, META, ATLAS, FLOW)
INVENTORIES = {
    **{path: pin.inventory for path, pin in EXPORTS.items()},
    ATLAS: "791ed3b9621bb52c7e4427f0f8617f9c96b219e2093fbe0f17a32c7dcaf34645",
    FLOW: "577e90101864925871486a296dc9b1a5f066f6412ced92328fcc83fcd070d8dc",
    META: "5ed908845466d342f73001e0b657f8935e993218ae1a55d4a6751894376dc551",
    WIRE: "2425dda9001082a64babaadac103c3cd489717cc9af7dab896f4d071a64dee4f",
}


def authenticate(root: Path, path: Path) -> Path:
    """Bind the source, manifests, receipts and outputs before loading local code."""
    folder = root / path
    files = {
        p.relative_to(folder).as_posix(): digest(p)
        for p in folder.rglob("*")
        if p.is_file()
        and (
            p.suffix in {".py", ".md", ".json", ".ini", ".toml"}
            or p.name.startswith("SHA256SUMS")
        )
        and not any(
            part.startswith(".") or part == "__pycache__"
            for part in p.relative_to(folder).parts
        )
    }
    check(canonical(files), INVENTORIES[path], path.name)
    return folder


def verify_flow(folder: Path, record: Record) -> str:
    """Connect the saved export to the original freeze and separate recovery."""
    recovery = folder / "stage2_recovery"
    for pin, name in entries(recovery / "SHA256SUMS_RECOVERY"):
        check(digest(folder / name), pin, name)
    ledger = read(recovery / "attempt1_abort_ledger.json")
    check(ledger["attempt1"]["read_only_export"]["outputs"], 0, "flow exports")
    check(
        ledger["recovery"]["fresh_human_approval_required"], True, "recovery approval"
    )
    check(ledger["recovery"]["retries"], 0, "recovery retries")
    results = folder / "results"
    check(
        digest(results / "dev_freeze_manifest.json"),
        ledger["dev_freeze_manifest_sha256"],
        "flow freeze",
    )
    claim = record["recovery"]
    check(
        claim["binding"], digest(recovery / "recovery_binding.json"), "recovery binding"
    )
    check(
        claim["attempt1_record_sha256"],
        ledger["attempt1"]["claim_and_lock_sha256"],
        "original claim",
    )
    check(claim["input"], record["input"], "recovery input")
    check(record["report_sha256"], digest(results / "heldout_report.md"), "flow report")
    return str(ledger["scorer_binding_sha256"])


def held_out(root: Path, path: Path) -> Record:
    folder = authenticate(root, path)
    results = folder / "results"
    receipt = read(results / "heldout_receipt.json")
    summary = read(results / "heldout_summary.json")
    with study_imports(folder):
        scorer = import_module("score_frozen")
        if path == ATLAS:
            scorer.verify()
            scorer.replay(
                {name: (results / name).read_bytes() for name in scorer.FILES},
                receipt["human_authorization"],
            )
        elif path == WIRE:
            scorer.replay(results, receipt["authorization"])
        elif path == FLOW:
            pin = verify_flow(folder, receipt["record"])
            scorer.verify(pin)
            scorer.replay(results, pin)
        elif path == META:
            scorer.verify(receipt["binding"])
            scorer.replay(results, receipt["binding"], receipt["authorization"])
        else:
            raise ValueError(f"Unknown comparison {path}")
    result: Record = {"inventory": INVENTORIES[path], "summary": summary}
    if path == FLOW:
        result["audit_sha256"] = {
            name: digest(results / name)
            for name in ("heldout_audit_supplement.json", "heldout_audit_supplement.md")
        }
    return result


def _commitment(value: Record) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256((raw + "\n").encode()).hexdigest()


def verify_vocabulary_recovery(folder: Path, measurements: Record) -> Record:
    """Link the recovered measurements to the original reservation and worker calls."""
    recovery = folder / "stage2_recovery"
    for pin, name in entries(recovery / "SHA256SUMS_RECOVERY"):
        check(digest(folder / name), pin, name)
    binding = recovery / "recovery_binding.json"
    bound = read(binding)
    ledger = read(recovery / "incident_ledger.json")
    study = {
        name: digest(folder / name)
        for name in ("dev_freeze_manifest.json", "scorer_binding.json")
    }
    check(bound["study"], study, "recovery freeze")
    check(ledger["study"], study, "incident freeze")
    for name, pin in bound["files"].items():
        check(digest(recovery / name), pin, name)

    results = folder / "results/stage2"
    claim = read(results / "claim.json")
    check(claim, ledger["claim"], "original claim")
    check(claim["binding_sha256"], study["scorer_binding.json"], "original binding")
    for name in ("claim.json", "lock.json"):
        check(digest(results / name), ledger["state_sha256"][name], name)
    claim_pin = digest(results / "claim.json")
    check(measurements["claim_sha256"], claim_pin, "measurement claim")
    prior = ledger["recovery_v1"]
    check(prior["claim"]["original_claim_sha256"], claim_pin, "prior claim")
    check(prior["outputs"], [], "prior outputs")
    check(prior["retries"], 0, "prior retries")

    manifest = read(recovery / "worker_transfer_manifest.json")
    workers = manifest["workers"]
    calls = measurements["calls"]
    expected = {
        (arm, group): call
        for arm, groups in calls.items()
        for group, call in groups.items()
    }
    check(len(workers), 104, "worker count")
    check(ledger["workers_succeeded"], len(workers), "successful workers")
    check(ledger["workers_failed"], 0, "failed workers")
    transfers = {}
    tickets: Record = {}
    for row in workers:
        arm, group = row["arm"], row["group"]
        check(row["call_id"], expected.pop((arm, group)), "worker call")
        check(row["status"], "SUCCESS", "worker status")
        check(row["configured_retries"], 0, "worker retries")
        check(row["return_sha256"], row["spool_sha256"], "worker transfer")
        transfers[row["call_id"]] = row["return_sha256"]
        tickets.setdefault(arm, {})[group] = row["ticket_sha256"]
    check(expected, {}, "missing calls")
    check(len(transfers), len(workers), "unique calls")
    check(_commitment(transfers), manifest["call_to_transfer_sha256"], "transfer map")
    execution = {
        "claim_sha256": claim_pin,
        "checkpoints": measurements["checkpoints"],
        "inputs": ledger["input_sha256"],
        "tickets": tickets,
    }
    check(_commitment(execution), ledger["state_sha256"]["execution.json"], "execution")
    return {
        "binding_sha256": digest(binding),
        "claim_sha256": claim_pin,
        "worker_transfers": len(transfers),
        "call_to_transfer_sha256": manifest["call_to_transfer_sha256"],
    }
