"""Replay saved comparison exports. Never import scoring workers or recovery code."""

from importlib import import_module
from pathlib import Path

from .replay import Record, canonical, check, digest, entries, read, study_imports

ATLAS = Path(
    "02_behavioral_fingerprinting/D_reproduced_medium_experiments/multimodal_rosetta_stone_and_relational_atlas"
)
CONES = Path(
    "03_behavioral_algebra/E_empirical_large_experiments/frontier_scale_deltas_and_cot_trajectory_cones"
)
HUB = Path(
    "03_behavioral_algebra/E_empirical_large_experiments/wild_hub_1k_stratified_ingestion_and_decontamination"
)
FLOW = Path(
    "04_weight_decoding/D_reproduced_medium_experiments/behavioral_flow_matching_and_tree_transport"
)
META = Path(
    "04_weight_decoding/D_reproduced_medium_experiments/functional_meta_kl_cross_species_compiler"
)
OBS = Path(
    "04_weight_decoding/D_reproduced_medium_experiments/second_order_obs_streaming_tree_compiler"
)
WIRE = Path(
    "04_weight_decoding/D_reproduced_medium_experiments/wire_conditioned_equivariant_search_decoder"
)
HELD_OUT = (WIRE, META, OBS, ATLAS, CONES, HUB, FLOW)
WILD_ATLAS = Path(
    "02_behavioral_fingerprinting/E_empirical_large_experiments/wild_hub_10k_atlas_and_isotropic_rosetta"
)
FUSED = Path(
    "04_weight_decoding/E_empirical_large_experiments/fused_gauss_seidel_obs_compiler_ablation_1b_3b"
)
VOCABULARY = Path(
    "04_weight_decoding/E_empirical_large_experiments/pareto_pilot_track_a_frozen_vocab_3b_8b_unmodified_harness"
)
BLUEPRINT = Path(
    "04_weight_decoding/E_empirical_large_experiments/pareto_pilot_track_b_superposition_custom_blueprint_unmodified_harness"
)
PILOTS = (WILD_ATLAS, FUSED, VOCABULARY, BLUEPRINT)
INVENTORIES = {
    WILD_ATLAS: "000fd33e5681c84bd345eceb8af7254f2237d7a21b02bc130cf552d24652e966",
    FUSED: "a561c5fd460b85a3124a7a3b87da66940c0f0e871a99970d50505d040f05617f",
    VOCABULARY: "50b8f90a956f4f0d770e8a68cdf39402424d95064c7fde39e050addaae818c51",
    BLUEPRINT: "ae0c50effcf63f36ded664f38328f9a0af1a321747e7ffb9c0e807955e0cf7bb",
    ATLAS: "791ed3b9621bb52c7e4427f0f8617f9c96b219e2093fbe0f17a32c7dcaf34645",
    CONES: "ffa35ba23c4f00621a532f6fb6269701773084185a18f90185f29d26ead9c779",
    HUB: "bcc926db24dcf8e3351553bfac73b272a9d2e6e5451f13bbe6340613fddaf79e",
    FLOW: "577e90101864925871486a296dc9b1a5f066f6412ced92328fcc83fcd070d8dc",
    META: "5ed908845466d342f73001e0b657f8935e993218ae1a55d4a6751894376dc551",
    OBS: "5caf48630056e96e764b9bc3a7222ca0fc2dc06e8f6d3821a52f38c9075a4ea8",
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
    if path == CONES:
        results /= "heldout_stage2"
    receipt = read(
        results / ("receipt.json" if path == CONES else "heldout_receipt.json")
    )
    summary = read(
        results / ("summary.json" if path == CONES else "heldout_summary.json")
    )
    with study_imports(folder):
        scorer = import_module("score_frozen")
        if path == CONES:
            scorer.replay(results, receipt["authorization"], scorer.verify())
        elif path == ATLAS:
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
        elif path == OBS:
            scorer.verify()
            vectors = results / "heldout_paired_vectors.json"
            reservation = receipt["reservation"]
            check(
                scorer.replay(vectors, reservation["human"]), reservation, "reservation"
            )
            check(read(vectors)["summary"], summary, "streaming decisions")
        elif path == HUB:
            data = read(results / "heldout_paired_vectors.json")
            scorer.replay(data, scorer.verify())
            for key in (
                "binding",
                "report",
                "screen",
                "donors",
                "n_reserved_measured",
                "n_infra_failures",
            ):
                check(data[key], summary[key], f"donor {key}")
        else:
            raise ValueError(f"Unknown comparison {path}")
    result: Record = {"inventory": INVENTORIES[path], "summary": summary}
    if path == FLOW:
        result["audit_sha256"] = {
            name: digest(results / name)
            for name in ("heldout_audit_supplement.json", "heldout_audit_supplement.md")
        }
    return result
