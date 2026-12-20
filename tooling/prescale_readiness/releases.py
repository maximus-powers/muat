"""Reconstruct the pre-promotion package roots without Git or installed wheels."""

import hashlib
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from .replay import TOOL, check, digest

FINGERPRINT = Path("02_behavioral_fingerprinting/behavioral-fingerprinting")
ALGEBRA = Path("03_behavioral_algebra/behavioral-algebra")
WEIGHTS = Path("04_weight_decoding/weight-decoding")
# The older studies hash entire source trees. Remove only known later additions.
# Studies that bind individual modules and configs verify those bytes in place.
_ALGEBRA_ADDITIONS = ("base_family_headroom",)
_WEIGHTS_ADDITIONS = (
    "adaptive_sweep_controller",
    "atomic_micro_expert_factorizer",
    "zero_sgd_routers",
    "circuit_of_experts",
    "resilient_stage2_custody",
)
RELEASES = {
    FINGERPRINT: (
        "0.6.0",
        "64da3308d068d588bacc43e4301d9616fb9e6945d749e7f10c6e5381502550ea",
        (
            "precision",
            "decontamination",
            "multimodal_rosetta_atlas",
            "chart_calibration",
            "isotropic_rosetta_whitening",
            "wild_10k_atlas_cartographer",
            "tikhonov_rosetta",
        ),
    ),
    ALGEBRA: (
        "0.4.0",
        "6126905d89e837b5f3100f2cc33ff2dd013d8f5806bbfddae04d27c237fef485",
        (
            "pareto",
            "atlas",
            "frontier_scale_cones",
            "wild_hub_ingestor",
            "exposure",
            "vertex_champion_and_mink_gate",
            *_ALGEBRA_ADDITIONS,
        ),
    ),
    WEIGHTS: (
        "0.8.0",
        "9bc7f49c434edb6a5af015a120bc6ee07bcc9fa616e02dc94f8dbc9e670ed9d8",
        (
            "observability",
            "procrustes",
            "shape_decoder",
            "repacking",
            "behavioral_flow_transport",
            "decoder_bakeoff_contract",
            "functional_meta_kl_compiler",
            "second_order_block_compiler",
            "wire_equivariant_decoder",
            "guarded_decoder",
            "gauss_seidel_multisweep_contract",
            "fused_gauss_seidel_obs_compiler",
            "superposition_custom_blueprint_compiler",
            "unmodified_harness_track_a_compiler",
            "realistic_harness_contract",
            "detached_modal_runner",
            *_WEIGHTS_ADDITIONS,
        ),
    ),
}
LIBRARIES = {
    "behavioral_fingerprinting": FINGERPRINT,
    "behavioral_algebra": ALGEBRA,
    "weight_decoding": WEIGHTS,
    "weight_editing": WEIGHTS,
}


# Only these module triples (source, config, test) postdate the shared
# 1.0.0 inventory. Reconstruct the initializer byte for byte before hashing.
_DECODING_EXPORTS = {
    "from_scratch_model_printer": (
        "RoPEOptimalTransportSynthesizer",
        "ClosedLoopFromScratchModelPrinter",
        "AntiCopyLineageAuditor",
    ),
    "ultra_circuit_kernels": (
        "product_key_null_sink_route",
        "compacted_ultra_circuit_swiglu",
        "naive_gather_scatter_peer_swiglu",
        "subkey_momentum_bus_step",
    ),
    "omnimodal_hypernetwork": (
        "StreamingProbeSketchAccumulator",
        "DomainScopedCleanDonorRouter",
        "OmniModalUniversalHypernetwork",
        "AtomProvenance",
        "count_gradient_active_parameters",
    ),
    "vllm_ultra_circuit_plugin": (
        "UltraCircuitArchitectureSpec",
        "UltraCircuitLayer",
        "validate_vllm_retention_witness",
    ),
}

_SYNTHESIS_EXPORTS = {
    "orthogonal_gauge_recovery": (
        "EquivariantRiemannianGaugeState",
        "RectangularProcrustesAudit",
        "TransportedOperatorAudit",
        "polar_orthogonal_factor",
        "generalized_shared_vocab_procrustes",
        "recover_tied_endpoint_polar_gauge",
        "backward_boundary_zipper_gauges",
        "riemannian_scalar_rms_step",
        "audit_rectangular_procrustes",
        "compare_transported_operator",
    ),
    "progressive_block_boosting": (
        "ResidualBoostResult",
        "solve_covariance_weighted_cholesky_ridge",
        "match_and_fuse_swiglu_neurons",
        "boost_residual_sublayer_closed_loop",
        "project_rope_frequencies_orthogonal",
    ),
    "disjoint_circuit_council": (
        "DisjointCouncilSpec",
        "PackedDisjointLayer",
        "extract_orthogonal_innovation_bases",
        "pack_disjoint_gqa_and_swiglu_slots",
        "calibrate_dagger_linear_readout",
    ),
    "nonlinear_silu_seams": (
        "NonlinearSiluSeamResult",
        "fit_linear_procrustes_seam",
        "fit_nonlinear_silu_seam",
        "synthesize_bigram_rope_shift_heads",
        "synthesize_bigram_rope_copy_head",
    ),
    "fisher_rvq_circuit_coder": (
        "VQMatrixReceipt",
        "VQBitrateSummary",
        "FRVQP001ArchiveReceipt",
        "skew_orthogonal_decouple",
        "permute_half_split_rope_pairs",
        "invert_half_split_rope_pairs",
        "encode_fisher_rvq_bitstream",
        "decode_fisher_rvq_bitstream",
        "quantize_fisher_residual_pvq",
        "summarize_vq_receipts",
        "pack_frvqp001_archive",
        "unpack_frvqp001_archive",
    ),
    "ssm_to_transformer_compiler": (
        "LayerDeltaDecomposition",
        "RotaryAttentionKernel",
        "BayesianProjectionFit",
        "RectangularSpectrumDiagnostic",
        "PhasePreservingKLCalibrationResult",
        "decompose_ssm_layer_deltas",
        "fit_long_horizon_rope_fourier_bias",
        "extract_selective_ssm_qk_svd",
        "synthesize_ssm_rotary_attention_kernels",
        "fit_covariance_bayesian_projection",
        "diagnose_rectangular_singular_spectrum",
        "calibrate_phase_preserving_soft_teacher_kl",
    ),
    "basisbank_hypernetwork": (
        "BasisBankConfig",
        "TomographicLexicalInitResult",
        "BasisBankEmissionParityReport",
        "FactorizedLexicalBasisBank",
        "SpectralRoleTemplateBank",
        "BasisBankHypernetwork",
        "fit_tomographic_lexical_svd",
        "apply_zero_dc_wire_tomographic_lexical_init",
        "evaluate_emitted_llama_state_dict_logits",
        "verify_basisbank_emission_parity",
    ),
}


def synthesis_source_additions() -> set[Path]:
    return {
        WEIGHTS / "src/weight_decoding" / f"{name}.py" for name in _SYNTHESIS_EXPORTS
    }


def decoding_source_additions() -> set[Path]:
    return {
        WEIGHTS / "src/weight_decoding" / f"{name}.py"
        for name in (*_DECODING_EXPORTS, *_SYNTHESIS_EXPORTS)
    }


def _strip_export_blocks(
    data: bytes,
    exports_map: dict[str, tuple[str, ...]],
    from_version: bytes,
    to_version: bytes,
    label: str,
) -> bytes:
    for module, names in exports_map.items():
        imports = (
            f"    from .{module} import (\n"
            + "".join(f"        {name},\n" for name in names)
            + "    )\n"
        )
        exports = "".join(f'    "{name}",\n' for name in names)
        for block in (imports, exports):
            check(data.count(block.encode()), 1, label)
            data = data.replace(block.encode(), b"")
    check(data.count(from_version), 1, label)
    return data.replace(from_version, to_version)


def previous_decoding_initializer(path: Path) -> bytes:
    return _strip_export_blocks(
        path.read_bytes(),
        _SYNTHESIS_EXPORTS,
        b'__version__ = "1.2.0"',
        b'__version__ = "1.1.0"',
        str(path),
    )


def decoding_initializer(path: Path) -> bytes:
    return _strip_export_blocks(
        previous_decoding_initializer(path),
        _DECODING_EXPORTS,
        b'__version__ = "1.1.0"',
        b'__version__ = "1.0.0"',
        str(path),
    )


def _remove_decoding_additions(output: Path) -> None:
    if output.name == WEIGHTS.name:
        for module in (*_DECODING_EXPORTS, *_SYNTHESIS_EXPORTS):
            (output / "src/weight_decoding" / f"{module}.py").unlink()
            _remove_companions(output, module)


# Full inventories at the circuit studies' freeze, before the three new APIs.
_CIRCUIT_RELEASES = {
    FINGERPRINT: (
        "0.9.1",
        "omnimodal_bridge_panel",
        "OmniModalProbeTuple OmniModalBridgePanel CheckpointLineage LineageDisjointSplitBuilder SuiteEvidence SuperpositionSpectrum FifteenSuiteCleanEligibilityMatrix".split(),
        "35e4a1f35a83ce63af1ee3aae270186513e2591456018f215da943ba4be3578b",
    ),
    ALGEBRA: (
        "0.8.0",
        "universal_omni_latent_atlas",
        "BridgeAnchorObservation UniversalOmniLatentAtlas".split(),
        "2928bf683ce07929002bcf75831f4139c09445c611de279f9eaeeb654cda7615",
    ),
    WEIGHTS: (
        "1.0.0rc4",
        "omnimodal_donor_bridge",
        "DonorResponse CircuitFit RetentionPanel HarvestedMixture OmniModalAtlasDonorHarvester".split(),
        "f2e0cc5787f34de6c58bf85bd864bd2063d2a5a5f1e051f0f09d8eeb2f18fbf4",
    ),
}


_SWEEP_SNAPSHOTS = (
    (
        "src/weight_decoding/adaptive_sweep_controller.py",
        "322d976f8c57eb430941c7043c2f7ff1ed110585011e468b6c2ff8f2fd18329c",
    ),
    (
        "tests/test_adaptive_sweep_controller.py",
        "ed13b8a10b882f3050d0888e6041adc29a3d1939ac33608821198789afc249cc",
    ),
    (
        "configs/adaptive_sweep_controller.json",
        "c52f61cee26284b7cf3eefad3570dc6fc50ea58fc9e078f9d68ea4169eee3954",
    ),
)


def _circuit_initializer(path: Path) -> bytes:
    """Undo only the declared public imports, exports and version change."""
    package = LIBRARIES[path.parent.name]
    version, module, names, _ = _CIRCUIT_RELEASES[package]
    indent = "    " if package == WEIGHTS else ""
    imports = (
        f"{indent}from .{module} import (\n"
        + "".join(f"{indent}    {name},\n" for name in names)
        + f"{indent})\n"
    )
    exports = "".join(f'    "{name}",\n' for name in names)
    data = decoding_initializer(path) if package == WEIGHTS else path.read_bytes()
    for old, new in (
        (imports, ""),
        (exports, ""),
        ('__version__ = "1.0.0"', f'__version__ = "{version}"'),
    ):
        check(data.count(old.encode()), 1, str(path))
        data = data.replace(old.encode(), new.encode())
    return data


# These initializers were part of the source inventories before promotion.
# Reverse only the version declaration and authenticate every other byte.
_VERSIONS = {
    FINGERPRINT: ('__version__ = "0.9.1"\n\n', ""),
    ALGEBRA: ('__version__ = "0.8.0"', '__version__ = "0.3.0"'),
    WEIGHTS: ('__version__ = "1.0.0rc4"', '__version__ = "0.7.0"'),
}


# Historical scorers authenticate these files individually. Keep the original
# bytes outside import paths and restore them only in the temporary replay tree.
_BOUND_FILES = (
    (
        FINGERPRINT,
        "0.8.0",
        "src/behavioral_fingerprinting/decontamination.py",
        "a7da8aa12f95f155c34226d4de297d284ceca8fae350cfd0d0f7065df2e9c17d",
    ),
    (
        WEIGHTS,
        "1.0.0rc1",
        "src/weight_decoding/decoder_bakeoff_contract.py",
        "fb84351f120aff79e225ce649abe430d6de432af51464561e5d717dd4f9979dd",
    ),
    (
        WEIGHTS,
        "1.0.0rc1",
        "configs/decontamination_certificate.json",
        "c8a23005c629d7885d92c8173910919efeb70a0f4cd86d018a366c22ee9ea00c",
    ),
)


def frozen_initializer(path: Path) -> bytes:
    package = LIBRARIES[path.parent.name]
    current, original = _VERSIONS[package]
    data = _circuit_initializer(path)
    check(data.count(current.encode()), 1, str(path))
    return data.replace(current.encode(), original.encode())


@contextmanager
def release_tree(root: Path, *, studies: tuple[Path, ...] = ()) -> Iterator[Path]:
    """Restore full historical packages or the file-level bindings of later studies."""
    ignore = shutil.ignore_patterns(
        "__pycache__",
        "*.pyc",
        "*.egg-info",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
    )
    with TemporaryDirectory() as tmp:
        dest = Path(tmp)
        for package, (version, pin, additions) in RELEASES.items():
            output = dest / package / "src"
            shutil.copytree(root / package / "src", output, ignore=ignore)
            library = output / package.name.replace("-", "_")
            init = library / "__init__.py"
            init.write_bytes(frozen_initializer(init))
            module = _CIRCUIT_RELEASES[package][1]
            (library / f"{module}.py").unlink(missing_ok=True)
            if studies:
                shutil.copytree(root / package / "configs", dest / package / "configs")
                shutil.copytree(
                    root / package / "tests", dest / package / "tests", ignore=ignore
                )
                _remove_decoding_additions(dest / package)
                _remove_companions(dest / package, module)
                _restore_previous_files(root, dest, package)
                continue
            _remove_decoding_additions(dest / package)
            meta = (
                root
                / TOOL
                / "fixtures"
                / f"{package.name}-{version}"
                / "pyproject.toml"
            )
            check(digest(meta), pin, str(meta))
            if package == WEIGHTS:
                (library / "py.typed").unlink(missing_ok=True)
            for name in additions:
                (library / f"{name}.py").unlink(missing_ok=True)
            shutil.copyfile(meta, dest / package / meta.name)
        if studies:
            for package, version, relative, pin in _BOUND_FILES:
                fixture = (
                    root
                    / TOOL
                    / "fixtures"
                    / f"{package.name}-{version}"
                    / (Path(relative).name + ".txt")
                )
                check(digest(fixture), pin, str(fixture))
                shutil.copyfile(fixture, dest / package / relative)
        for study in studies:
            shutil.copytree(root / study, dest / study, ignore=ignore)
        yield dest


# Both replay paths need the original streamer and its tests.
_ALGEBRA_SNAPSHOTS = (
    (
        "src/behavioral_algebra/frontier_scale_cones.py",
        "cb3dca102661a95fac50183c523ce90bec1ab6707b7d69969fd4ab18bf25327f",
    ),
    (
        "tests/test_frontier_scale_cones.py",
        "b3403d8fdcd4884eaead9b78fc832035b55936e8f57d4fe0b4d387a846c74054",
    ),
)


# Hash the complete package inventory, including tests and metadata.
_PREVIOUS = {
    ALGEBRA: (
        "0.7.1",
        _ALGEBRA_ADDITIONS,
        "d0aaaf3c8a01106db77b55a7cbad6a8f24f2e3338f539f082e760e93c39ed57e",
    ),
    WEIGHTS: (
        "1.0.0rc3",
        _WEIGHTS_ADDITIONS,
        "2bd20d6bd1f2ab5071c173f4faadcedc2daef608839bd635cd4510c642e2d472",
    ),
}


def _remove_companions(output: Path, name: str) -> None:
    (output / "tests" / f"test_{name}.py").unlink(missing_ok=True)
    (output / "configs" / f"{name}.json").unlink(missing_ok=True)


def _restore_previous_files(root: Path, dest: Path, package: Path) -> None:
    if package not in _PREVIOUS:
        return
    output = dest / package
    library = output / "src" / package.name.replace("-", "_")
    version, additions, _ = _PREVIOUS[package]
    for name in additions:
        (library / f"{name}.py").unlink(missing_ok=True)
        _remove_companions(output, name)
    if package == WEIGHTS:
        (library / "py.typed").unlink(missing_ok=True)
    if package == ALGEBRA:
        fixture = root / TOOL / "fixtures" / f"{package.name}-{version}"
        for relative, pin in _ALGEBRA_SNAPSHOTS:
            source = fixture / (Path(relative).name + ".txt")
            check(digest(source), pin, str(source))
            shutil.copyfile(source, output / relative)


def _verify_inventory(
    root: Path, dest: Path, package: Path, version: str, pin: str
) -> None:
    output = dest / package
    log = output / "CHANGELOG.md"
    start = log.read_bytes().index(f"## {version}\n".encode())
    # Historical inventories include four links to reports that no longer exist.
    # Restore only their original targets inside the temporary package copy.
    body = log.read_bytes()[start:]
    for study, target in (
        ("wild_hub_10k_atlas_and_isotropic_rosetta", "results/open.json"),
        (
            "pareto_pilot_track_a_frozen_vocab_3b_8b_unmodified_harness",
            "results/development_runs.json",
        ),
        ("fused_gauss_seidel_obs_compiler_ablation_1b_3b", "RESULTS.md"),
        (
            "trust_region_repacking_and_superposition_net2wider_1b_3b",
            "results/heldout_receipt.json",
        ),
    ):
        body = body.replace(
            f"{study}/{target})".encode(),
            f"{study}/results/heldout_report.md)".encode(),
        )
    log.write_bytes(b"# Changelog\n\n" + body)
    fixture = root / TOOL / "fixtures" / f"{package.name}-{version}"
    shutil.copyfile(fixture / "pyproject.toml", output / "pyproject.toml")
    inventory = hashlib.sha256()
    for rel in sorted(
        str(p.relative_to(output)) for p in output.rglob("*") if p.is_file()
    ):
        inventory.update(f"{digest(output / rel)}  {rel}\n".encode())
    check(inventory.hexdigest(), pin, str(package))


@contextmanager
def circuit_release_tree(root: Path) -> Iterator[Path]:
    """Authenticate all three complete packages used by the circuit studies."""
    ignore = shutil.ignore_patterns(
        "__pycache__", "*.pyc", "*.egg-info", ".*", "build", "dist"
    )
    with TemporaryDirectory() as tmp:
        dest = Path(tmp)
        for package, (version, module, _, pin) in _CIRCUIT_RELEASES.items():
            output = dest / package
            shutil.copytree(root / package, output, ignore=ignore)
            library = output / "src" / package.name.replace("-", "_")
            init = library / "__init__.py"
            init.write_bytes(_circuit_initializer(init))
            (library / f"{module}.py").unlink(missing_ok=True)
            _remove_decoding_additions(output)
            _remove_companions(output, module)
            if package == WEIGHTS:
                fixture = root / TOOL / "fixtures" / f"{package.name}-{version}"
                for relative, expected in _SWEEP_SNAPSHOTS:
                    saved = fixture / (Path(relative).name + ".txt")
                    check(digest(saved), expected, str(saved))
                    shutil.copyfile(saved, output / relative)
            _verify_inventory(root, dest, package, version, pin)
        yield dest


@contextmanager
def previous_release_tree(root: Path) -> Iterator[Path]:
    """Rewind algebra and decoding one more release for the earlier exports."""
    with circuit_release_tree(root) as dest:
        for package, (version, _, pin) in _PREVIOUS.items():
            _restore_previous_files(root, dest, package)
            init = (
                dest / package / "src" / package.name.replace("-", "_") / "__init__.py"
            )
            current = _VERSIONS[package][0].encode()
            check(init.read_bytes().count(current), 1, str(init))
            init.write_bytes(
                init.read_bytes().replace(
                    current, f'__version__ = "{version}"'.encode()
                )
            )
            _verify_inventory(root, dest, package, version, pin)
        yield dest
