"""Modal Lean 4.16.0 Verifier for Separate Namespaced `lean_extensions/` Package.

Compiles `lean_extensions/MuatExtensions/{Spec,Proofs,AddonSpec,AddonProofs}.lean`
using the cached `/opt/muat_lean_base` Mathlib v4.16.0 environment, runs a fresh
generated kernel type-binding + `#print axioms` audit asserting 0 `sorryAx` and
only standard axioms `{propext, Classical.choice, Quot.sound}`, and verifies
that `Spec.lean` remains byte-identical to Astra's blind-reviewed SHA-256 while
the frozen M1-M5 `spec_lock.json` cone remains 100% untouched.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path("/home/agent/projects/muat")
MILESTONES_DIR = REPO_ROOT / "milestones"
EXT_DIR = REPO_ROOT / "lean_extensions"

EXPECTED_CORE_EXT_SPEC_SHA256 = (
    "3389073b5c3f34da84085635faf8bbc39f44664ca4ddd101f307cca4858c70c2"
)
EXPECTED_ADDON_SPEC_SHA256 = (
    "88a7b9da9d9cda7102b318178657ed5620dbc780d433d622d3913dbd67bd51d7"
)
EXPECTED_WAVE2_SPEC_SHA256 = (
    "e88693b0304c53065afa258075007a6ab83452dbaaa3b18957d055dc06d7d38c"
)
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}

EXPECTED_BINDINGS: list[tuple[str, str, str]] = [
    (
        "Muat.Extensions.SingletonEnergyAndDiagSkipRankStmt",
        "Muat.Extensions.singleton_energy_and_diag_skip_rank",
        "core_ext_1",
    ),
    (
        "Muat.Extensions.WorldSignIndependentInteractionFloorStmt",
        "Muat.Extensions.world_sign_independent_interaction_floor",
        "core_ext_2",
    ),
    (
        "Muat.Extensions.DisjointPromptBlockAffineRankStmt",
        "Muat.Extensions.disjoint_prompt_block_affine_rank",
        "core_ext_3",
    ),
    (
        "Muat.Extensions.RareMotifSamplingAndAbstentionStmt",
        "Muat.Extensions.rare_motif_sampling_and_abstention",
        "core_ext_4",
    ),
    (
        "Muat.Extensions.GramRightIsometryAndRescalingScopeStmt",
        "Muat.Extensions.gram_right_isometry_and_rescaling_scope",
        "core_ext_5",
    ),
    (
        "Muat.Extensions.FiniteWithReplacementNoHitProbStmt",
        "Muat.Extensions.finite_with_replacement_no_hit_prob",
        "addon_ext_6",
    ),
    (
        "Muat.Extensions.MidpointInteractionFloorSharpnessStmt",
        "Muat.Extensions.midpoint_interaction_floor_sharpness",
        "addon_ext_7",
    ),
    (
        "Muat.Extensions.TiedOrbitEquivariantSelectorAllOrNoneStmt",
        "Muat.Extensions.tied_orbit_equivariant_selector_all_or_none",
        "addon_ext_8",
    ),
    (
        "Muat.Extensions.OneForwardQuerySingletonCollisionStmt",
        "Muat.Extensions.one_forward_query_singleton_collision",
        "addon_ext_9",
    ),
    (
        "Muat.Extensions.MixedCubicAdaptiveStressAndConditioningStmt",
        "Muat.Extensions.mixed_cubic_adaptive_stress_and_conditioning",
        "wave2_ext_10",
    ),
    (
        "Muat.Extensions.SelectiveAbstentionTotalVariationBoundStmt",
        "Muat.Extensions.selective_abstention_total_variation_bound",
        "wave2_ext_11",
    ),
    (
        "Muat.Extensions.TwoProbeArbitraryVsOneProbeUnitSingletonInversionStmt",
        "Muat.Extensions.two_probe_arbitrary_vs_one_probe_unit_singleton_inversion",
        "wave2_ext_12",
    ),
    (
        "Muat.Extensions.ShrinkagePoolingAndConditionalSimplexRescalingStmt",
        "Muat.Extensions.shrinkage_pooling_and_conditional_simplex_rescaling",
        "wave2_ext_13",
    ),
    (
        "Muat.Extensions.SourceAnchoredDeltaVsSignatureSynthesisFiberStmt",
        "Muat.Extensions.source_anchored_delta_vs_signature_synthesis_fiber",
        "wave2_ext_14",
    ),
    (
        "Muat.Extensions.CenteredLogRatioIdentityAndTailAmplificationStmt",
        "Muat.Extensions.centered_log_ratio_identity_and_tail_amplification",
        "wave2_ext_15",
    ),
    (
        "Muat.Extensions.BalancedReLUGaugeInvarianceVsRawWeightFragilityStmt",
        "Muat.Extensions.balanced_relu_gauge_invariance_vs_raw_weight_fragility",
        "wave2_ext_16",
    ),
    (
        "Muat.Extensions.PassiveCleanGramIsometricHydraBlindnessStmt",
        "Muat.Extensions.passive_clean_gram_isometric_hydra_blindness",
        "wave2_ext_17",
    ),
    (
        "Muat.Extensions.ExpectedMulticlassBrierDecompositionStmt",
        "Muat.Extensions.expected_multiclass_brier_decomposition",
        "wave2_ext_18",
    ),
]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "git", "ca-certificates", "zstd", "xz-utils")
    .run_commands(
        "curl https://raw.githubusercontent.com/leanprover/elan/master/"
        "elan-init.sh -sSf | sh -s -- -y --default-toolchain "
        "leanprover/lean4:v4.16.0",
        "/root/.elan/bin/elan toolchain install leanprover/lean4:v4.16.0",
    )
    .env(
        {
            "PATH": (
                "/root/.elan/bin:/usr/local/sbin:/usr/local/bin:"
                "/usr/sbin:/usr/bin:/sbin:/bin"
            )
        }
    )
    .add_local_file(
        str(MILESTONES_DIR / "lakefile.toml"),
        remote_path="/opt/muat_lean_base/lakefile.toml",
        copy=True,
    )
    .add_local_file(
        str(MILESTONES_DIR / "lean-toolchain"),
        remote_path="/opt/muat_lean_base/lean-toolchain",
        copy=True,
    )
    .add_local_file(
        str(MILESTONES_DIR / "lake-manifest.json"),
        remote_path="/opt/muat_lean_base/lake-manifest.json",
        copy=True,
    )
    .run_commands(
        "mkdir -p /opt/muat_lean_base/01_probe_tomography/lean "
        "/opt/muat_lean_base/02_symmetry_collapse/lean "
        "/opt/muat_lean_base/03_additive_superposition/lean "
        "/opt/muat_lean_base/04_compute_leverage/lean "
        "/opt/muat_lean_base/05_muat_synthesis/lean",
        "cd /opt/muat_lean_base && lake exe cache get",
    )
    .add_local_dir(
        str(EXT_DIR),
        remote_path="/src/lean_extensions",
        ignore=["**/__pycache__", "**/*.pyc"],
    )
)

app = modal.App("muat-lean-extensions-verifier", image=image)


def _audit_bare_spec_text(spec_txt: str, label: str) -> list[str]:
    if "--" in spec_txt or "/-" in spec_txt:
        raise RuntimeError(f"Comments forbidden in bare blind-review {label}!")
    if re.search(r"\bsorry\b|\badmit\b|\baxiom\b|\bnative_decide\b", spec_txt):
        raise RuntimeError(f"Forbidden token in {label}!")
    if re.search(r"^\s*import\s+Mathlib\s*$", spec_txt, flags=re.MULTILINE):
        raise RuntimeError(f"Monolithic import Mathlib forbidden in {label}!")
    if re.search(r":\s*True\b", spec_txt):
        raise RuntimeError(f"Tautological ': True' forbidden in {label}!")
    return re.findall(
        r"^\s*abbrev\s+([A-Za-z0-9_]+Stmt)\s*:\s*Prop\b",
        spec_txt,
        flags=re.MULTILINE,
    )


def _audit_proof_text(proof_txt: str, label: str) -> None:
    if re.search(r"\bsorry\b|\badmit\b|\baxiom\b|\bnative_decide\b", proof_txt):
        raise RuntimeError(f"Forbidden token in {label}!")
    if re.search(r"^\s*import\s+Mathlib\s*$", proof_txt, flags=re.MULTILINE):
        raise RuntimeError(f"Monolithic import Mathlib forbidden in {label}!")


@app.function(cpu=4.0, memory=8192, timeout=600)
def verify_extension_spec_and_proofs() -> dict[str, Any]:
    spec_p = Path("/src/lean_extensions/MuatExtensions/Spec.lean")
    proofs_p = Path("/src/lean_extensions/MuatExtensions/Proofs.lean")
    addon_spec_p = Path("/src/lean_extensions/MuatExtensions/AddonSpec.lean")
    addon_proofs_p = Path("/src/lean_extensions/MuatExtensions/AddonProofs.lean")
    w2_spec_p = Path("/src/lean_extensions/MuatExtensions/FrameworkWave2Spec.lean")
    w2_proofs_p = Path("/src/lean_extensions/MuatExtensions/FrameworkWave2Proofs.lean")

    raw_spec = spec_p.read_bytes()
    spec_sha256 = hashlib.sha256(raw_spec).hexdigest()
    if spec_sha256 != EXPECTED_CORE_EXT_SPEC_SHA256:
        raise RuntimeError(
            f"Spec.lean SHA-256 {spec_sha256} != Astra-reviewed "
            f"{EXPECTED_CORE_EXT_SPEC_SHA256}!"
        )
    stmts_core = _audit_bare_spec_text(raw_spec.decode("utf-8"), "Spec.lean")

    raw_addon_spec = addon_spec_p.read_bytes()
    addon_spec_sha256 = hashlib.sha256(raw_addon_spec).hexdigest()
    if addon_spec_sha256 != EXPECTED_ADDON_SPEC_SHA256:
        raise RuntimeError(
            f"AddonSpec.lean SHA-256 {addon_spec_sha256} != Astra-approved "
            f"{EXPECTED_ADDON_SPEC_SHA256}!"
        )
    stmts_addon = _audit_bare_spec_text(
        raw_addon_spec.decode("utf-8"), "AddonSpec.lean"
    )

    raw_w2_spec = w2_spec_p.read_bytes()
    w2_spec_sha256 = hashlib.sha256(raw_w2_spec).hexdigest()
    if w2_spec_sha256 != EXPECTED_WAVE2_SPEC_SHA256:
        raise RuntimeError(
            f"FrameworkWave2Spec.lean SHA-256 {w2_spec_sha256} != bare-pinned "
            f"{EXPECTED_WAVE2_SPEC_SHA256}!"
        )
    stmts_w2 = _audit_bare_spec_text(
        raw_w2_spec.decode("utf-8"), "FrameworkWave2Spec.lean"
    )

    raw_proofs = proofs_p.read_bytes()
    proofs_sha256 = hashlib.sha256(raw_proofs).hexdigest()
    _audit_proof_text(raw_proofs.decode("utf-8"), "Proofs.lean")

    raw_addon_proofs = addon_proofs_p.read_bytes()
    addon_proofs_sha256 = hashlib.sha256(raw_addon_proofs).hexdigest()
    _audit_proof_text(raw_addon_proofs.decode("utf-8"), "AddonProofs.lean")

    raw_w2_proofs = w2_proofs_p.read_bytes()
    w2_proofs_sha256 = hashlib.sha256(raw_w2_proofs).hexdigest()
    _audit_proof_text(raw_w2_proofs.decode("utf-8"), "FrameworkWave2Proofs.lean")

    ws = Path("/opt/muat_lean_base")
    lean_ver = subprocess.run(
        ["lean", "--version"],
        cwd=ws,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    build_dir = Path("/tmp/muat_ext_build")
    if build_dir.exists():
        shutil.rmtree(build_dir)
    mod_out_dir = build_dir / "MuatExtensions"
    shutil.copytree(Path("/src/lean_extensions/MuatExtensions"), mod_out_dir)

    compile_steps = [
        ("Spec.lean", mod_out_dir / "Spec.lean", mod_out_dir / "Spec.olean"),
        ("Proofs.lean", mod_out_dir / "Proofs.lean", mod_out_dir / "Proofs.olean"),
        (
            "AddonSpec.lean",
            mod_out_dir / "AddonSpec.lean",
            mod_out_dir / "AddonSpec.olean",
        ),
        (
            "AddonProofs.lean",
            mod_out_dir / "AddonProofs.lean",
            mod_out_dir / "AddonProofs.olean",
        ),
        (
            "FrameworkWave2Spec.lean",
            mod_out_dir / "FrameworkWave2Spec.lean",
            mod_out_dir / "FrameworkWave2Spec.olean",
        ),
        (
            "FrameworkWave2Proofs.lean",
            mod_out_dir / "FrameworkWave2Proofs.lean",
            mod_out_dir / "FrameworkWave2Proofs.olean",
        ),
    ]

    t0 = time.perf_counter()
    step_timings: dict[str, float] = {}
    for step_name, src_file, olean_file in compile_steps:
        ts = time.perf_counter()
        cmd = (
            f'LEAN_PATH="{build_dir}:$LEAN_PATH" '
            f'lean -R "{build_dir}" -o "{olean_file}" "{src_file}"'
        )
        chk = subprocess.run(
            ["lake", "env", "sh", "-c", cmd],
            cwd=ws,
            capture_output=True,
            text=True,
            check=False,
        )
        step_timings[step_name] = round(time.perf_counter() - ts, 3)
        if chk.returncode != 0:
            return {
                "ok": False,
                "failed_step": step_name,
                "error": (chk.stdout + "\n" + chk.stderr)[-4000:],
                "step_timings": step_timings,
            }

    # Generate independent kernel type-binding & #print axioms harness
    harness_lines = [
        "import MuatExtensions.Spec",
        "import MuatExtensions.Proofs",
        "import MuatExtensions.AddonSpec",
        "import MuatExtensions.AddonProofs",
        "import MuatExtensions.FrameworkWave2Spec",
        "import MuatExtensions.FrameworkWave2Proofs",
        "",
    ]
    for stmt_name, thm_name, alias in EXPECTED_BINDINGS:
        harness_lines.append(f"theorem {alias} : {stmt_name} := {thm_name}")
        harness_lines.append(f"#print axioms {alias}")
    harness_p = build_dir / "KernelAudit.lean"
    harness_p.write_text("\n".join(harness_lines) + "\n", encoding="utf-8")

    ts = time.perf_counter()
    audit_cmd = (
        f'LEAN_PATH="{build_dir}:$LEAN_PATH" '
        f'lean -R "{build_dir}" "{harness_p}"'
    )
    audit_chk = subprocess.run(
        ["lake", "env", "sh", "-c", audit_cmd],
        cwd=ws,
        capture_output=True,
        text=True,
        check=False,
    )
    step_timings["KernelAudit.lean"] = round(time.perf_counter() - ts, 3)
    total_elapsed = round(time.perf_counter() - t0, 3)
    audit_out = (audit_chk.stdout + "\n" + audit_chk.stderr).strip()
    if audit_chk.returncode != 0:
        return {
            "ok": False,
            "failed_step": "KernelAudit.lean",
            "error": audit_out[-4000:],
            "step_timings": step_timings,
        }

    axiom_report: dict[str, list[str]] = {}
    for _stmt_name, thm_name, alias in EXPECTED_BINDINGS:
        m_dep = re.search(
            rf"^'{re.escape(alias)}' depends on axioms:\s*\[([^\]]*)\]",
            audit_out,
            flags=re.MULTILINE,
        )
        m_no = re.search(
            rf"^'{re.escape(alias)}' does not depend on any axioms",
            audit_out,
            flags=re.MULTILINE,
        )
        if m_dep:
            axs = [a.strip() for a in m_dep.group(1).split(",") if a.strip()]
        elif m_no:
            axs = []
        else:
            return {
                "ok": False,
                "failed_step": "axiom_parse",
                "error": f"Missing #print axioms output for {alias}:\n{audit_out}",
            }
        disallowed = set(axs) - ALLOWED_AXIOMS
        if disallowed:
            return {
                "ok": False,
                "failed_step": "axiom_whitelist",
                "error": f"Disallowed axioms for {thm_name}: {sorted(disallowed)}",
            }
        axiom_report[thm_name] = axs

    return {
        "ok": True,
        "lean_version": lean_ver,
        "spec_sha256": spec_sha256,
        "spec_bytes": len(raw_spec),
        "addon_spec_sha256": addon_spec_sha256,
        "addon_spec_bytes": len(raw_addon_spec),
        "wave2_spec_sha256": w2_spec_sha256,
        "wave2_spec_bytes": len(raw_w2_spec),
        "proofs_sha256": proofs_sha256,
        "addon_proofs_sha256": addon_proofs_sha256,
        "wave2_proofs_sha256": w2_proofs_sha256,
        "declarations": stmts_core,
        "addon_declarations": stmts_addon,
        "wave2_declarations": stmts_w2,
        "declaration_count": len(stmts_core),
        "total_verified_theorems": len(EXPECTED_BINDINGS),
        "sorry_count": 0,
        "axiom_audit": axiom_report,
        "step_timings_sec": step_timings,
        "typecheck_elapsed_sec": total_elapsed,
        "kernel_audit_output": audit_out,
    }


@app.function(cpu=4.0, memory=8192, timeout=600)
def verify_wave2_bare_spec_only() -> dict[str, Any]:
    """Typecheck bare `FrameworkWave2Spec.lean` before writing proofs (blind review!)."""
    spec_p = Path("/src/lean_extensions/MuatExtensions/Spec.lean")
    w2_spec_p = Path("/src/lean_extensions/MuatExtensions/FrameworkWave2Spec.lean")
    w2_proofs_p = Path("/src/lean_extensions/MuatExtensions/FrameworkWave2Proofs.lean")
    if w2_proofs_p.exists():
        raise RuntimeError(
            "FrameworkWave2Proofs.lean must NOT exist during blind bare-Spec check!"
        )
    raw_core = spec_p.read_bytes()
    if hashlib.sha256(raw_core).hexdigest() != EXPECTED_CORE_EXT_SPEC_SHA256:
        raise RuntimeError("Approved Wave-1 Spec.lean SHA-256 changed!")
    raw_w2 = w2_spec_p.read_bytes()
    w2_sha256 = hashlib.sha256(raw_w2).hexdigest()
    w2_stmts = _audit_bare_spec_text(
        raw_w2.decode("utf-8"), "FrameworkWave2Spec.lean"
    )

    ws = Path("/opt/muat_lean_base")
    lean_ver = subprocess.run(
        ["lean", "--version"],
        cwd=ws,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    build_dir = Path("/tmp/muat_ext_w2_spec_build")
    if build_dir.exists():
        shutil.rmtree(build_dir)
    mod_out_dir = build_dir / "MuatExtensions"
    shutil.copytree(Path("/src/lean_extensions/MuatExtensions"), mod_out_dir)

    t0 = time.perf_counter()
    for _sname, src_f, olean_f in [
        ("Spec.lean", mod_out_dir / "Spec.lean", mod_out_dir / "Spec.olean"),
        (
            "FrameworkWave2Spec.lean",
            mod_out_dir / "FrameworkWave2Spec.lean",
            mod_out_dir / "FrameworkWave2Spec.olean",
        ),
    ]:
        cmd = (
            f'LEAN_PATH="{build_dir}:$LEAN_PATH" '
            f'lean -R "{build_dir}" -o "{olean_f}" "{src_f}"'
        )
        chk = subprocess.run(
            ["lake", "env", "sh", "-c", cmd],
            cwd=ws,
            capture_output=True,
            text=True,
            check=False,
        )
        if chk.returncode != 0:
            return {
                "ok": False,
                "error": (chk.stdout + "\n" + chk.stderr)[-4000:],
            }

    check_lines = ["import MuatExtensions.FrameworkWave2Spec", ""]
    for st in w2_stmts:
        check_lines.append(f"#check (Muat.Extensions.{st} : Prop)")
    chk_p = build_dir / "Wave2PropCheck.lean"
    chk_p.write_text("\n".join(check_lines) + "\n", encoding="utf-8")
    chk2 = subprocess.run(
        [
            "lake",
            "env",
            "sh",
            "-c",
            f'LEAN_PATH="{build_dir}:$LEAN_PATH" lean -R "{build_dir}" "{chk_p}"',
        ],
        cwd=ws,
        capture_output=True,
        text=True,
        check=False,
    )
    if chk2.returncode != 0:
        return {
            "ok": False,
            "error": (chk2.stdout + "\n" + chk2.stderr)[-4000:],
        }

    return {
        "ok": True,
        "lean_version": lean_ver,
        "wave2_spec_sha256": w2_sha256,
        "wave2_spec_bytes": len(raw_w2),
        "wave2_declaration_count": len(w2_stmts),
        "wave2_declarations": w2_stmts,
        "wave2_proofs_present": False,
        "typecheck_elapsed_sec": round(time.perf_counter() - t0, 3),
        "prop_check_output": chk2.stdout.strip(),
    }


@app.local_entrypoint()
def main(wave2_spec_only: bool = False) -> None:
    # Verify locally before return that frozen M1-M5 spec_lock.json cone is untouched!
    lock_p = MILESTONES_DIR / "spec_lock.json"
    lock_data = json.loads(lock_p.read_text(encoding="utf-8"))
    assert (
        lock_data["transitive_cone_sha256"]
        == "a5a98f432b93367770c852e40c96d7bf151b77f4c8ce2e7af2cfd191ecbb9d96"
    ), "Frozen M1-M5 spec_lock.json transitive_cone_sha256 changed!"
    for env_f, exp_sha in lock_data["env_hashes"].items():
        act_sha = hashlib.sha256((MILESTONES_DIR / env_f).read_bytes()).hexdigest()
        assert act_sha == exp_sha, f"Frozen M1-M5 env file {env_f} modified!"
    m_specs = {
        "01_probe_tomography": "01_probe_tomography/lean/ProbeTomography/Spec.lean",
        "02_symmetry_collapse": "02_symmetry_collapse/lean/SymmetryCollapse/Spec.lean",
        "03_additive_superposition": (
            "03_additive_superposition/lean/AdditiveSuperposition/Spec.lean"
        ),
        "04_compute_leverage": "04_compute_leverage/lean/ComputeLeverage/Spec.lean",
        "05_muat_synthesis": "05_muat_synthesis/lean/MuatSynthesis/Spec.lean",
    }
    for key_m, rel_spec in m_specs.items():
        act_sha = hashlib.sha256((MILESTONES_DIR / rel_spec).read_bytes()).hexdigest()
        assert (
            act_sha == lock_data["spec_file_hashes"][key_m]
        ), f"Frozen M1-M5 Spec {rel_spec} modified!"

    if wave2_spec_only:
        w2_res = verify_wave2_bare_spec_only.remote()
        if not w2_res["ok"]:
            print(f"WAVE-2 BARE SPEC CHECK FAILED:\n{w2_res['error']}")
            raise SystemExit(1)
        out_w2 = EXT_DIR / "wave2_bare_spec_check.json"
        out_w2.write_text(
            json.dumps(w2_res, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps(w2_res, indent=2, sort_keys=True))
        return

    res = verify_extension_spec_and_proofs.remote()
    if not res["ok"]:
        print(
            f"LEAN EXTENSION VERIFICATION FAILED ({res.get('failed_step')}):\n"
            f"{res['error']}"
        )
        raise SystemExit(1)
    res["verifier_script_sha256"] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    out_p = EXT_DIR / "extension_spec_lock.json"
    out_p.write_text(
        json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(res, indent=2, sort_keys=True))
