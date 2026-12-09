"""Deterministic Zero-Trust Modal CI for MUAT Lean 4.16 Specs & Proofs.

Sole writer of verified counts, sorry counts, compile latency, and falsifier
latency in `milestones/project_state.json` and `milestones/01..05/status.json`.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path("/home/agent/projects/muat")
MILESTONES_DIR = REPO_ROOT / "milestones"
SPEC_LOCK_PATH = MILESTONES_DIR / "spec_lock.json"
VOL_NAME = "muat-lean-cache"

ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}

MILESTONE_DECLS: dict[str, list[tuple[str, str]]] = {
    "01_probe_tomography": [
        (
            "Muat.ProbeTomography.probe_gauge_and_cross_arch_invariant",
            "Muat.ProbeTomography.ProbeGaugeAndCrossArchInvariantStmt",
        ),
        (
            "Muat.ProbeTomography.fiber_radius_pointwise_lower_bound",
            "Muat.ProbeTomography.FiberRadiusPointwiseLowerBoundStmt",
        ),
        (
            "Muat.ProbeTomography.probe_lower_bound_collision",
            "Muat.ProbeTomography.ProbeLowerBoundCollisionStmt",
        ),
        (
            "Muat.ProbeTomography.collinear_probe_collision",
            "Muat.ProbeTomography.CollinearProbeCollisionStmt",
        ),
        (
            "Muat.ProbeTomography.two_ray_exact_geometry",
            "Muat.ProbeTomography.TwoRayExactGeometryStmt",
        ),
        (
            "Muat.ProbeTomography.bilinear_bi_lipschitz_and_noise",
            "Muat.ProbeTomography.BilinearBiLipschitzAndNoiseStmt",
        ),
        (
            "Muat.ProbeTomography.one_scalar_square_lower_bound",
            "Muat.ProbeTomography.OneScalarSquareLowerBoundStmt",
        ),
        (
            "Muat.ProbeTomography.fixed_graph_knockout_ladder",
            "Muat.ProbeTomography.FixedGraphKnockoutLadderStmt",
        ),
        (
            "Muat.ProbeTomography.collinear_split_scope",
            "Muat.ProbeTomography.CollinearSplitScopeStmt",
        ),
        (
            "Muat.ProbeTomography.drop_smoothness_spike_counterexample",
            "Muat.ProbeTomography.DropSmoothnessSpikeStmt",
        ),
    ],
    "02_symmetry_collapse": [
        (
            "Muat.SymmetryCollapse.pairwise_anchor_margin_refuted_d3",
            "Muat.SymmetryCollapse.PairwiseAnchorMarginRefutedD3Stmt",
        ),
        (
            "Muat.SymmetryCollapse.voronoi_lap_uniqueness",
            "Muat.SymmetryCollapse.VoronoiLAPUniquenessStmt",
        ),
        (
            "Muat.SymmetryCollapse.witness2_s2_collapse_and_gap4_lift",
            "Muat.SymmetryCollapse.Witness2S2CollapseAndGap4LiftStmt",
        ),
        (
            "Muat.SymmetryCollapse.attention_head_gauge_scope",
            "Muat.SymmetryCollapse.AttentionHeadGaugeScopeStmt",
        ),
        (
            "Muat.SymmetryCollapse.no_continuous_s2_quotient_section_2d",
            "Muat.SymmetryCollapse.NoContinuousS2QuotientSection2DStmt",
        ),
    ],
    "03_additive_superposition": [
        (
            "Muat.AdditiveSuperposition.separable_b2_linear_edit_positive_control",
            "Muat.AdditiveSuperposition.SeparableB2LinearEditPositiveControlStmt",
        ),
        (
            "Muat.AdditiveSuperposition.dual_mode_and_ordered_history",
            "Muat.AdditiveSuperposition.DualModeAndOrderedHistoryStmt",
        ),
        (
            "Muat.AdditiveSuperposition.two_ray_single_subject_edit",
            "Muat.AdditiveSuperposition.TwoRaySingleSubjectEditStmt",
        ),
        (
            "Muat.AdditiveSuperposition.bilinear_dense_single_subject_edit",
            "Muat.AdditiveSuperposition.BilinearDenseSingleSubjectEditStmt",
        ),
        (
            "Muat.AdditiveSuperposition.axis_only_interaction_non_identifiability",
            "Muat.AdditiveSuperposition.AxisOnlyInteractionNonIdentifiabilityStmt",
        ),
        (
            "Muat.AdditiveSuperposition.pre_tuning_jacobian_certificate",
            "Muat.AdditiveSuperposition.PreTuningJacobianCertificateStmt",
        ),
        (
            "Muat.AdditiveSuperposition.optional_two_source_transplant",
            "Muat.AdditiveSuperposition.OptionalTwoSourceTransplantStmt",
        ),
    ],
    "04_compute_leverage": [
        (
            "Muat.ComputeLeverage.subspace_break_even_law",
            "Muat.ComputeLeverage.SubspaceBreakEvenLawStmt",
        ),
        (
            "Muat.ComputeLeverage.subspace_noise_and_probe_metric",
            "Muat.ComputeLeverage.SubspaceNoiseAndProbeMetricStmt",
        ),
        (
            "Muat.ComputeLeverage.subspace_approximation_floor",
            "Muat.ComputeLeverage.SubspaceApproximationFloorStmt",
        ),
    ],
    "05_muat_synthesis": [
        (
            "Muat.Synthesis.relu_spline_circuit_accuracy",
            "Muat.Synthesis.ReLUSplineCircuitAccuracyStmt",
        ),
        (
            "Muat.Synthesis.muat_dual_witness_synthesis",
            "Muat.Synthesis.MuatDualWitnessSynthesisStmt",
        ),
        (
            "Muat.Synthesis.muat_boundary_taxonomy",
            "Muat.Synthesis.MuatBoundaryTaxonomyStmt",
        ),
    ],
}

SPEC_FILES: dict[str, str] = {
    "01_probe_tomography": "01_probe_tomography/lean/ProbeTomography/Spec.lean",
    "02_symmetry_collapse": "02_symmetry_collapse/lean/SymmetryCollapse/Spec.lean",
    "03_additive_superposition": (
        "03_additive_superposition/lean/AdditiveSuperposition/Spec.lean"
    ),
    "04_compute_leverage": "04_compute_leverage/lean/ComputeLeverage/Spec.lean",
    "05_muat_synthesis": "05_muat_synthesis/lean/MuatSynthesis/Spec.lean",
}

vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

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
    .add_local_dir(str(MILESTONES_DIR), remote_path="/src/milestones")
)

app = modal.App("muat-zero-trust-ci", image=image)


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    lines = [ln.split("--")[0] for ln in no_block.splitlines()]
    return "\n".join(lines)


def _run_fast_falsifiers() -> float:
    t0 = time.perf_counter()

    def relu(x: float) -> float:
        return max(0.0, x)

    # 1. Witness 1 two-ray exactness & zero-collateral edit
    for _u in (0.0, 0.3, 1.0):
        for v in (0.0, 0.7, 1.0):
            for q in (0.0, 0.5, 1.0):
                a_p, b_p = 1.0 + q, (1.0 + v) / (1.0 + q)
                assert abs(relu(a_p * 1.0 - 1.0) - q) < 1e-12
                for s in (0.0, 0.4, 1.0):
                    got = relu(a_p * (b_p * s) - 1.0)
                    exp = relu((1.0 + v) * s - 1.0)
                    assert abs(got - exp) < 1e-12

    # 2. d=3 pairwise-margin 3-cycle counterexample (OBS-001)
    anc = [(0, 0), (2, 0), (1, 2)]
    w0 = [(0, 0), (1, -2), (3, 0)]
    w_cyc = [w0[1], w0[2], w0[0]]
    for cand in (w0, w_cyc):
        for i in range(3):
            for j in range(i + 1, 3):
                margin = sum(
                    (cand[i][k] - cand[j][k]) * (anc[i][k] - anc[j][k])
                    for k in range(2)
                )
                assert margin >= 1

    # 3. RoPE quarter-turn counterexample (-2 != -1) & +-I preservation
    r_mat = [[0.0, -1.0], [1.0, 0.0]]
    m_mat = [[2.0, 0.0], [0.0, 1.0]]
    mi_mat = [[0.5, 0.0], [0.0, 1.0]]
    # q = (1,0), k = (0,1) -> (M R M^{-1})_{0,1} vs R_{0,1}
    mrm_01 = sum(
        m_mat[0][a] * r_mat[a][b] * mi_mat[b][1] for a in range(2) for b in range(2)
    )
    assert abs(mrm_01 - (-2.0)) < 1e-12 and abs(r_mat[0][1] - (-1.0)) < 1e-12

    # 4. Discrete {e_i} rank-(N-1) error = 1/sqrt(N)
    for n_dim in (2, 5, 16):
        w_proj = [1.0 - 1.0 / n_dim] + [-1.0 / n_dim] * (n_dim - 1)
        assert abs(sum(w_proj)) < 1e-12
        dist_sq = (1.0 - w_proj[0]) ** 2 + sum(x * x for x in w_proj[1:])
        assert abs(dist_sq - 1.0 / n_dim) < 1e-12

    # 5. ReLU hinge spline bounds on [-1, 3] (square) and [1, 2] (reciprocal)
    for m in (2, 5, 10):
        h = 1.0 / m
        bound = 1.0 / (4.0 * m * m)
        for idx in range(40 * m + 1):
            s = -1.0 + 4.0 * idx / (40 * m)
            knots = [-1.0 + k * h for k in range(4 * m + 1)]
            slopes = [((knots[k + 1] ** 2) - (knots[k] ** 2)) / h for k in range(4 * m)]
            val = (
                knots[0] ** 2
                + slopes[0] * (s - knots[0])
                + sum(
                    (slopes[k] - slopes[k - 1]) * relu(s - knots[k])
                    for k in range(1, 4 * m)
                )
            )
            assert -1e-12 <= val - s * s <= bound + 1e-12
        for idx in range(10 * m + 1):
            a = 1.0 + idx / (10 * m)
            knots_r = [1.0 + k * h for k in range(m + 1)]
            slopes_r = [
                (1.0 / knots_r[k + 1] - 1.0 / knots_r[k]) / h for k in range(m)
            ]
            val_r = (
                1.0
                + slopes_r[0] * (a - 1.0)
                + sum(
                    (slopes_r[k] - slopes_r[k - 1]) * relu(a - knots_r[k])
                    for k in range(1, m)
                )
            )
            assert -1e-12 <= val_r - (1.0 / a) <= bound + 1e-12

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    if elapsed_ms >= 1000.0 or math.isnan(elapsed_ms):
        raise RuntimeError(f"Falsifier exceeded <1s budget: {elapsed_ms} ms")
    return elapsed_ms


def _static_spec_audit(src_root: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    h_cone = hashlib.sha256()
    for mid, rel in sorted(SPEC_FILES.items()):
        p = src_root / rel
        raw = p.read_text(encoding="utf-8")
        stripped = _strip_lean_comments(raw)
        if re.search(r"\bsorry\b|\badmit\b", stripped):
            raise RuntimeError(f"Forbidden sorry/admit in frozen Spec: {rel}")
        if re.search(r"^\s*axiom\b", stripped, flags=re.MULTILINE):
            raise RuntimeError(f"Forbidden custom axiom in frozen Spec: {rel}")
        if re.search(r"\bnative_decide\b", stripped):
            raise RuntimeError(f"Forbidden native_decide in frozen Spec: {rel}")
        if re.search(r"^\s*import\s+Mathlib\s*$", stripped, flags=re.MULTILINE):
            raise RuntimeError(f"Monolithic 'import Mathlib' forbidden: {rel}")
        if re.search(r":\s*True\b", stripped):
            raise RuntimeError(f"Tautological ': True' stub forbidden: {rel}")
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        hashes[mid] = digest
        h_cone.update(f"{mid}:{digest}\n".encode())

    for lf in sorted(src_root.rglob("*.lean")):
        stripped = _strip_lean_comments(lf.read_text(encoding="utf-8"))
        rel_lf = str(lf.relative_to(src_root))
        if re.search(r"^\s*import\s+Mathlib\s*$", stripped, flags=re.MULTILINE):
            raise RuntimeError(f"Monolithic 'import Mathlib' forbidden: {rel_lf}")
        if re.search(r":\s*True\b", stripped):
            raise RuntimeError(f"Tautological ': True' stub forbidden: {rel_lf}")
        if "w_bar = w_bar" in stripped:
            raise RuntimeError(f"Self-equality tautology forbidden: {rel_lf}")

    hashes["transitive_cone_sha256"] = h_cone.hexdigest()
    return hashes


@app.function(cpu=4.0, memory=8192, timeout=600)
def run_modal_ci() -> dict[str, Any]:
    src = Path("/src/milestones")
    ws = Path("/opt/muat_lean_base")

    falsifier_ms = _run_fast_falsifiers()
    spec_hashes = _static_spec_audit(src)

    for sub in MILESTONE_DECLS:
        dst_lean = ws / sub / "lean"
        if dst_lean.exists():
            shutil.rmtree(dst_lean)
        shutil.copytree(src / sub / "lean", dst_lean)

    # Clear only local module build outputs so Mathlib NVMe cache stays intact
    local_lib = ws / ".lake" / "build" / "lib"
    if local_lib.exists():
        shutil.rmtree(local_lib)

    t0 = time.perf_counter()
    bld = subprocess.run(
        ["lake", "build"],
        cwd=ws,
        capture_output=True,
        text=True,
        check=False,
    )
    lean_full_sec = round(time.perf_counter() - t0, 2)
    if bld.returncode != 0:
        return {
            "ok": False,
            "stage": "lake_build",
            "lean_incremental_sec": lean_full_sec,
            "error": (bld.stdout + "\n" + bld.stderr)[-3500:],
        }

    # Measure single-leaf incremental compile time (prover inner-loop latency)
    leaf = ws / "02_symmetry_collapse" / "lean" / "SymmetryCollapse" / "Proofs.lean"
    leaf.write_text(leaf.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    t_inc = time.perf_counter()
    inc_bld = subprocess.run(
        ["lake", "build", "SymmetryCollapse"],
        cwd=ws,
        capture_output=True,
        text=True,
        check=False,
    )
    lean_sec = round(time.perf_counter() - t_inc, 2)
    if inc_bld.returncode != 0:
        return {
            "ok": False,
            "stage": "incremental_lake_build",
            "lean_incremental_sec": lean_sec,
            "error": (inc_bld.stdout + "\n" + inc_bld.stderr)[-3500:],
        }

    # Build kernel #print axioms + exact Spec type-equality harness
    audit_lines = [
        "import ProbeTomography",
        "import SymmetryCollapse",
        "import AdditiveSuperposition",
        "import ComputeLeverage",
        "import MuatSynthesis",
        "",
    ]
    idx = 0
    for decls in MILESTONE_DECLS.values():
        for thm_name, stmt_name in decls:
            idx += 1
            audit_lines.append(f"def _muat_bind_{idx} : {stmt_name} := @{thm_name}")
            audit_lines.append(f"#print axioms {thm_name}")

    audit_path = ws / "_CiAudit.lean"
    audit_path.write_text("\n".join(audit_lines) + "\n", encoding="utf-8")
    aud = subprocess.run(
        ["lake", "env", "lean", "_CiAudit.lean"],
        cwd=ws,
        capture_output=True,
        text=True,
        check=False,
    )
    audit_path.unlink(missing_ok=True)

    aud_out = aud.stdout + "\n" + aud.stderr
    if aud.returncode != 0:
        return {
            "ok": False,
            "stage": "kernel_axiom_audit",
            "lean_incremental_sec": lean_sec,
            "error": aud_out[-3500:],
        }

    # Parse `#print axioms` output (supporting multiline wrapped axiom lists)
    decl_axioms: dict[str, list[str]] = {}
    for m_none in re.finditer(
        r"'([^']+)' does not depend on any axioms", aud_out
    ):
        decl_axioms[m_none.group(1)] = []
    for m_dep in re.finditer(
        r"'([^']+)' depends on axioms: \[([^\]]*)\]", aud_out, flags=re.DOTALL
    ):
        axs = [a.strip() for a in m_dep.group(2).split(",") if a.strip()]
        decl_axioms[m_dep.group(1)] = axs

    per_milestone: dict[str, dict[str, Any]] = {}
    total_sorrys = 0
    verified_decls: list[str] = []

    for mid, decls in MILESTONE_DECLS.items():
        ms_sorrys = 0
        ms_verified_decls: list[str] = []
        for thm_name, _stmt_name in decls:
            if thm_name not in decl_axioms:
                raise RuntimeError(f"Missing #print axioms output for {thm_name}")
            axs = set(decl_axioms[thm_name])
            illegal = axs - (ALLOWED_AXIOMS | {"sorryAx"})
            if illegal:
                raise RuntimeError(f"Forbidden axioms on {thm_name}: {sorted(illegal)}")
            if "sorryAx" in axs:
                ms_sorrys += 1
            else:
                ms_verified_decls.append(thm_name)
                verified_decls.append(thm_name)
        total_sorrys += ms_sorrys
        per_milestone[mid] = {
            "sorry_count": ms_sorrys,
            "total_decls": len(decls),
            "verified_decls": ms_verified_decls,
            "all_decls_zero_sorry": ms_sorrys == 0,
        }

    return {
        "ok": True,
        "falsifier_latency_ms": falsifier_ms,
        "lean_full_build_sec": lean_full_sec,
        "lean_incremental_sec": lean_sec,
        "spec_hashes": spec_hashes,
        "total_sorrys": total_sorrys,
        "verified_decls": verified_decls,
        "per_milestone": per_milestone,
    }


@app.local_entrypoint()
def main(freeze_spec_lock: bool = False) -> None:
    res = run_modal_ci.remote()
    if not res.get("ok"):
        print(f"CI FAILED at {res.get('stage')}:\n{res.get('error')}")
        raise SystemExit(1)

    if freeze_spec_lock or not SPEC_LOCK_PATH.exists():
        existing = (
            json.loads(SPEC_LOCK_PATH.read_text(encoding="utf-8"))
            if SPEC_LOCK_PATH.exists()
            else {}
        )
        lock_payload = {
            "schema_version": "1.0.0",
            "lean_toolchain": "leanprover/lean4:v4.16.0",
            "spec_hashes": res["spec_hashes"],
            "blind_back_translation": existing.get(
                "blind_back_translation",
                {"approved": False, "reviewer": "astra", "reviewed_cone_sha256": None},
            ),
        }
        SPEC_LOCK_PATH.write_text(
            json.dumps(lock_payload, indent=2) + "\n", encoding="utf-8"
        )
    else:
        locked = json.loads(SPEC_LOCK_PATH.read_text(encoding="utf-8"))
        if locked.get("spec_hashes") != res["spec_hashes"]:
            raise SystemExit(
                "SPEC LOCK VIOLATION: Spec/*.lean hashes changed without "
                "--freeze-spec-lock amendment!"
            )

    lock_state = json.loads(SPEC_LOCK_PATH.read_text(encoding="utf-8"))
    blind_ok = bool(
        lock_state.get("blind_back_translation", {}).get("approved")
        and lock_state.get("blind_back_translation", {}).get("reviewed_cone_sha256")
        == res["spec_hashes"]["transitive_cone_sha256"]
    )

    theorems_verified = 0
    for mid, mdata in res["per_milestone"].items():
        st_path = MILESTONES_DIR / mid / "status.json"
        st = json.loads(st_path.read_text(encoding="utf-8"))
        st["sorry_count"] = mdata["sorry_count"]
        st["ryan_xu_gates"]["speedup_harness_ready"] = True
        st["ryan_xu_gates"]["orthogonal_search_done"] = blind_ok
        ms_done = bool(mdata["all_decls_zero_sorry"] and blind_ok)
        st["ryan_xu_gates"]["zero_sorry_and_clean_axioms"] = ms_done
        if ms_done:
            theorems_verified += 1
        st_path.write_text(json.dumps(st, indent=2) + "\n", encoding="utf-8")

    ps_path = MILESTONES_DIR / "project_state.json"
    ps = json.loads(ps_path.read_text(encoding="utf-8"))
    ps["hud"]["total_lean_sorrys"] = res["total_sorrys"]
    ps["hud"]["theorems_verified"] = theorems_verified
    ps["hud"]["falsifier_latency_ms"] = res["falsifier_latency_ms"]
    ps["hud"]["lean_incremental_sec"] = res["lean_incremental_sec"]
    ps_path.write_text(json.dumps(ps, indent=2) + "\n", encoding="utf-8")

    print(
        f"ZERO-TRUST CI PASS: full_build={res['lean_full_build_sec']}s, "
        f"incremental_leaf={res['lean_incremental_sec']}s, "
        f"falsifier={res['falsifier_latency_ms']}ms, "
        f"verified_decls={len(res['verified_decls'])}, "
        f"remaining_sorrys={res['total_sorrys']}, "
        f"cone_sha256={res['spec_hashes']['transitive_cone_sha256'][:12]}"
    )
    for vd in res["verified_decls"]:
        print(f"  [0-SORRY VERIFIED] {vd}")
