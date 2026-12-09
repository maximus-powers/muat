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

CHECKER_VERSION = "2.0.0"
REPO_ROOT = Path("/home/agent/projects/muat")
MILESTONES_DIR = REPO_ROOT / "milestones"
SPEC_LOCK_PATH = MILESTONES_DIR / "spec_lock.json"

ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}

LIB_ROOTS: dict[str, str] = {
    "ProbeTomography": "01_probe_tomography/lean",
    "SymmetryCollapse": "02_symmetry_collapse/lean",
    "AdditiveSuperposition": "03_additive_superposition/lean",
    "ComputeLeverage": "04_compute_leverage/lean",
    "MuatSynthesis": "05_muat_synthesis/lean",
}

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
            "Muat.ProbeTomography.fiber_radius_extremum",
            "Muat.ProbeTomography.FiberRadiusExtremumStmt",
        ),
        (
            "Muat.ProbeTomography.lipschitz_fill_distance_bound",
            "Muat.ProbeTomography.LipschitzFillDistanceBoundStmt",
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
            "Muat.ComputeLeverage.subspace_edit_error_decomposition",
            "Muat.ComputeLeverage.SubspaceEditErrorDecompositionStmt",
        ),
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
            "Muat.Synthesis.witness2_width_one_capacity_floor",
            "Muat.Synthesis.Witness2WidthOneCapacityFloorStmt",
        ),
        (
            "Muat.Synthesis.discrete_quantized_target_floor",
            "Muat.Synthesis.DiscreteQuantizedTargetFloorStmt",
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

PROOFS_FILES: dict[str, str] = {
    "01_probe_tomography": "01_probe_tomography/lean/ProbeTomography/Proofs.lean",
    "02_symmetry_collapse": "02_symmetry_collapse/lean/SymmetryCollapse/Proofs.lean",
    "03_additive_superposition": (
        "03_additive_superposition/lean/AdditiveSuperposition/Proofs.lean"
    ),
    "04_compute_leverage": "04_compute_leverage/lean/ComputeLeverage/Proofs.lean",
    "05_muat_synthesis": "05_muat_synthesis/lean/MuatSynthesis/Proofs.lean",
}

# Paper-level obligations tracked explicitly beyond the current witness Specs.
# Full milestone promotion (`theorems_verified`) remains gated until any claimed
# paper-level extension is either formally bound & proved or scoped out in paper.
OPEN_PAPER_OBLIGATIONS: dict[str, list[str]] = {
    "01_probe_tomography": [
        "General greedy submodular pair-separation sample-complexity rate & "
        "isotropic Gaussian O(k) rotation-invariance lemma (Proposition 3.4b)."
    ],
    "02_symmetry_collapse": [],
    "03_additive_superposition": [
        "Multivariable vector-valued protected Fréchet-Hessian certificate "
        "beyond 1D directional rays and explicit two-ray witnesses."
    ],
    "04_compute_leverage": [
        "Measure-theoretic Gaussian expectation wrapper around the orthonormal "
        "trace identity, 4-bank statistical generalization bound, and Living "
        "vs. Static Codebook retention/capacity falsifier formalization."
    ],
    "05_muat_synthesis": [
        "Finite-precision fixed-point / floating-point rounding propagation "
        "and general abstract-family sampling-to-realization modulus wrapper "
        "beyond the two concrete nonlinear ReLU-metanetwork instances."
    ],
}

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
        str(MILESTONES_DIR),
        remote_path="/src/milestones",
        ignore=["**/__pycache__", "**/*.pyc"],
    )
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

    # 3. RoPE quarter-turn counterexample (-2 != -1)
    r_mat = [[0.0, -1.0], [1.0, 0.0]]
    m_mat = [[2.0, 0.0], [0.0, 1.0]]
    mi_mat = [[0.5, 0.0], [0.0, 1.0]]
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

    # 5. ReLU 3m-1 square spline on [-1, 2] & m-1 reciprocal spline on [1, 2]
    def eval_hinge(
        x_val: float, f0: float, kl: list[float], sl: list[float]
    ) -> float:
        return (
            f0
            + sl[0] * (x_val - kl[0])
            + sum(
                (sl[k] - sl[k - 1]) * relu(x_val - kl[k])
                for k in range(1, len(sl))
            )
        )

    for m in (2, 5, 10):
        h = 1.0 / m
        bound = 1.0 / (4.0 * m * m)
        knots = [-1.0 + k * h for k in range(3 * m + 1)]
        slopes = [((knots[k + 1] ** 2) - (knots[k] ** 2)) / h for k in range(3 * m)]

        for idx in range(30 * m + 1):
            s = -1.0 + 3.0 * idx / (30 * m)
            val = eval_hinge(s, knots[0] ** 2, knots, slopes)
            assert -1e-12 <= val - s * s <= bound + 1e-12

        knots_r = [1.0 + k * h for k in range(m + 1)]
        slopes_r = [(1.0 / knots_r[k + 1] - 1.0 / knots_r[k]) / h for k in range(m)]

        for idx in range(10 * m + 1):
            a = 1.0 + idx / (10 * m)
            val_r = eval_hinge(a, 1.0, knots_r, slopes_r)
            assert 0.5 - 1e-12 <= val_r <= 1.0 + 1e-12
            assert -1e-12 <= val_r - (1.0 / a) <= bound + 1e-12
            for v_hat in (0.0, 0.5, 1.0):
                assert -1.0 <= v_hat + val_r <= 2.0
                assert -1.0 <= v_hat - val_r <= 2.0
                sq_plus = eval_hinge(v_hat + val_r, knots[0] ** 2, knots, slopes)
                sq_minus = eval_hinge(v_hat - val_r, knots[0] ** 2, knots, slopes)
                b_hat = val_r + (sq_plus - sq_minus) / 4.0
                assert abs(a * b_hat - (1.0 + v_hat)) <= 5.0 / (4.0 * m * m) + 1e-12

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    if elapsed_ms >= 1000.0 or math.isnan(elapsed_ms):
        raise RuntimeError(f"Falsifier exceeded <1s budget: {elapsed_ms} ms")
    return elapsed_ms


def _resolve_local_import(src_root: Path, mod_name: str) -> Path | None:
    parts = mod_name.split(".")
    top = parts[0]
    if top in ("Mathlib", "Init", "Std", "Batteries", "Lean", "Aesop", "Qq"):
        return None
    if top not in LIB_ROOTS:
        raise RuntimeError(f"Unrecognized non-Mathlib import in Spec: {mod_name}")
    rel_dir = Path(LIB_ROOTS[top])
    cand = src_root / rel_dir / Path(*parts).with_suffix(".lean")
    if not cand.exists():
        raise RuntimeError(f"Local import {mod_name} missing at {cand}")
    return cand


def _static_spec_and_cone_audit(src_root: Path) -> dict[str, Any]:
    # 1. Verify 1-to-1 bijection in MILESTONE_DECLS and against Spec/Proofs ASTs
    all_thms = [thm for decls in MILESTONE_DECLS.values() for thm, _ in decls]
    all_stmts = [stmt for decls in MILESTONE_DECLS.values() for _, stmt in decls]
    if len(all_thms) != len(set(all_thms)):
        raise RuntimeError("Duplicate theorem name in MILESTONE_DECLS")
    if len(all_stmts) != len(set(all_stmts)):
        raise RuntimeError("Duplicate Stmt name in MILESTONE_DECLS")

    expected_short_stmts = {s.rsplit(".", 1)[-1] for s in all_stmts}
    expected_short_thms = {t.rsplit(".", 1)[-1] for t in all_thms}
    found_short_stmts: set[str] = set()
    found_short_thms: set[str] = set()

    # 2. Traverse recursive local Spec import DAG
    spec_root_paths = {
        (src_root / rel).resolve() for rel in SPEC_FILES.values()
    }
    visited: set[Path] = set()
    queue: list[Path] = sorted(spec_root_paths)
    while queue:
        cur = queue.pop(0)
        if cur in visited:
            continue
        visited.add(cur)
        stripped = _strip_lean_comments(cur.read_text(encoding="utf-8"))
        for m_imp in re.finditer(
            r"^\s*import\s+([A-Za-z0-9_.]+)", stripped, flags=re.MULTILINE
        ):
            loc = _resolve_local_import(src_root, m_imp.group(1))
            if loc is not None:
                loc_res = loc.resolve()
                if loc_res not in spec_root_paths:
                    raise RuntimeError(
                        f"Spec file {cur.name} imports non-Spec local file {loc}"
                    )
                if loc_res not in visited:
                    queue.append(loc_res)

    file_hashes: dict[str, str] = {}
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
        for m_ab in re.finditer(
            r"^\s*(?:abbrev|def)\s+([A-Za-z0-9_]+Stmt)\s*:\s*Prop\b",
            stripped,
            flags=re.MULTILINE,
        ):
            found_short_stmts.add(m_ab.group(1))
        file_hashes[mid] = hashlib.sha256(raw.encode("utf-8")).hexdigest()

    for _mid, rel_p in sorted(PROOFS_FILES.items()):
        stripped_p = _strip_lean_comments(
            (src_root / rel_p).read_text(encoding="utf-8")
        )
        for m_th in re.finditer(
            r"^\s*theorem\s+([A-Za-z0-9_]+)\s*:",
            stripped_p,
            flags=re.MULTILINE,
        ):
            found_short_thms.add(m_th.group(1))

    if found_short_stmts != expected_short_stmts:
        diff = found_short_stmts ^ expected_short_stmts
        raise RuntimeError(f"Spec *Stmt inventory mismatch: {sorted(diff)}")
    if found_short_thms != expected_short_thms:
        diff_t = found_short_thms ^ expected_short_thms
        raise RuntimeError(f"Proofs theorem inventory mismatch: {sorted(diff_t)}")

    for lf in sorted(src_root.rglob("*.lean")):
        stripped = _strip_lean_comments(lf.read_text(encoding="utf-8"))
        rel_lf = str(lf.relative_to(src_root))
        if re.search(r"^\s*import\s+Mathlib\s*$", stripped, flags=re.MULTILINE):
            raise RuntimeError(f"Monolithic 'import Mathlib' forbidden: {rel_lf}")
        if re.search(r":\s*True\b", stripped):
            raise RuntimeError(f"Tautological ': True' stub forbidden: {rel_lf}")
        if "w_bar = w_bar" in stripped:
            raise RuntimeError(f"Self-equality tautology forbidden: {rel_lf}")

    # 3. Hash toolchain, lakefile, lake-manifest, recursive Spec files,
    #    declaration inventory, open paper obligations, and checker version!
    env_hashes: dict[str, str] = {}
    for env_file in ("lean-toolchain", "lakefile.toml", "lake-manifest.json"):
        ep = src_root / env_file
        if not ep.exists():
            raise RuntimeError(f"Missing pinned build manifest: {env_file}")
        env_hashes[env_file] = hashlib.sha256(ep.read_bytes()).hexdigest()

    inv_json = json.dumps(
        {
            "checker_version": CHECKER_VERSION,
            "milestone_decls": MILESTONE_DECLS,
            "open_paper_obligations": OPEN_PAPER_OBLIGATIONS,
        },
        sort_keys=True,
    )
    inv_sha = hashlib.sha256(inv_json.encode("utf-8")).hexdigest()

    h_cone = hashlib.sha256()
    h_cone.update(f"checker_version:{CHECKER_VERSION}\n".encode())
    for k, v in sorted(env_hashes.items()):
        h_cone.update(f"env:{k}:{v}\n".encode())
    for p_vis in sorted(visited, key=lambda x: str(x.relative_to(src_root))):
        rel_vis = str(p_vis.relative_to(src_root))
        d_vis = hashlib.sha256(p_vis.read_bytes()).hexdigest()
        h_cone.update(f"spec:{rel_vis}:{d_vis}\n".encode())
    h_cone.update(f"inventory:{inv_sha}\n".encode())

    return {
        "checker_version": CHECKER_VERSION,
        "env_hashes": env_hashes,
        "spec_file_hashes": file_hashes,
        "inventory_sha256": inv_sha,
        "transitive_cone_sha256": h_cone.hexdigest(),
    }


@app.function(cpu=4.0, memory=8192, timeout=600)
def run_modal_ci() -> dict[str, Any]:
    src = Path("/src/milestones")
    ws = Path("/opt/muat_lean_base")

    falsifier_ms = _run_fast_falsifiers()
    cone_meta = _static_spec_and_cone_audit(src)

    lean_ver = subprocess.run(
        ["lean", "--version"],
        cwd=ws,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    for sub in MILESTONE_DECLS:
        dst_lean = ws / sub / "lean"
        if dst_lean.exists():
            shutil.rmtree(dst_lean)
        shutil.copytree(src / sub / "lean", dst_lean)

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
            "open_paper_obligations": OPEN_PAPER_OBLIGATIONS.get(mid, []),
        }

    return {
        "ok": True,
        "lean_version": lean_ver,
        "falsifier_latency_ms": falsifier_ms,
        "lean_full_build_sec": lean_full_sec,
        "lean_incremental_sec": lean_sec,
        "cone_meta": cone_meta,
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

    cone_meta = res["cone_meta"]
    new_cone_sha = cone_meta["transitive_cone_sha256"]

    if freeze_spec_lock or not SPEC_LOCK_PATH.exists():
        existing = (
            json.loads(SPEC_LOCK_PATH.read_text(encoding="utf-8"))
            if SPEC_LOCK_PATH.exists()
            else {}
        )
        prev_bt = existing.get("blind_back_translation", {})
        bt_still_valid = bool(
            prev_bt.get("approved")
            and prev_bt.get("reviewed_cone_sha256") == new_cone_sha
        )
        lock_payload = {
            "schema_version": "2.0.0",
            "checker_version": cone_meta["checker_version"],
            "lean_toolchain": "leanprover/lean4:v4.16.0",
            "lean_version_verified": res["lean_version"],
            "env_hashes": cone_meta["env_hashes"],
            "spec_file_hashes": cone_meta["spec_file_hashes"],
            "inventory_sha256": cone_meta["inventory_sha256"],
            "transitive_cone_sha256": new_cone_sha,
            "open_paper_obligations": OPEN_PAPER_OBLIGATIONS,
            "blind_back_translation": (
                prev_bt
                if bt_still_valid
                else {
                    "approved": False,
                    "reviewer": "astra",
                    "reviewed_cone_sha256": None,
                }
            ),
        }
        SPEC_LOCK_PATH.write_text(
            json.dumps(lock_payload, indent=2) + "\n", encoding="utf-8"
        )
    else:
        locked = json.loads(SPEC_LOCK_PATH.read_text(encoding="utf-8"))
        if locked.get("transitive_cone_sha256") != new_cone_sha:
            raise SystemExit(
                "SPEC LOCK VIOLATION: Transitive Spec cone / toolchain / "
                "inventory changed without --freeze-spec-lock amendment!"
            )

    lock_state = json.loads(SPEC_LOCK_PATH.read_text(encoding="utf-8"))
    blind_ok = bool(
        lock_state.get("blind_back_translation", {}).get("approved")
        and lock_state.get("blind_back_translation", {}).get("reviewed_cone_sha256")
        == new_cone_sha
    )

    theorems_verified = 0
    for mid, mdata in res["per_milestone"].items():
        st_path = MILESTONES_DIR / mid / "status.json"
        st = json.loads(st_path.read_text(encoding="utf-8"))
        st["sorry_count"] = mdata["sorry_count"]
        st["verified_decls_count"] = len(mdata["verified_decls"])
        st["total_decls_count"] = mdata["total_decls"]
        st["open_paper_obligations"] = mdata["open_paper_obligations"]
        st["ryan_xu_gates"]["speedup_harness_ready"] = True
        st["ryan_xu_gates"]["blind_spec_review_done"] = blind_ok
        # Never equate orthogonal_search_done with blind_spec_review_done!
        st["ryan_xu_gates"].setdefault("orthogonal_search_done", False)
        ms_full_paper_done = bool(
            mdata["all_decls_zero_sorry"]
            and blind_ok
            and len(mdata["open_paper_obligations"]) == 0
        )
        st["ryan_xu_gates"]["zero_sorry_and_clean_axioms"] = ms_full_paper_done
        if ms_full_paper_done:
            theorems_verified += 1
        st_path.write_text(json.dumps(st, indent=2) + "\n", encoding="utf-8")

    ps_path = MILESTONES_DIR / "project_state.json"
    ps = json.loads(ps_path.read_text(encoding="utf-8"))
    ps["hud"]["total_lean_sorrys"] = res["total_sorrys"]
    ps["hud"]["verified_decls_count"] = len(res["verified_decls"])
    ps["hud"]["total_decls_count"] = sum(
        len(v) for v in MILESTONE_DECLS.values()
    )
    ps["hud"]["theorems_verified"] = theorems_verified
    ps["hud"]["falsifier_latency_ms"] = res["falsifier_latency_ms"]
    ps["hud"]["lean_incremental_sec"] = res["lean_incremental_sec"]
    ps_path.write_text(json.dumps(ps, indent=2) + "\n", encoding="utf-8")

    print(
        f"ZERO-TRUST CI v{CHECKER_VERSION} PASS: "
        f"full_build={res['lean_full_build_sec']}s, "
        f"incremental_leaf={res['lean_incremental_sec']}s, "
        f"falsifier={res['falsifier_latency_ms']}ms, "
        f"verified_decls={len(res['verified_decls'])}/"
        f"{ps['hud']['total_decls_count']}, "
        f"remaining_sorrys={res['total_sorrys']}, "
        f"cone_sha256={new_cone_sha[:16]}"
    )
    for vd in res["verified_decls"]:
        print(f"  [0-SORRY VERIFIED] {vd}")
