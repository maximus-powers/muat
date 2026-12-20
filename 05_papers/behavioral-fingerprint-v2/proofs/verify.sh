#!/usr/bin/env bash
set -euo pipefail

if ! command -v lake >/dev/null 2>&1 && [ -x "$HOME/.elan/bin/lake" ]; then
  export PATH="$HOME/.elan/bin:$PATH"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
B_THEORY="$REPO_ROOT/01_foundations/B_theory"
QUAD_DIR="$B_THEORY/QuadraticWidth"
PROOFS_DIR="$SCRIPT_DIR"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/muat-verify-XXXXXX")"
cleanup() {
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT

check_axioms() {
  local label="$1"
  local output_file="$2"
  shift 2
  python3 - "$label" "$output_file" "$@" <<'PY'
import re
import sys

label = sys.argv[1]
output_file = sys.argv[2]
expected = sys.argv[3:]
allowed = {"propext", "Classical.choice", "Quot.sound"}

with open(output_file, "r", encoding="utf-8") as fh:
    text = fh.read()

print(text, end="" if text.endswith("\n") else "\n")

found = {}
for m in re.finditer(r"^'([^']+)' depends on axioms: \[([^\]]*)\]", text, re.MULTILINE):
    name = m.group(1)
    axioms = [a.strip() for a in m.group(2).split(",") if a.strip()]
    found[name] = axioms
for m0 in re.finditer(r"^'([^']+)' does not depend on any axioms", text, re.MULTILINE):
    found[m0.group(1)] = []

errors = []
for decl in expected:
    if decl not in found:
        errors.append(f"Missing axiom report for {decl}")
        continue
    bad = [a for a in found[decl] if a not in allowed]
    if bad:
        errors.append(f"{decl} uses disallowed axioms: {bad}")

if "sorryAx" in text:
    errors.append("Output mentions sorryAx")

if errors:
    print(f"[FAIL] {label}:", file=sys.stderr)
    for err in errors:
        print(f"  - {err}", file=sys.stderr)
    sys.exit(1)

print(f"[PASS] {label}: verified {len(expected)} declarations (zero sorryAx, standard axioms only).")
PY
}

echo "=== Step 1: Build and audit ClassicalGeometry (Lean 4.16.0) ==="
(
  cd "$B_THEORY"
  if [ ! -d ".lake/packages/mathlib/.lake/build/lib/Mathlib" ]; then
    lake exe cache get || echo "Note: lake exe cache get unavailable; continuing with lake build."
  fi
  lake build ClassicalGeometry

  cat >"$TMP_DIR/AuditClassicalGeometry.lean" <<'LEAN'
import ClassicalGeometry

#print axioms Muat.ClassicalGeometry.probe_nerve_factor_iff
#print axioms Muat.ClassicalGeometry.behavioral_quotient_descent
#print axioms Muat.ClassicalGeometry.optimal_lipschitz_radius
#print axioms Muat.ClassicalGeometry.exists_lipschitz_predictor_iff
#print axioms Muat.ClassicalGeometry.kan_midpoint_minimax_optimal
#print axioms Muat.ClassicalGeometry.compact_family_finite_panel
#print axioms Muat.ClassicalGeometry.general_compact_muat
#print axioms Muat.ClassicalGeometry.net_probe_resolution
#print axioms Muat.ClassicalGeometry.noisy_net_fiber_diameter
#print axioms Muat.ClassicalGeometry.spectralBridge_orthogonal_pullback
#print axioms Muat.ClassicalGeometry.pullback_null_iff
#print axioms Muat.ClassicalGeometry.finite_mixtures_iff
#print axioms Muat.ClassicalGeometry.fixed_mixture_iff
#print axioms Muat.ClassicalGeometry.two_probe_decoder_synthesis
#print axioms Muat.ClassicalGeometry.quadratic_circle_monodromy_obstruction
#print axioms Muat.ClassicalGeometry.tanh_two_probe_synthesis
#print axioms Muat.ClassicalGeometry.silu_two_probe_synthesis
#print axioms Muat.ClassicalGeometry.gelu_two_probe_synthesis
#print axioms Muat.ClassicalGeometry.softmax_attention_two_probe_synthesis
#print axioms Muat.ClassicalGeometry.affine_selection_iff
LEAN

  set +e
  lake env lean "$TMP_DIR/AuditClassicalGeometry.lean" >"$TMP_DIR/classical_axioms.txt" 2>&1
  rc=$?
  set -e
  if [ "$rc" -ne 0 ]; then
    cat "$TMP_DIR/classical_axioms.txt" >&2
    exit "$rc"
  fi
)

check_axioms "ClassicalGeometry" "$TMP_DIR/classical_axioms.txt" \
  Muat.ClassicalGeometry.probe_nerve_factor_iff \
  Muat.ClassicalGeometry.behavioral_quotient_descent \
  Muat.ClassicalGeometry.optimal_lipschitz_radius \
  Muat.ClassicalGeometry.exists_lipschitz_predictor_iff \
  Muat.ClassicalGeometry.kan_midpoint_minimax_optimal \
  Muat.ClassicalGeometry.compact_family_finite_panel \
  Muat.ClassicalGeometry.general_compact_muat \
  Muat.ClassicalGeometry.net_probe_resolution \
  Muat.ClassicalGeometry.noisy_net_fiber_diameter \
  Muat.ClassicalGeometry.spectralBridge_orthogonal_pullback \
  Muat.ClassicalGeometry.pullback_null_iff \
  Muat.ClassicalGeometry.finite_mixtures_iff \
  Muat.ClassicalGeometry.fixed_mixture_iff \
  Muat.ClassicalGeometry.two_probe_decoder_synthesis \
  Muat.ClassicalGeometry.quadratic_circle_monodromy_obstruction \
  Muat.ClassicalGeometry.tanh_two_probe_synthesis \
  Muat.ClassicalGeometry.silu_two_probe_synthesis \
  Muat.ClassicalGeometry.gelu_two_probe_synthesis \
  Muat.ClassicalGeometry.softmax_attention_two_probe_synthesis \
  Muat.ClassicalGeometry.affine_selection_iff

echo ""
echo "=== Step 2: Build and audit QuadraticWidth (Lean 4.28.0) ==="
(
  cd "$QUAD_DIR"
  if [ ! -d ".lake/packages/mathlib/.lake/build/lib/Mathlib" ]; then
    lake exe cache get || echo "Note: lake exe cache get unavailable; continuing with lake build."
  fi
  lake build QuadraticWidth

  set +e
  lake env lean Audit.lean >"$TMP_DIR/quad_axioms.txt" 2>&1
  rc=$?
  set -e
  if [ "$rc" -ne 0 ]; then
    cat "$TMP_DIR/quad_axioms.txt" >&2
    exit "$rc"
  fi
)

check_axioms "QuadraticWidth" "$TMP_DIR/quad_axioms.txt" \
  SphereOddDegree.borsuk_ulam \
  Muat.QuadraticWidth.observation_radius \
  Muat.QuadraticWidth.representation_radius \
  Muat.QuadraticWidth.selection_radius \
  Muat.QuadraticWidth.killed_on_slice \
  Muat.QuadraticWidth.small_output_near_zero

echo ""
echo "=== Step 3: Compile and audit all 6 paper supplements (Lean 4.28.0, -DwarningAsError=true) ==="
(
  cd "$QUAD_DIR"
  BUILD_DIR="$QUAD_DIR/.lake/build/paper1"
  mkdir -p "$BUILD_DIR"

  lake env sh -eu -c '
    proofs="$1"
    build="$2"
    export LEAN_PATH="$build:${LEAN_PATH:-}"
    for module in ScalarWidth SmoothWidth Comparison Substitution NoiseWidth ActivationWidth
    do
      echo "Compiling $module.lean..."
      lean -j1 -DwarningAsError=true -R "$proofs" -o "$build/$module.olean" "$proofs/$module.lean"
    done
  ' _ "$PROOFS_DIR" "$BUILD_DIR"

  cat >"$TMP_DIR/AuditSupplements.lean" <<'LEAN'
import ScalarWidth
import SmoothWidth
import Comparison
import Substitution
import NoiseWidth
import ActivationWidth

#print axioms Muat.QuadraticWidth.SideInformation.exact_threshold
#print axioms Muat.QuadraticWidth.SideInformation.SmoothWidth.D_exact
#print axioms Muat.Comparison.comparison
#print axioms Muat.Substitution.increase_le_copy
#print axioms Muat.Substitution.increase_eq_copy
#print axioms Muat.QuadraticWidth.SideInformation.Noise.exact_threshold_ball
#print axioms Muat.QuadraticWidth.SideInformation.Noise.singular_threshold
#print axioms Muat.ActivationWidth.monotone_width_lower
#print axioms Muat.ActivationWidth.monotone_width_const_half
#print axioms Muat.ActivationWidth.relu_width_exact
#print axioms Muat.ActivationWidth.ffn_width_lower
#print axioms Muat.ActivationWidth.gelu_width_approx
LEAN

  set +e
  lake env sh -eu -c '
    build="$1"
    audit="$2"
    export LEAN_PATH="$build:${LEAN_PATH:-}"
    lean "$audit"
  ' _ "$BUILD_DIR" "$TMP_DIR/AuditSupplements.lean" >"$TMP_DIR/supp_axioms.txt" 2>&1
  rc=$?
  set -e
  if [ "$rc" -ne 0 ]; then
    cat "$TMP_DIR/supp_axioms.txt" >&2
    exit "$rc"
  fi
)

check_axioms "Paper Supplements" "$TMP_DIR/supp_axioms.txt" \
  Muat.QuadraticWidth.SideInformation.exact_threshold \
  Muat.QuadraticWidth.SideInformation.SmoothWidth.D_exact \
  Muat.Comparison.comparison \
  Muat.Substitution.increase_le_copy \
  Muat.Substitution.increase_eq_copy \
  Muat.QuadraticWidth.SideInformation.Noise.exact_threshold_ball \
  Muat.QuadraticWidth.SideInformation.Noise.singular_threshold \
  Muat.ActivationWidth.monotone_width_lower \
  Muat.ActivationWidth.monotone_width_const_half \
  Muat.ActivationWidth.relu_width_exact \
  Muat.ActivationWidth.ffn_width_lower \
  Muat.ActivationWidth.gelu_width_approx

echo ""
echo "All Lean proofs verified with zero sorrys and standard axioms only."
