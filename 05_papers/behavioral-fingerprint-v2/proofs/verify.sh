#!/usr/bin/env bash
set -euo pipefail

# Ensure elan is on PATH when installed in the standard user location.
if [ -d "$HOME/.elan/bin" ]; then
  export PATH="$HOME/.elan/bin:$PATH"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
B_THEORY="$REPO_ROOT/01_foundations/B_theory"
QW_DIR="$B_THEORY/QuadraticWidth"

audit_axioms() {
  local label="$1"
  local expected_csv="$2"
  local output="$3"

  printf '%s\n' "$output"
  python3 - "$label" "$expected_csv" "$output" <<'PY'
import re
import sys

label, expected_csv, text = sys.argv[1], sys.argv[2], sys.argv[3]
expected = [x.strip() for x in expected_csv.split(",") if x.strip()]
allowed = {"propext", "Classical.choice", "Quot.sound"}

found = {}
for m in re.finditer(r"'([^']+)' depends on axioms: \[([^\]]*)\]", text, re.DOTALL):
    name = m.group(1)
    axioms = [a.strip() for a in m.group(2).split(",") if a.strip()]
    found[name] = axioms
for m in re.finditer(r"'([^']+)' does not depend on any axioms", text):
    found[m.group(1)] = []

errors = []
if "sorryAx" in text:
    errors.append("Detected sorryAx in axiom output!")

for name, axioms in found.items():
    bad = [a for a in axioms if a not in allowed]
    if bad:
        errors.append(f"{name}: disallowed axioms {bad}")

for exp in expected:
    if exp not in found:
        errors.append(f"Missing expected declaration in axiom audit: {exp}")

if errors:
    print(f"[FAIL] {label}:", file=sys.stderr)
    for err in errors:
        print(f"  - {err}", file=sys.stderr)
    sys.exit(1)

print(f"[OK] {label}: verified {len(expected)} declaration(s), zero sorryAx, only standard Lean axioms.")
PY
}

echo "=== [1/3] Building and auditing ClassicalGeometry (Lean 4.16.0) ==="
(
  cd "$B_THEORY"
  # Lean 4.16.0's bundled ld64.lld omits SG_READ_ONLY on __DATA_CONST, which
  # newer macOS dyld rejects when linking mathlib's `cache` helper binary.
  if [ "$(uname -s)" = "Darwin" ] && [ -z "${LEAN_CC:-}" ] && [ -x /usr/bin/clang ]; then
    TMP_CC_DIR="$(mktemp -d)"
    trap 'rm -rf "$TMP_CC_DIR"' EXIT
    LEAN_PREFIX="$(lean --print-prefix)"
    cat >"$TMP_CC_DIR/lean-cc.sh" <<EOF
#!/usr/bin/env bash
exec /usr/bin/clang -I"$LEAN_PREFIX/include" -L"$LEAN_PREFIX/lib" "\$@"
EOF
    chmod +x "$TMP_CC_DIR/lean-cc.sh"
    export LEAN_CC="$TMP_CC_DIR/lean-cc.sh"
    if [ -x ".lake/packages/mathlib/.lake/build/bin/cache" ] && ! ".lake/packages/mathlib/.lake/build/bin/cache" --help >/dev/null 2>&1; then
      rm -f ".lake/packages/mathlib/.lake/build/bin/cache"
    fi
  fi
  lake exe cache get
  lake build ClassicalGeometry
  CG_AUDIT_OUT="$(lake env lean --stdin <<'LEAN'
import ClassicalGeometry

#print axioms Muat.ClassicalGeometry.behavioral_quotient_descent
#print axioms Muat.ClassicalGeometry.behavioral_readout_unique
#print axioms Muat.ClassicalGeometry.probe_nerve_factor_iff
#print axioms Muat.ClassicalGeometry.probe_nerve_faithful_iff
#print axioms Muat.ClassicalGeometry.yoneda_identity_bijection
#print axioms Muat.ClassicalGeometry.exists_lipschitz_predictor_iff
#print axioms Muat.ClassicalGeometry.optimal_lipschitz_radius
#print axioms Muat.ClassicalGeometry.fixed_panel_synthesis_iff
#print axioms Muat.ClassicalGeometry.kan_envelopes_bracket
#print axioms Muat.ClassicalGeometry.kan_midpoint_minimax_optimal
#print axioms Muat.ClassicalGeometry.compact_metric_family_finite_panel
#print axioms Muat.ClassicalGeometry.compact_family_finite_panel
#print axioms Muat.ClassicalGeometry.net_probe_resolution
#print axioms Muat.ClassicalGeometry.noisy_net_fiber_diameter
#print axioms Muat.ClassicalGeometry.gh_of_aligned_anchors
#print axioms Muat.ClassicalGeometry.binary_transcript_capacity
#print axioms Muat.ClassicalGeometry.fixed_mixture_iff
#print axioms Muat.ClassicalGeometry.finite_mixtures_iff
#print axioms Muat.ClassicalGeometry.quadratic_three_probe_identifiability
#print axioms Muat.ClassicalGeometry.quadratic_circle_monodromy_obstruction
#print axioms Muat.ClassicalGeometry.quadratic_three_unit_exact_bypass
#print axioms Muat.ClassicalGeometry.tanh_two_probe_synthesis
#print axioms Muat.ClassicalGeometry.silu_two_probe_synthesis
#print axioms Muat.ClassicalGeometry.gelu_two_probe_synthesis
#print axioms Muat.ClassicalGeometry.softmax_attention_two_probe_synthesis
#print axioms Muat.ClassicalGeometry.convex_selection_iff
#print axioms Muat.ClassicalGeometry.affine_selection_iff
LEAN
)"
  audit_axioms "ClassicalGeometry" \
    "Muat.ClassicalGeometry.behavioral_quotient_descent,Muat.ClassicalGeometry.behavioral_readout_unique,Muat.ClassicalGeometry.probe_nerve_factor_iff,Muat.ClassicalGeometry.probe_nerve_faithful_iff,Muat.ClassicalGeometry.yoneda_identity_bijection,Muat.ClassicalGeometry.exists_lipschitz_predictor_iff,Muat.ClassicalGeometry.optimal_lipschitz_radius,Muat.ClassicalGeometry.fixed_panel_synthesis_iff,Muat.ClassicalGeometry.kan_envelopes_bracket,Muat.ClassicalGeometry.kan_midpoint_minimax_optimal,Muat.ClassicalGeometry.compact_metric_family_finite_panel,Muat.ClassicalGeometry.compact_family_finite_panel,Muat.ClassicalGeometry.net_probe_resolution,Muat.ClassicalGeometry.noisy_net_fiber_diameter,Muat.ClassicalGeometry.gh_of_aligned_anchors,Muat.ClassicalGeometry.binary_transcript_capacity,Muat.ClassicalGeometry.fixed_mixture_iff,Muat.ClassicalGeometry.finite_mixtures_iff,Muat.ClassicalGeometry.quadratic_three_probe_identifiability,Muat.ClassicalGeometry.quadratic_circle_monodromy_obstruction,Muat.ClassicalGeometry.quadratic_three_unit_exact_bypass,Muat.ClassicalGeometry.tanh_two_probe_synthesis,Muat.ClassicalGeometry.silu_two_probe_synthesis,Muat.ClassicalGeometry.gelu_two_probe_synthesis,Muat.ClassicalGeometry.softmax_attention_two_probe_synthesis,Muat.ClassicalGeometry.convex_selection_iff,Muat.ClassicalGeometry.affine_selection_iff" \
    "$CG_AUDIT_OUT"
)

echo "=== [2/3] Building and auditing QuadraticWidth (Lean 4.28.0) ==="
(
  cd "$QW_DIR"
  lake exe cache get
  lake build QuadraticWidth
  QW_AUDIT_OUT="$(lake env lean Audit.lean)"
  audit_axioms "QuadraticWidth" \
    "SphereOddDegree.borsuk_ulam,Muat.QuadraticWidth.observation_radius,Muat.QuadraticWidth.representation_radius,Muat.QuadraticWidth.selection_radius,Muat.QuadraticWidth.killed_on_slice,Muat.QuadraticWidth.small_output_near_zero" \
    "$QW_AUDIT_OUT"
)

echo "=== [3/3] Compiling and auditing paper supplements (Lean 4.28.0) ==="
(
  cd "$QW_DIR"
  BUILD_DIR="$QW_DIR/.lake/build/paper1"
  mkdir -p "$BUILD_DIR"
  SUPP_AUDIT_OUT="$(lake env sh -eu -c '
    proofs="$1"
    build="$2"
    export LEAN_PATH="$build:${LEAN_PATH:-}"
    for module in ScalarWidth SmoothWidth Comparison Substitution NoiseWidth
    do
      lean -j1 -DwarningAsError=true -R "$proofs" -o "$build/$module.olean" "$proofs/$module.lean"
    done
    lean --stdin <<'\''LEAN'\''
import ScalarWidth
import SmoothWidth
import Comparison
import Substitution
import NoiseWidth

#print axioms Muat.QuadraticWidth.SideInformation.exact_threshold
#print axioms Muat.QuadraticWidth.SideInformation.SmoothWidth.D_exact
#print axioms Muat.Comparison.comparison
#print axioms Muat.Substitution.increase_le_copy
#print axioms Muat.Substitution.increase_eq_copy
#print axioms Muat.QuadraticWidth.SideInformation.Noise.exact_threshold_ball
#print axioms Muat.QuadraticWidth.SideInformation.Noise.singular_threshold
LEAN
  ' _ "$SCRIPT_DIR" "$BUILD_DIR")"
  audit_axioms "Paper supplements" \
    "Muat.QuadraticWidth.SideInformation.exact_threshold,Muat.QuadraticWidth.SideInformation.SmoothWidth.D_exact,Muat.Comparison.comparison,Muat.Substitution.increase_le_copy,Muat.Substitution.increase_eq_copy,Muat.QuadraticWidth.SideInformation.Noise.exact_threshold_ball,Muat.QuadraticWidth.SideInformation.Noise.singular_threshold" \
    "$SUPP_AUDIT_OUT"
)

echo "=== All Lean 4 builds and axiom audits passed ==="
