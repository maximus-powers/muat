import ClassicalGeometry.DecoderTransfer
import ClassicalGeometry.TanhReadout
import ClassicalGeometry.SiluReadout
import ClassicalGeometry.GeluReadout

namespace Muat.ClassicalGeometry

open Set

/-- Evaluate the realized scalar network at two specified external inputs. -/
def unitPanel (σ : ℝ → ℝ) (p₁ p₂ : ℝ) (w : ScalarWeights) : ScalarWeights :=
  (scalarUnit σ w p₁, scalarUnit σ w p₂)

/-- The scalar unit evaluated at the fixed inputs 1 and 2. -/
noncomputable def tanhPanel (w : ScalarWeights) : ScalarWeights := tanhReadings w.1 w.2

theorem tanh_panel_evaluations (w : ScalarWeights) :
    tanhPanel w = unitPanel Real.tanh 1 2 w := by
  simp [tanhPanel, tanhReadings, unitPanel, scalarUnit, mul_comm w.2]

theorem silu_panel_evaluations (w : ScalarWeights) :
    siluReadout w = unitPanel silu 1 (-1) w := by
  simp [siluReadout, unitPanel, scalarUnit]

theorem tanh_receiver_box_lipschitz {A B M : ℝ} (hA : 0 ≤ A)
    {u v : ScalarWeights} (hu : u ∈ weightBox A B) (hv : v ∈ weightBox A B)
    {x : ℝ} (hx : |x| ≤ M) :
    |scalarUnit Real.tanh u x - scalarUnit Real.tanh v x| ≤ (1 + A*M) * dist u v := by
  simpa using scalar_unit_box_transfer Real.tanh hA zero_le_one (U := 1)
    (fun t _ => tanh_abs_le_one t) (fun r t _ _ => by simpa using tanh_abs_sub_le r t) hu hv hx

theorem silu_receiver_box_lipschitz {A B M : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B) (hM : 0 ≤ M)
    {u v : ScalarWeights} (hu : u ∈ weightBox A B) (hv : v ∈ weightBox A B)
    {x : ℝ} (hx : |x| ≤ M) :
    |scalarUnit silu u x - scalarUnit silu v x| ≤
      (B*M + A*(1+B*M/4)*M) * dist u v :=
  scalar_unit_box_transfer silu hA (by positivity : 0 ≤ 1+B*M/4)
    (fun t ht => (silu_abs_le t).trans ht) (fun _ _ => silu_lipschitz_on_box) hu hv hx

private theorem compact_transform_box {Y : Type*} [TopologicalSpace Y] [CompactSpace Y]
    {F : Y → ScalarWeights} (hF : Continuous F) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ y, F y ∈ weightBox C C := by
  obtain ⟨C, hC, hb⟩ := (isCompact_range hF).isBounded.exists_pos_norm_le
  refine ⟨C, hC.le, fun y => ?_⟩
  have h := hb (F y) (mem_range_self y)
  simpa [weightBox, Prod.norm_def, Real.norm_eq_abs] using h

/-- Each request may transform both recovered coordinates. Only the source branch
must be positive; the target weights may have either sign. -/
theorem tanh_two_probe_synthesis {Q : Type*} [TopologicalSpace Q] [CompactSpace Q]
    {P : Set ScalarWeights} [CompactSpace P]
    (positive : ∀ w ∈ P, 0 < w.1 ∧ 0 < w.2)
    {F : P × Q → ScalarWeights} (hF : Continuous F) {M : ℝ} (hM : 0 ≤ M)
    {D : Set (ProbeRequests tanhPanel P Q → ScalarWeights)} (dense : UniformDecoderDense D) :
    SynthesizesScalarFamily Real.tanh tanhPanel P F M D := by
  obtain ⟨C, hC, bounded⟩ := compact_transform_box hF
  apply two_probe_decoder_synthesis Real.tanh (inv := tanhWeights) _ _ hF bounded
    (L := 1+(C+1)*M) (by positivity) _ dense
  · intro w hw; exact tanh_two_probe_inverse (positive w hw).1 (positive w hw).2
  · intro w hw; exact tanh_weights_continuousAt (positive w hw).1 (positive w hw).2
  · intro u hu v hv x hx; exact tanh_receiver_box_lipschitz (by positivity) hu hv hx

/-- The signed SiLU branch requires only that neither source coordinate vanish. -/
theorem silu_two_probe_synthesis {Q : Type*} [TopologicalSpace Q] [CompactSpace Q]
    {P : Set ScalarWeights} [CompactSpace P]
    (nz : ∀ w ∈ P, w.1 ≠ 0 ∧ w.2 ≠ 0)
    {F : P × Q → ScalarWeights} (hF : Continuous F) {M : ℝ} (hM : 0 ≤ M)
    {D : Set (ProbeRequests siluReadout P Q → ScalarWeights)} (dense : UniformDecoderDense D) :
    SynthesizesScalarFamily silu siluReadout P F M D := by
  obtain ⟨C, hC, bounded⟩ := compact_transform_box hF
  apply two_probe_decoder_synthesis silu (inv := siluInverse) _ _ hF bounded
    (L := (C+1)*M+(C+1)*(1+(C+1)*M/4)*M) (by positivity) _ dense
  · intro w hw; exact silu_inverse_readout (nz w hw).1 (nz w hw).2
  · intro w hw; exact silu_inverse_continuousAt (nz w hw).1 (nz w hw).2
  · intro u hu v hv x hx; exact silu_receiver_box_lipschitz (by positivity) (by positivity) hM hu hv hx

noncomputable def geluPanel (w : ScalarWeights) : ScalarWeights :=
  (w.1 * gelu w.2, w.1 * gelu (-w.2))

theorem gelu_panel_evaluations (w : ScalarWeights) :
    geluPanel w = unitPanel gelu 1 (-1) w := by
  simp [geluPanel, unitPanel, scalarUnit]

theorem gelu_receiver_box_lipschitz {A B M : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B) (hM : 0 ≤ M)
    {u v : ScalarWeights} (hu : u ∈ weightBox A B) (hv : v ∈ weightBox A B)
    {x : ℝ} (hx : |x| ≤ M) :
    |scalarUnit gelu u x - scalarUnit gelu v x| ≤
      (B*M + A*(1+B*M)*M) * dist u v :=
  scalar_unit_box_transfer gelu hA (by positivity : 0 ≤ 1+B*M)
    (fun t ht => (gelu_abs_le t).trans ht) (fun _ _ _ ht => gelu_scalar_lipschitz ht) hu hv hx

theorem gelu_two_probe_synthesis {Q : Type*} [TopologicalSpace Q] [CompactSpace Q]
    {P : Set ScalarWeights} [CompactSpace P]
    (nz : ∀ w ∈ P, w.1 ≠ 0 ∧ w.2 ≠ 0)
    {F : P × Q → ScalarWeights} (hF : Continuous F) {M : ℝ} (hM : 0 ≤ M)
    {D : Set (ProbeRequests geluPanel P Q → ScalarWeights)} (dense : UniformDecoderDense D) :
    SynthesizesScalarFamily gelu geluPanel P F M D := by
  obtain ⟨C, hC, bounded⟩ := compact_transform_box hF
  apply two_probe_decoder_synthesis gelu (inv := geluProbeInverse) _ _ hF bounded
    (L := (C+1)*M+(C+1)*(1+(C+1)*M)*M) (by positivity) _ dense
  · intro w hw; exact gelu_two_probe_inverse (nz w hw).1 (nz w hw).2
  · intro w hw; exact geluProbeInverse_continuousAt (nz w hw).1 (nz w hw).2
  · intro u hu v hv x hx; exact gelu_receiver_box_lipschitz (by positivity) (by positivity) hM hu hv hx

end Muat.ClassicalGeometry
