import Mathlib.Topology.ContinuousMap.Bounded.Basic
import Mathlib.Tactic
import Mathlib.Topology.MetricSpace.Pseudo.Constructions

namespace Muat.ClassicalGeometry

open Set

/-- Uniform approximation of continuous weight maps by a specified decoder class. -/
def UniformDecoderDense {K W : Type*} [TopologicalSpace K] [PseudoMetricSpace W]
    (D : Set (K → W)) : Prop :=
  ∀ w : K → W, Continuous w → ∀ δ : ℝ, 0 < δ →
    ∃ H ∈ D, ∀ z, dist (H z) (w z) < δ

/-- The input type can itself be a subtype restricting the evaluation domain. -/
theorem realization_lipschitz_transfer {W X : Type*} [PseudoMetricSpace W]
    (R : W → X → ℝ) (B : Set W) {L : ℝ} (hL : 0 ≤ L)
    (hlip : ∀ u ∈ B, ∀ v ∈ B, ∀ x, |R u x - R v x| ≤ L * dist u v)
    {u v : W} (hu : u ∈ B) (hv : v ∈ B) :
    (⨆ x, |R u x - R v x|) ≤ L * dist u v :=
  Real.iSup_le (hlip u hu v hv) (mul_nonneg hL dist_nonneg)

/-- A uniform receiver modulus around the exact weights transfers density to synthesis.
The index j can contain both a subject and its request. -/
theorem decoder_pullback_synthesis {J K W X : Type*} [TopologicalSpace K]
    [PseudoMetricSpace W] {D : Set (K → W)} (dense : UniformDecoderDense D)
    (read : J → K) (w : K → W) (hw : Continuous w)
    (R : W → X → ℝ) (T : J → X → ℝ) (realizes : ∀ j x, R (w (read j)) x = T j x)
    (stable : ∀ e : ℝ, 0 < e → ∃ δ : ℝ, 0 < δ ∧
      ∀ z v, dist v (w z) < δ → ∀ x, |R v x - R (w z) x| ≤ e)
    {ε : ℝ} (hε : 0 < ε) :
    ∃ H ∈ D, (∀ j x, |R (H (read j)) x - T j x| ≤ ε/2) ∧
      (⨆ jx : J × X, |R (H (read jx.1)) jx.2 - T jx.1 jx.2|) < ε := by
  obtain ⟨δ, hδ, hmod⟩ := stable (ε / 2) (half_pos hε)
  obtain ⟨H, hH, happ⟩ := dense w hw δ hδ
  have bound (j : J) (x : X) : |R (H (read j)) x - T j x| ≤ ε/2 := by
    rw [← realizes]
    exact hmod (read j) _ (happ _) x
  exact ⟨H, hH, bound, (Real.iSup_le (fun jx : J × X => bound jx.1 jx.2) (half_pos hε).le).trans_lt
    (half_lt_self hε)⟩

/-- Uniform continuity in the sup metric suffices on a tube around the exact weights. -/
theorem uniform_decoder_pullback {J K W X : Type*} [TopologicalSpace K] [TopologicalSpace X]
    [PseudoMetricSpace W] {D : Set (K → W)} (dense : UniformDecoderDense D)
    (read : J → K) (w : K → W) (hw : Continuous w)
    (R : W → BoundedContinuousFunction X ℝ) (T : J → X → ℝ) (realizes : ∀ j x, R (w (read j)) x = T j x)
    (B : Set W) {ρ : ℝ} (hρ : 0 < ρ) (tube : ∀ z v, dist v (w z) < ρ → v ∈ B)
    (hR : UniformContinuousOn R B) {ε : ℝ} (hε : 0 < ε) :
    ∃ H ∈ D, (∀ j x, |R (H (read j)) x - T j x| ≤ ε/2) ∧
      (⨆ jx : J × X, |R (H (read jx.1)) jx.2 - T jx.1 jx.2|) < ε := by
  apply decoder_pullback_synthesis dense read w hw (fun v x => R v x) T realizes _ hε
  intro e he
  obtain ⟨δ, hδ, hmod⟩ := Metric.uniformContinuousOn_iff.mp hR e he
  refine ⟨min ρ δ, lt_min hρ hδ, ?_⟩
  intro z v hv x
  have h := hmod v (tube z v (lt_of_lt_of_le hv (min_le_left ..)))
    (w z) (tube z _ (by simpa using hρ)) (lt_of_lt_of_le hv (min_le_right ..))
  rw [← Real.dist_eq]
  exact (BoundedContinuousFunction.dist_coe_le_dist x).trans h.le

/-- The positive tube radius places every approximating weight inside the region
where the Lipschitz estimate holds, including when the exact weights meet a box face. -/
theorem lipschitz_decoder_pullback {J K W X : Type*} [TopologicalSpace K]
    [PseudoMetricSpace W] {D : Set (K → W)} (dense : UniformDecoderDense D)
    (read : J → K) (w : K → W) (hw : Continuous w)
    (R : W → X → ℝ) (T : J → X → ℝ) (realizes : ∀ j x, R (w (read j)) x = T j x)
    (B : Set W) {ρ L : ℝ} (hρ : 0 < ρ) (hL : 0 ≤ L)
    (tube : ∀ z v, dist v (w z) < ρ → v ∈ B)
    (hlip : ∀ u ∈ B, ∀ v ∈ B, ∀ x, |R u x - R v x| ≤ L * dist u v)
    {ε : ℝ} (hε : 0 < ε) :
    ∃ H ∈ D, (∀ j x, |R (H (read j)) x - T j x| ≤ ε/2) ∧
      (⨆ jx : J × X, |R (H (read jx.1)) jx.2 - T jx.1 jx.2|) < ε := by
  apply decoder_pullback_synthesis dense read w hw R T realizes _ hε
  intro e he
  have hLp : 0 < L + 1 := by linarith
  refine ⟨min ρ (e / (L + 1)), lt_min hρ (div_pos he hLp), ?_⟩
  intro z v hv x
  have hwB := tube z (w z) (by simpa using hρ)
  have hh := hlip v (tube z v (lt_of_lt_of_le hv (min_le_left ..))) (w z) hwB x
  have h := (lt_div_iff₀ hLp).mp (lt_of_lt_of_le hv (min_le_right ..))
  linarith only [hh, h, dist_nonneg (x := v) (y := w z), mul_comm L (dist v (w z))]

abbrev ScalarWeights := ℝ × ℝ

/-- The two real coordinates use the product (maximum) distance. -/
def weightBox (A B : ℝ) : Set ScalarWeights := {w | |w.1| ≤ A ∧ |w.2| ≤ B}

def scalarUnit (σ : ℝ → ℝ) (w : ScalarWeights) (x : ℝ) := w.1 * σ (w.2 * x)

/-- A bounded scalar activation and its local slope give a uniform weight estimate. -/
theorem scalar_unit_box_transfer (σ : ℝ → ℝ) {A B M U S : ℝ}
    (hA : 0 ≤ A) (hS : 0 ≤ S)
    (bounded : ∀ t, |t| ≤ B*M → |σ t| ≤ U)
    (slope : ∀ r t, |r| ≤ B*M → |t| ≤ B*M → |σ r - σ t| ≤ S * |r-t|)
    {u v : ScalarWeights} (hu : u ∈ weightBox A B) (hv : v ∈ weightBox A B)
    {x : ℝ} (hx : |x| ≤ M) :
    |scalarUnit σ u x - scalarUnit σ v x| ≤ (U + A*S*M) * dist u v := by
  have hb (b : ℝ) (h : |b| ≤ B) : |b*x| ≤ B*M := by
    rw [abs_mul]; exact mul_le_mul h hx (abs_nonneg _) (le_trans (abs_nonneg _) h)
  have h₁ : |u.1-v.1| ≤ dist u v := by
    rw [Prod.dist_eq, ← Real.dist_eq]; exact le_max_left ..
  have h₂ : |u.2-v.2| ≤ dist u v := by
    rw [Prod.dist_eq, ← Real.dist_eq]; exact le_max_right ..
  have hd : |u.2*x-v.2*x| ≤ dist u v * M := by
    rw [← sub_mul, abs_mul]; exact mul_le_mul h₂ hx (abs_nonneg _) dist_nonneg
  have hact := (slope _ _ (hb _ hu.2) (hb _ hv.2)).trans (mul_le_mul_of_nonneg_left hd hS)
  unfold scalarUnit
  calc
    _ = |(u.1-v.1)*σ (u.2*x) + v.1*(σ (u.2*x)-σ (v.2*x))| := by congr 1; ring
    _ ≤ _ := abs_add_le ..
    _ ≤ dist u v * U + A * (S * (dist u v * M)) := by
      rw [abs_mul, abs_mul]
      exact add_le_add (mul_le_mul h₁ (bounded _ (hb _ hu.2)) (abs_nonneg _) dist_nonneg)
        (mul_le_mul hv.1 hact (abs_nonneg _) hA)
    _ = _ := by ring

/-- The image subtype gives a decoder exactly the admissible probe observations. -/
abbrev ProbeRequests (probe : ScalarWeights → ScalarWeights) (P : Set ScalarWeights)
    (Q : Type*) := (probe '' P) × Q

def observeRequest {Q : Type*} (probe : ScalarWeights → ScalarWeights)
    {P : Set ScalarWeights} (j : P × Q) : ProbeRequests probe P Q :=
  (⟨probe j.1, ⟨j.1, j.1.property, rfl⟩⟩, j.2)

/-- Lift an ambient inverse to the admissible parameter set. -/
def recoverWeights {probe inv : ScalarWeights → ScalarWeights} {P : Set ScalarWeights}
    (left : ∀ w ∈ P, inv (probe w) = w) (y : probe '' P) : P :=
  ⟨inv y, by obtain ⟨w, hw, he⟩ := y.property; rw [← he, left w hw]; exact hw⟩

theorem recovered_section_continuous {Q : Type*} [TopologicalSpace Q]
    {probe inv : ScalarWeights → ScalarWeights} {P : Set ScalarWeights}
    (left : ∀ w ∈ P, inv (probe w) = w) (regular : ∀ w ∈ P, ContinuousAt inv (probe w))
    (F : P × Q → ScalarWeights) (hF : Continuous F) :
    Continuous (fun z : ProbeRequests probe P Q => F (recoverWeights left z.1, z.2)) := by
  have hc : Continuous (recoverWeights left) := by
    apply Continuous.subtype_mk
    apply continuous_iff_continuousAt.mpr
    intro y
    obtain ⟨w, hw, he⟩ := y.property
    exact (he ▸ regular w hw).comp continuous_subtype_val.continuousAt
  exact hF.comp ((hc.comp continuous_fst).prod_mk continuous_snd)

/-- Every point less than one unit from the exact output box lies in its enlarged box. -/
private theorem weightBox_tube {w v : ScalarWeights} {A B : ℝ}
    (hw : w ∈ weightBox A B) (hv : dist v w < 1) : v ∈ weightBox (A+1) (B+1) := by
  rw [Prod.dist_eq, max_lt_iff, Real.dist_eq, Real.dist_eq] at hv
  constructor
  · have h := abs_add_le (v.1-w.1) w.1
    rw [sub_add_cancel] at h
    linarith [hw.1, hv.1]
  · have h := abs_add_le (v.2-w.2) w.2
    rw [sub_add_cancel] at h
    linarith [hw.2, hv.2]

/-- Synthesis is uniform over admissible subjects, requests, and bounded inputs.
The decoder sees the readout and request, while the target uses the actual subject. -/
def SynthesizesScalarFamily {Q : Type*} (σ : ℝ → ℝ)
    (probe : ScalarWeights → ScalarWeights) (P : Set ScalarWeights)
    (F : P × Q → ScalarWeights) (M : ℝ) (D : Set (ProbeRequests probe P Q → ScalarWeights)) :
    Prop :=
  ∀ ε : ℝ, 0 < ε → ∃ H ∈ D,
    (∀ j (x : {x : ℝ // |x| ≤ M}),
      |scalarUnit σ (H (observeRequest probe j)) x - scalarUnit σ (F j) x| ≤ ε/2) ∧
    (⨆ jx : (P × Q) × {x : ℝ // |x| ≤ M},
      |scalarUnit σ (H (observeRequest probe jx.1)) jx.2 -
       scalarUnit σ (F jx.1) jx.2|) < ε

/-- Assemble an exact two-probe inverse, a continuous parameter transform and a
receiver estimate on the enlarged output box. Compact source boxes are a special case. -/
theorem two_probe_decoder_synthesis {Q : Type*} [TopologicalSpace Q] (σ : ℝ → ℝ)
    {probe inv : ScalarWeights → ScalarWeights} {P : Set ScalarWeights}
    (left : ∀ w ∈ P, inv (probe w) = w) (regular : ∀ w ∈ P, ContinuousAt inv (probe w))
    {F : P × Q → ScalarWeights} (hF : Continuous F)
    {A B M L : ℝ} (bounded : ∀ j, F j ∈ weightBox A B) (hL : 0 ≤ L)
    (hlip : ∀ u ∈ weightBox (A+1) (B+1), ∀ v ∈ weightBox (A+1) (B+1),
      ∀ x : ℝ, |x| ≤ M → |scalarUnit σ u x - scalarUnit σ v x| ≤ L * dist u v)
    {D : Set (ProbeRequests probe P Q → ScalarWeights)} (dense : UniformDecoderDense D) :
    SynthesizesScalarFamily σ probe P F M D := by
  let sectionW (z : ProbeRequests probe P Q) := F (recoverWeights left z.1, z.2)
  have exactW (j : P × Q) : sectionW (observeRequest probe j) = F j := by
    have h : recoverWeights left (observeRequest probe j).1 = j.1 :=
      Subtype.ext (left _ j.1.property)
    change F (_, j.2) = F j
    rw [h]
  intro ε hε
  apply lipschitz_decoder_pullback dense (observeRequest probe) sectionW
    (recovered_section_continuous left regular F hF)
    (fun w (x : {x : ℝ // |x| ≤ M}) => scalarUnit σ w x)
    (fun j x => scalarUnit σ (F j) x)
    (fun j x => by rw [exactW]) (weightBox (A+1) (B+1)) zero_lt_one hL _ _ hε
  · intro z v hv
    exact weightBox_tube (bounded (recoverWeights left z.1, z.2)) hv
  · intro u hu v hv x
    exact hlip u hu v hv x x.property

end Muat.ClassicalGeometry
