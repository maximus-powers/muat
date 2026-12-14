import ClassicalGeometry.Kernel
import ClassicalGeometry.RankAndBlocks
import ComputeLeverage
import Mathlib.Data.Nat.Log

namespace Muat.ClassicalGeometry

open scoped BigOperators InnerProductSpace
open Muat.ComputeLeverage Muat.ProbeTomography Muat.Synthesis

/-- Two approximation stages, with both intermediate states in the set on which the
second stage has a uniform error estimate and the exact second map is Lipschitz. -/
theorem cascade_composition_error_bound {X Y Z : Type*} [PseudoMetricSpace Y] [PseudoMetricSpace Z]
    (K₁ : Set X) (K₂ : Set Y) (f f' : X → Y) (g g' : Y → Z) {e₁ e₂ L : ℝ}
    (hL : 0 ≤ L) (hf : Set.MapsTo f K₁ K₂) (hf' : Set.MapsTo f' K₁ K₂)
    (eF : ∀ x ∈ K₁, dist (f' x) (f x) ≤ e₁)
    (eG : ∀ y ∈ K₂, dist (g' y) (g y) ≤ e₂)
    (lip : ∀ y ∈ K₂, ∀ z ∈ K₂, dist (g y) (g z) ≤ L * dist y z) :
    ∀ x ∈ K₁, dist (g' (f' x)) (g (f x)) ≤ e₂ + L * e₁ := by
  intro x hx
  exact (dist_triangle _ (g (f' x)) _).trans
    (add_le_add (eG _ (hf' hx)) ((lip _ (hf' hx) _ (hf hx)).trans
      (mul_le_mul_of_nonneg_left (eF _ hx) hL)))

/-- Translations before and after a nonnegative scalar slope attain the entire bound. -/
theorem cascade_affine_sharpness {e₁ e₂ L : ℝ} (h₁ : 0 ≤ e₁) (h₂ : 0 ≤ e₂) (hL : 0 ≤ L)
    (x : ℝ) : dist (x + e₁) x = e₁ ∧ (∀ y : ℝ, dist (L*y + e₂) (L*y) = e₂) ∧
      (∀ y z : ℝ, dist (L*y) (L*z) = L * dist y z) ∧
      dist (L*(x+e₁)+e₂) (L*x) = e₂ + L*e₁ := by
  simp [Real.dist_eq, abs_of_nonneg h₁, abs_of_nonneg h₂]
  constructor
  · intro y z; rw [← mul_sub, abs_mul, abs_of_nonneg hL]
  · rw [show L*(x+e₁)+e₂-L*x = e₂ + L*e₁ by ring, abs_of_nonneg (by positivity)]

/-- Writing G by its measurement rows, the representer is Gᵀα. Two solutions of the
same data differ by a vector orthogonal to every row, including when rows are dependent. -/
theorem min_norm_probe_interpolant {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {k : ℕ} (row : Fin k → E) (α y : Fin k → ℝ) (w₀ w : E)
    (repr : w₀ = ∑ j, α j • row j)
    (fit₀ : ∀ j, ⟪row j, w₀⟫_ℝ = y j) (fit : ∀ j, ⟪row j, w⟫_ℝ = y j) :
    ‖w‖^2 = ‖w₀‖^2 + ‖w-w₀‖^2 ∧ ‖w₀‖ ≤ ‖w‖ ∧ (‖w₀‖ = ‖w‖ ↔ w = w₀) := by
  have perp : ⟪w₀, w-w₀⟫_ℝ = 0 := by
    calc
      _ = ⟪∑ j, α j • row j, w-w₀⟫_ℝ := congrArg (fun u => ⟪u, w-w₀⟫_ℝ) repr
      _ = 0 := by simp [sum_inner, real_inner_smul_left, inner_sub_right, fit, fit₀]
  have pyth : ‖w‖^2 = ‖w₀‖^2 + ‖w-w₀‖^2 := by
    simpa only [add_sub_cancel, pow_two] using norm_add_sq_eq_norm_sq_add_norm_sq_real perp
  refine ⟨pyth, by nlinarith [norm_nonneg w₀, norm_nonneg w, sq_nonneg ‖w-w₀‖], ?_⟩
  constructor
  · intro h
    rw [h] at pyth
    have hh : ‖w-w₀‖^2 = 0 := by linarith
    exact sub_eq_zero.mp (norm_eq_zero.mp (pow_eq_zero hh))
  · rintro rfl; rfl

/-- The least allowed-output cover cardinality for an accuracy, as a predicate on n.
This avoids assigning an entropy to a behavior set with no finite cover. -/
def IsBehaviorCoverNumber {Y : Type*} [PseudoMetricSpace Y] (targets allowed : Set Y)
    (ε : ℝ) (n : ℕ) : Prop :=
  IsLeast {m : ℕ | ∃ c : Fin m → Y, (∀ i, c i ∈ allowed) ∧
    ∀ t ∈ targets, ∃ i, dist (c i) t ≤ ε} n

/-- Quantized transcripts count possible words, including transcripts of adaptive probes. -/
theorem quantized_probe_cover_bound {X Y : Type*} [PseudoMetricSpace Y]
    {k b n : ℕ} (T : X → Y) (A : Set Y) {ε : ℝ}
    (hn : IsBehaviorCoverNumber (Set.range T) A ε n)
    (S : X → Fin k → Fin b → Bool) (D : (Fin k → Fin b → Bool) → Y)
    (allowed : ∀ z, D z ∈ A) (accurate : ∀ x, dist (D (S x)) (T x) ≤ ε) :
    n ≤ 2 ^ (k*b) := by
  let E := Fintype.equivFin (Fin k → Fin b → Bool)
  have h : n ≤ Fintype.card (Fin k → Fin b → Bool) := hn.2 (by
    refine ⟨fun i => D (E.symm i), fun i => allowed _, ?_⟩
    rintro _ ⟨x,rfl⟩
    exact ⟨E (S x), by simpa using accurate x⟩)
  simpa [← pow_mul, Nat.mul_comm b k] using h

/-- With unrestricted access to the subject, sending the index of a covering center
attains the bit bound. No assertion about implementing that index by fixed probes is needed. -/
theorem unrestricted_bit_budget_iff {X Y : Type*} [PseudoMetricSpace Y] {k b n : ℕ}
    (T : X → Y) (A : Set Y) {ε : ℝ} (hn : IsBehaviorCoverNumber (Set.range T) A ε n)
    (hnpos : 0 < n) :
    (∃ S : X → Fin k → Fin b → Bool, ∃ D : (Fin k → Fin b → Bool) → Y,
      (∀ z, D z ∈ A) ∧ ∀ x, dist (D (S x)) (T x) ≤ ε) ↔ Nat.clog 2 n ≤ k*b := by
  classical
  let Word := Fin k → Fin b → Bool
  let E := Fintype.equivFin Word
  constructor
  · rintro ⟨S,D,ha,hs⟩
    exact (Nat.le_pow_iff_clog_le (by decide : 1 < 2)).mp
      (quantized_probe_cover_bound T A hn S D ha hs)
  intro budget
  have hcard : n ≤ Fintype.card Word := by
    simpa [Word, ← pow_mul, Nat.mul_comm b k] using
      (Nat.le_pow_iff_clog_le (by decide : 1 < 2)).mpr budget
  obtain ⟨c, ha, hc⟩ := hn.1
  choose index hindex using fun x => hc (T x) (Set.mem_range_self x)
  let enc (x : X) := E.symm (Fin.castLE hcard (index x))
  let dec (z : Word) := c (if h : (E z).val < n then ⟨(E z).val,h⟩ else ⟨0,hnpos⟩)
  refine ⟨enc,dec,fun z => ha _,fun x => ?_⟩
  simpa [enc,dec] using hindex x

/-- A lower Lipschitz bound converts coverage of the coordinate directions to a
necessary ratio of latent receiving dimensions. -/
theorem receiving_dimension_ratio {Y : Type*} [PseudoMetricSpace Y] {K N : ℕ}
    (hN : 0 < N) (hK : K ≤ N) (U : (Fin K → ℝ) →ₗ[ℝ] (Fin N → ℝ))
    (R : (Fin N → ℝ) → Y) {α ε : ℝ} (hα : 0 < α)
    (lower : ∀ j c, α*l2Dist (stdBasisVec j) (U c) ≤ dist (R (stdBasisVec j)) (R (U c)))
    (cover : ∀ j, ∃ c, dist (R (stdBasisVec j)) (R (U c)) ≤ ε) :
    1 - (ε/α)^2 ≤ (K:ℝ)/N := by
  obtain ⟨j,hj⟩ := subspace_approximation_floor.2.2.1 hN hK U
  obtain ⟨c,hc⟩ := cover j
  have hd : l2Dist (stdBasisVec j) (U c) ≤ ε/α :=
    (le_div_iff₀ hα).mpr (by simpa [mul_comm] using (lower j c).trans hc)
  have hs : l2Dist (stdBasisVec j) (U c) ^ 2 = l2DistSq (stdBasisVec j) (U c) :=
    Real.sq_sqrt (Finset.sum_nonneg fun i _ => sq_nonneg _)
  have hh := pow_le_pow_left₀ (Real.sqrt_nonneg _) hd 2
  change l2Dist (stdBasisVec j) (U c) ^ 2 ≤ _ at hh
  linarith [hj c]

/-- Three resource statements for their respective model classes: a necessary message
count, a necessary receiver dimension ratio, and a constructive parallel gate budget. -/
theorem meta_scaling_resource_ledger {X Y Z : Type*} [PseudoMetricSpace Y] [PseudoMetricSpace Z]
    {k b n K N B : ℕ} (T : X → Y) (A : Set Y) {ε η α : ℝ} (hε : 0 < ε)
    (hn : IsBehaviorCoverNumber (Set.range T) A ε n)
    (S : X → Fin k → Fin b → Bool) (D : (Fin k → Fin b → Bool) → Y)
    (allowed : ∀ z, D z ∈ A) (accurate : ∀ x, dist (D (S x)) (T x) ≤ ε)
    (hN : 0 < N) (hK : K ≤ N) (U : (Fin K → ℝ) →ₗ[ℝ] (Fin N → ℝ))
    (R : (Fin N → ℝ) → Z) (hα : 0 < α)
    (lower : ∀ j c, α*l2Dist (stdBasisVec j) (U c) ≤ dist (R (stdBasisVec j)) (R (U c)))
    (cover : ∀ j, ∃ c, dist (R (stdBasisVec j)) (R (U c)) ≤ ε)
    (a : Fin B → ℝ) (ha : ∀ j, |a j| ≤ 1) (hη : 0 ≤ η) (noise : B * η ≤ ε/2) :
    Nat.clog 2 n ≤ k*b ∧ 1-(ε/α)^2 ≤ (K:ℝ)/N ∧
    ∃ m : ℕ, 1 ≤ m ∧ Fintype.card (Fin B × Fin 2) = 2*B ∧
      Fintype.card (Fin B × TwoRayGate m) = B*(7*m-1) ∧
      (∑ j, |a j|)*(η+5/(4*(m:ℝ)^2)) ≤ ε ∧
      (Fintype.card (Fin B × TwoRayGate m) : ℝ) ≤ 7*(B:ℝ)*(2+Real.sqrt (5*B/(2*ε))) ∧
      ∀ (z : Fin B → ℝ × ℝ) (q : Fin B → ℝ) (s x : Fin B → ℝ × ℝ),
        (∀ j, z j ∈ UnitSquare) → (∀ j, q j ∈ Set.Icc 0 1) →
        (∀ j, |(s j).2 - (twoRayProbes (twoRaySpec (z j))).2| ≤ η) →
        (∀ j, x j ∈ TwoRayDomain) →
        |(∑ j, a j * twoRayGraph (parallelRayWeights m s q j) (x j)) -
         (∑ j, a j * twoRaySpec (q j, (z j).2) (x j))| ≤ ε := by
  obtain ⟨hm, he, hw⟩ := modular_block_accuracy_budget a hε hη noise ha
  refine ⟨(Nat.le_pow_iff_clog_le (by decide : 1 < 2)).mp
    (quantized_probe_cover_bound T A hn S D allowed accurate),
    receiving_dimension_ratio hN hK U R hα lower cover, _, hm, by simp [Nat.mul_comm],
    two_ray_parallel_gate_count _ _ hm, he, hw, ?_⟩
  intro z q s x hz hq hs hx
  exact (modular_block_spline_rate a _ hm hη z hz q hq s hs x hx).trans he

end Muat.ClassicalGeometry
