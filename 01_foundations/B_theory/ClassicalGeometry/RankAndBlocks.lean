import MuatSynthesis
import Mathlib.Tactic
import Mathlib.Data.Matrix.Mul

namespace Muat.ClassicalGeometry

open scoped BigOperators
open Muat.ProbeTomography Muat.Synthesis

/-- Realization in a fixed finite basis, with a linear readout. -/
def basisReadout {X : Type*} {r : ℕ} (φ : Fin r → X → ℝ) (c : Fin r → ℝ) (x : X) : ℝ :=
  ∑ j, c j * φ j x

/-- Recovery depends on the basis and the conditioning of the measured frame.
The subject parameter type may have arbitrary dimension. -/
theorem low_rank_probe_recovery {X Θ : Type*} {r k : ℕ} (R : Θ → X → ℝ)
    (φ : Fin r → X → ℝ) (p : Fin k → X) (L : Matrix (Fin r) (Fin k) ℝ)
    (hleft : L * (Matrix.of fun (i : Fin k) (j : Fin r) => φ j (p i)) = 1)
    {M Λ e η : ℝ} (he : 0 ≤ e) (hη : 0 ≤ η)
    (hφ : ∀ j x, |φ j x| ≤ M) (hL : ∀ j, ∑ i, |L j i| ≤ Λ)
    (θ : Θ) (c : Fin r → ℝ) (hmodel : ∀ x, |R θ x - basisReadout φ c x| ≤ e)
    (y : Fin k → ℝ) (hobs : ∀ i, |y i - R θ (p i)| ≤ η) (x : X) :
    |basisReadout φ (L.mulVec y) x - R θ x| ≤ e + r * M * Λ * (η + e) := by
  let G : Matrix (Fin k) (Fin r) ℝ := fun i j => φ j (p i)
  have exactCoeffs : L.mulVec (G.mulVec c) = c := by
    rw [Matrix.mulVec_mulVec, show L * G = 1 from hleft, Matrix.one_mulVec]
  have probeErr (i : Fin k) : |y i - G.mulVec c i| ≤ η + e := by
    have hi : G.mulVec c i = basisReadout φ c (p i) := by
      simp [G, Matrix.mulVec, dotProduct, basisReadout, mul_comm]
    rw [hi]
    exact (abs_sub_le _ (R θ (p i)) _).trans (add_le_add (hobs i) (hmodel _))
  have coordErr (j : Fin r) : |L.mulVec y j - c j| ≤ Λ * (η + e) := by
    rw [← congrFun exactCoeffs j, ← Pi.sub_apply, ← Matrix.mulVec_sub]
    change |∑ i, L j i * (y i - G.mulVec c i)| ≤ _
    calc
      _ ≤ ∑ i, |L j i * (y i - G.mulVec c i)| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ i, |L j i| * (η + e) := by
        apply Finset.sum_le_sum; intro i _
        rw [abs_mul]; exact mul_le_mul_of_nonneg_left (probeErr i) (abs_nonneg _)
      _ = (∑ i, |L j i|) * (η + e) := by rw [Finset.sum_mul]
      _ ≤ _ := mul_le_mul_of_nonneg_right (hL j) (add_nonneg hη he)
  have predErr : |basisReadout φ (L.mulVec y) x - basisReadout φ c x| ≤
      r * (Λ * (η + e) * M) := by
    simp only [basisReadout, ← Finset.sum_sub_distrib, ← sub_mul]
    calc
      _ ≤ ∑ j, |(L.mulVec y j - c j) * φ j x| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _j : Fin r, Λ * (η + e) * M := by
        apply Finset.sum_le_sum; intro j _
        rw [abs_mul]
        exact mul_le_mul (coordErr j) (hφ j x) (abs_nonneg _) ((abs_nonneg _).trans (coordErr j))
      _ = _ := by simp
  have h := abs_sub_le (basisReadout φ (L.mulVec y) x) (basisReadout φ c x) (R θ x)
  have herr := hmodel x
  rw [abs_sub_comm] at herr
  linarith only [h, herr, predErr, show (r:ℝ) * (Λ*(η+e)*M) = r*M*Λ*(η+e) by ring]

/-- Read a single block of a two-ray direct sum, with all other block inputs set to zero. -/
theorem two_ray_block_probe {B : ℕ} (α : Fin B → ℝ) (z : Fin B → ℝ × ℝ)
    (j : Fin B) (p : ℝ × ℝ) :
    (∑ i, α i * twoRaySpec (z i) (if i = j then p else (0,0))) =
      α j * twoRaySpec (z j) p := by
  rw [Finset.sum_eq_single j]
  · simp
  · intro i _ hij; simp [hij, twoRaySpec, relu]
  · simp

/-- Division by a nonzero outer coefficient converts raw sum noise into block noise. -/
theorem two_ray_block_normalized_noise {a y t η : ℝ} (ha : a ≠ 0)
    (h : |y - a * t| ≤ η * |a|) : |y / a - t| ≤ η := by
  rw [show y / a - t = (y - a * t) / a by field_simp, abs_div]
  exact (div_le_iff₀ (abs_pos.mpr ha)).mpr h

/-- ReLU gate slots in the two-ray decoder: two clip hinges, one reciprocal spline,
and the two square splines in the product. Affine readouts and skips need no hinge. -/
abbrev TwoRayGate (m : ℕ) :=
  Fin 2 ⊕ (↥(Finset.Ico 1 m) ⊕ Fin 2 × ↥(Finset.Ico 1 (3*m)))

theorem two_ray_parallel_gate_count (B m : ℕ) (hm : 1 ≤ m) :
    Fintype.card (Fin B × TwoRayGate m) = B * (7*m-1) := by
  simp [TwoRayGate]
  omega

/-- Explicit decoder with a clipped probe and the existing reciprocal and product
splines. This identity also accounts for the two clipping gate slots. -/
theorem two_ray_decoder_hinge_form (m : ℕ) (s : ℝ × ℝ) (q : ℝ) :
    twoRayReLUMetaDecoder m s q =
      (1 + q, let t := relu s.2 - relu (s.2 - 1)
              let d := reluRecipSpline m (1 + q)
              d + (reluSquareSpline m (t+d) - reluSquareSpline m (t-d))/4) := by
  have hc : clip01 s.2 = relu s.2 - relu (s.2 - 1) := by
    unfold clip01 relu
    rcases le_or_gt s.2 0 with h | h
    · rw [min_eq_right (by linarith), max_eq_left h, max_eq_left (by linarith)]
      ring
    · rcases le_or_gt s.2 1 with h' | h'
      · rw [min_eq_right h', max_eq_right h.le, max_eq_left (by linarith)]
        ring
      · rw [min_eq_left h'.le, max_eq_right zero_le_one, max_eq_right h.le,
            max_eq_right (by linarith)]
        ring
  simp [twoRayReLUMetaDecoder, hc, reluMulSpline]

/-- Run the same two-probe weight decoder in independent parallel blocks. -/
noncomputable def parallelRayWeights {B : ℕ} (m : ℕ) (s : Fin B → ℝ × ℝ) (q : Fin B → ℝ)
    (j : Fin B) : ℝ × ℝ := twoRayReLUMetaDecoder m (s j) (q j)

/-- Weighted block errors add in the absolute coefficient norm. The noise refers
to per-block readings after normalization, and the first reading may be arbitrary. -/
theorem modular_block_spline_rate {B : ℕ} (α : Fin B → ℝ) (m : ℕ) {η : ℝ}
    (hm : 1 ≤ m) (hη : 0 ≤ η) (z : Fin B → ℝ × ℝ) (hz : ∀ j, z j ∈ UnitSquare)
    (q : Fin B → ℝ) (hq : ∀ j, q j ∈ Set.Icc 0 1)
    (s : Fin B → ℝ × ℝ)
    (hs : ∀ j, |(s j).2 - (twoRayProbes (twoRaySpec (z j))).2| ≤ η)
    (x : Fin B → ℝ × ℝ) (hx : ∀ j, x j ∈ TwoRayDomain) :
    |(∑ j, α j * twoRayGraph (parallelRayWeights m s q j) (x j)) -
     (∑ j, α j * twoRaySpec (q j, (z j).2) (x j))| ≤
      (∑ j, |α j|) * (η + 5 / (4 * (m : ℝ)^2)) := by
  have block (j : Fin B) :
      |twoRayGraph (parallelRayWeights m s q j) (x j) -
       twoRaySpec (q j, (z j).2) (x j)| ≤ η + 5/(4*(m:ℝ)^2) := by
    let t := twoRayProbes (twoRaySpec (z j))
    have h := ((muat_dual_witness_synthesis m η hm hη).1 (z j)
      ((s j).1-t.1) ((s j).2-t.2) (q j) (hz j) (hq j).1 (hq j).2 (hs j)).2.2 (x j) (hx j)
    simpa [parallelRayWeights, t] using h
  rw [← Finset.sum_sub_distrib, Finset.sum_mul]
  simp only [← mul_sub]
  apply (Finset.abs_sum_le_sum_abs _ _).trans
  apply Finset.sum_le_sum
  intro j _
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_left (block j) (abs_nonneg _)

/-- A finite width certificate for a requested error at bounded block weights.
Half the allowed error may be consumed by the normalized observation noise. -/
theorem modular_block_accuracy_budget {B : ℕ} (α : Fin B → ℝ) {ε η : ℝ}
    (hε : 0 < ε) (hη : 0 ≤ η) (hnoise : B * η ≤ ε/2) (hα : ∀ j, |α j| ≤ 1) :
    let t := Real.sqrt (5 * (B:ℝ) / (2 * ε))
    let m := ⌈t⌉₊ + 1
    1 ≤ m ∧ (∑ j, |α j|) * (η + 5 / (4*(m:ℝ)^2)) ≤ ε ∧
      (Fintype.card (Fin B × TwoRayGate m) : ℝ) ≤ 7*(B:ℝ)*(2+t) := by
  intro t m
  have ht : 0 ≤ t := Real.sqrt_nonneg _
  have hm : 1 ≤ m := Nat.le_add_left 1 _
  have hpos : 0 < (m:ℝ) := by exact_mod_cast (show 0 < m by omega)
  have hmc : (m:ℝ) = (⌈t⌉₊:ℝ) + 1 := by simp [m]
  have htm : t ≤ (m:ℝ) := by linarith [Nat.le_ceil t]
  have htSq : t^2 = 5*(B:ℝ)/(2*ε) := Real.sq_sqrt (by positivity)
  have hnum : 5*(B:ℝ) ≤ (m:ℝ)^2*(2*ε) := by
    apply (div_le_iff₀ (by positivity : 0 < 2*ε)).mp
    rw [← htSq]; exact pow_le_pow_left₀ ht htm 2
  have hdisc : (B:ℝ)*(5/(4*(m:ℝ)^2)) ≤ ε/2 := by
    rw [← mul_div_assoc]
    apply (div_le_iff₀ (by positivity)).mpr
    nlinarith only [hnum]
  have hsum : ∑ j, |α j| ≤ (B:ℝ) := by
    calc
      _ ≤ ∑ _j : Fin B, (1:ℝ) := Finset.sum_le_sum fun j _ => hα j
      _ = _ := by simp
  refine ⟨hm, ?_, ?_⟩
  · apply (mul_le_mul_of_nonneg_right hsum (by positivity : 0 ≤ η + 5/(4*(m:ℝ)^2))).trans
    rw [mul_add]; linarith only [hnoise, hdisc]
  · rw [two_ray_parallel_gate_count B m hm, Nat.cast_mul,
        Nat.cast_sub (show 1 ≤ 7*m by omega), Nat.cast_mul, Nat.cast_ofNat, Nat.cast_one]
    have hc := Nat.ceil_lt_add_one ht
    have hu : 7*(m:ℝ) - 1 ≤ 7*(2+t) := by linarith
    calc
      _ ≤ (B:ℝ) * (7*(2+t)) := mul_le_mul_of_nonneg_left hu (Nat.cast_nonneg _)
      _ = _ := by ring

end Muat.ClassicalGeometry
