import ClassicalGeometry.Activations
import Mathlib.Analysis.Calculus.MeanValue

namespace Muat.ClassicalGeometry

/-- Evaluations of the scalar SiLU unit with weights (amplitude, stretch) at 1 and -1. -/
noncomputable def siluReadout (w : ℝ × ℝ) : ℝ × ℝ :=
  (w.1 * silu w.2, w.1 * silu (-w.2))

/-- Recover the stretch by an output ratio, then recover the amplitude. -/
noncomputable def siluInverse (y : ℝ × ℝ) : ℝ × ℝ :=
  let b := Real.log (-y.1 / y.2)
  ((y.1 - y.2) / b, b)

private theorem silu_exp_form (x : ℝ) :
    silu x = x * Real.exp x / (1 + Real.exp x) := by
  unfold silu
  rw [Real.exp_neg]
  have he := Real.exp_pos x
  have hd : (1 + Real.exp x) ≠ 0 := by positivity
  have hi : (1 + (Real.exp x)⁻¹) ≠ 0 := by positivity
  apply (div_eq_div_iff hi hd).mpr
  field_simp [ne_of_gt he]
  ring

/-- The difference and ratio of the opposite probes determine the product and the stretch. -/
theorem silu_readout_identities {w : ℝ × ℝ} (ha : w.1 ≠ 0) (hb : w.2 ≠ 0) :
    (siluReadout w).1 - (siluReadout w).2 = w.1 * w.2 ∧
    -(siluReadout w).1 / (siluReadout w).2 = Real.exp w.2 := by
  rcases w with ⟨a,b⟩
  change a ≠ 0 at ha
  change b ≠ 0 at hb
  change a * silu b - a * silu (-b) = a*b ∧ -(a*silu b)/(a*silu (-b)) = _
  rw [silu_exp_form b, silu, neg_neg]
  have hd : 1 + Real.exp b ≠ 0 := by positivity
  constructor <;> field_simp [ha, hb, hd] <;> ring

/-- Both signs of each weight are allowed; either zero weight would destroy the ratio. -/
theorem silu_inverse_readout {w : ℝ × ℝ} (ha : w.1 ≠ 0) (hb : w.2 ≠ 0) :
    siluInverse (siluReadout w) = w := by
  obtain ⟨hd, hr⟩ := silu_readout_identities ha hb
  unfold siluInverse
  rw [hd, hr, Real.log_exp]
  simp [hb]

theorem silu_inverse_continuousAt {w : ℝ × ℝ} (ha : w.1 ≠ 0) (hb : w.2 ≠ 0) :
    ContinuousAt siluInverse (siluReadout w) := by
  obtain ⟨_, hr⟩ := silu_readout_identities ha hb
  have hy : (siluReadout w).2 ≠ 0 := by
    change w.1 * (-w.2 / (1 + Real.exp (-(-w.2)))) ≠ 0
    exact mul_ne_zero ha (div_ne_zero (neg_ne_zero.mpr hb) (by positivity))
  have hr' := continuousAt_fst.neg.div continuousAt_snd hy
  have hlog : ContinuousAt (fun y : ℝ × ℝ => Real.log (-y.1 / y.2)) (siluReadout w) :=
    hr'.log (hr.trans_ne (Real.exp_ne_zero _))
  exact ((continuousAt_fst.sub continuousAt_snd).div hlog
    (by simpa only [hr, Real.log_exp] using hb)).prod hlog

theorem silu_abs_le (x : ℝ) : |silu x| ≤ |x| := by
  unfold silu
  have he := Real.exp_pos (-x)
  rw [abs_div, abs_of_pos (show 0 < 1 + Real.exp (-x) by linarith),
    div_le_iff₀ (by linarith)]
  nlinarith [mul_nonneg (abs_nonneg x) he.le]

/-- On a radius-C input interval the sigmoid factor is at most one and its
    derivative is at most one quarter. -/
theorem silu_lipschitz_on_box {x y C : ℝ} (hx : |x| ≤ C) (hy : |y| ≤ C) :
    |silu x - silu y| ≤ (1 + C / 4) * |x - y| := by
  let d (t : ℝ) := 1/(1 + Real.exp (-t)) + t*(Real.exp (-t)/(1 + Real.exp (-t))^2)
  have deriv (t : ℝ) : HasDerivAt silu (d t) t := by
    have h := (hasDerivAt_id t).div
      ((hasDerivAt_const t (1 : ℝ)).add ((hasDerivAt_id t).neg.exp)) (by dsimp; positivity)
    convert h using 1
    dsimp [d]
    field_simp
    ring
  have bound (t : ℝ) (ht : t ∈ Set.Icc (-C) C) : ‖d t‖ ≤ 1 + C / 4 := by
    let e := Real.exp (-t)
    have he : 0 < e := Real.exp_pos _
    have hd : 0 < 1+e := by linarith
    have h₁ : 1/(1+e) ≤ 1 := (div_le_iff₀ hd).mpr (by linarith)
    have h₂ : e/(1+e)^2 ≤ 1/4 := (div_le_iff₀ (sq_pos_of_pos hd)).mpr (by nlinarith [sq_nonneg (1-e)])
    have habs : |t| ≤ C := abs_le.mpr ht
    change |1/(1+e) + t*(e/(1+e)^2)| ≤ 1 + C/4
    calc
      _ ≤ |1/(1+e)| + |t*(e/(1+e)^2)| := abs_add_le _ _
      _ = 1/(1+e) + |t| * (e/(1+e)^2) := by
        rw [abs_mul, abs_of_pos (by positivity : 0 < 1/(1+e)),
          abs_of_pos (by positivity : 0 < e/(1+e)^2)]
      _ ≤ 1 + C/4 := by nlinarith [mul_nonneg (abs_nonneg t) (sub_nonneg.mpr h₂)]
  simpa only [Real.norm_eq_abs] using
    (convex_Icc (-C) C).norm_image_sub_le_of_norm_hasDerivWithin_le
      (fun t _ => (deriv t).hasDerivWithinAt) bound (abs_le.mp hy) (abs_le.mp hx)

end Muat.ClassicalGeometry
