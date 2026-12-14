import ClassicalGeometry.TanhReadout
import Mathlib.Data.Complex.ExponentialBounds

namespace Muat.ClassicalGeometry

private theorem tanh_exp_ratio (u : ℝ) :
    Real.tanh u = (Real.exp (2 * u) - 1) / (Real.exp (2 * u) + 1) := by
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq, Real.exp_neg,
    two_mul, Real.exp_add]
  have he := Real.exp_pos u
  field_simp

private theorem tanh_probe_difference {u : ℝ} (hu : 0 < u) :
    |Real.tanh (2 * u) - Real.tanh u| ≤ 2 * Real.exp (-(2 * u)) := by
  let r := Real.exp (2 * u)
  have hr : 1 < r := Real.one_lt_exp_iff.mpr (by positivity)
  have hr₀ : 0 < r := zero_lt_one.trans hr
  have hpow : Real.exp (2 * (2 * u)) = r ^ 2 := by
    rw [two_mul, Real.exp_add, sq]
  rw [tanh_exp_ratio, tanh_exp_ratio, hpow, Real.exp_neg]
  change |(r^2-1)/(r^2+1) - (r-1)/(r+1)| ≤ 2 * r⁻¹
  have hr₁ : 0 ≤ r - 1 := sub_nonneg.mpr hr.le
  have hform : (r^2-1)/(r^2+1) - (r-1)/(r+1) =
      2*r*(r-1)/((r^2+1)*(r+1)) := by
    field_simp; ring
  rw [hform, abs_of_nonneg (by positivity), ← div_eq_mul_inv]
  rw [div_le_div_iff₀ (by positivity) hr₀]
  nlinarith [sq_nonneg r]

private theorem tanh_reference_separation :
    (1:ℝ)/5 < Real.tanh 2 - Real.tanh 1 := by
  have h₂lo : (738:ℝ)/100 < Real.exp 2 := by
    rw [show (2:ℝ) = 1+1 by norm_num, Real.exp_add]
    nlinarith [Real.exp_one_gt_d9, sq_nonneg (Real.exp 1 - 2.7182818283)]
  have h₂hi : Real.exp 2 < (74:ℝ)/10 := by
    rw [show (2:ℝ) = 1+1 by norm_num, Real.exp_add]
    nlinarith [mul_self_lt_mul_self (Real.exp_pos 1).le Real.exp_one_lt_d9]
  have h₄ : (54:ℝ) < Real.exp 4 := by
    rw [show (4:ℝ) = 2+2 by norm_num, Real.exp_add]
    nlinarith [sq_nonneg (Real.exp 2 - 738/100)]
  have hA : Real.tanh 1 < (762:ℝ)/1000 := by
    rw [tanh_exp_ratio, mul_one, div_lt_iff₀ (by positivity)]
    linarith
  have hB : (963:ℝ)/1000 < Real.tanh 2 := by
    rw [tanh_exp_ratio, show (2:ℝ)*2 = 4 by norm_num, lt_div_iff₀ (by positivity)]
    linarith
  linarith

/-- The remote evaluation loses exponential resolution while the scale-adapted
evaluation separates the same two functions by a fixed amount. -/
theorem tanh_saturation_ill_conditioning {b p : ℝ} (hb : 0 < b) (hp : 0 < p) :
    |Real.tanh ((2*b)*p) - Real.tanh (b*p)| ≤ 2 * Real.exp (-(2*b*p)) ∧
    (1:ℝ)/5 < Real.tanh ((2*b)*(1/b)) - Real.tanh (b*(1/b)) := by
  constructor
  · simpa only [mul_assoc] using tanh_probe_difference (mul_pos hb hp)
  · simpa only [mul_assoc, mul_one_div_cancel hb.ne', mul_one] using tanh_reference_separation

end Muat.ClassicalGeometry
