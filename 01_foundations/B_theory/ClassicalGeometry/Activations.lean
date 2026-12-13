import Mathlib.Probability.CDF
import Mathlib.Probability.Distributions.Gaussian
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Tactic

namespace Muat.ClassicalGeometry

section Layer
variable {E F ι : Type*} [AddCommGroup E] [Module ℝ E] [AddCommGroup F] [Module ℝ F]

/-- Negating both linear maps preserves the realized bias-free tanh layer. -/
theorem tanh_layer_sign_flip (W : E →ₗ[ℝ] (ι → ℝ)) (V : (ι → ℝ) →ₗ[ℝ] F) (x : E) :
    (-V) (fun i => Real.tanh ((-W) x i)) = V (fun i => Real.tanh (W x i)) := by
  have h : (fun i => Real.tanh ((-W) x i)) = -(fun i => Real.tanh (W x i)) := by
    funext i
    exact Real.tanh_neg _
  rw [h]
  simp

/-- The parameter midpoint of the two representatives realizes the zero function. -/
theorem tanh_layer_midpoint_zero (W : E →ₗ[ℝ] (ι → ℝ)) (V : (ι → ℝ) →ₗ[ℝ] F) (x : E) :
    ((1 / 2 : ℝ) • (V + -V))
      (fun i => Real.tanh (((1 / 2 : ℝ) • (W + -W)) x i)) = 0 := by
  simp

end Layer

/-- Positive rescaling by two fails even for a single scalar tanh unit. -/
theorem tanh_two_ne_double : Real.tanh 2 ≠ 2 * Real.tanh 1 := by
  have hs : Real.sinh 1 ≠ 0 := Real.sinh_ne_zero.mpr one_ne_zero
  have hc : Real.cosh 1 ≠ 0 := (Real.cosh_pos _).ne'
  have hD : Real.cosh 1 ^ 2 + Real.sinh 1 ^ 2 ≠ 0 := by positivity
  intro h
  rw [show (2 : ℝ) = 2 * 1 by ring, Real.tanh_eq_sinh_div_cosh,
    Real.sinh_two_mul, Real.cosh_two_mul, Real.tanh_eq_sinh_div_cosh] at h
  field_simp [hc, hD] at h
  apply (pow_ne_zero 3 hs)
  nlinarith

/-- The sigmoid linear unit. -/
noncomputable def silu (x : ℝ) : ℝ := x / (1 + Real.exp (-x))

theorem silu_two_ne_double : silu 2 ≠ 2 * silu 1 := by
  apply ne_of_gt
  unfold silu
  rw [← mul_div_assoc]
  norm_num only [mul_one]
  apply (div_lt_div_iff₀ (by positivity) (by positivity)).mpr
  have h : Real.exp (-2) < Real.exp (-1) := Real.exp_lt_exp.mpr (by norm_num)
  linarith

private theorem silu_tail {x : ℝ} (hx : 0 ≤ x) : |silu x - x| ≤ x * Real.exp (-x) := by
  have hp := Real.exp_pos (-x)
  have hd : 0 < 1 + Real.exp (-x) := by linarith
  have e : silu x - x = -(x * Real.exp (-x) / (1 + Real.exp (-x))) := by
    unfold silu
    field_simp
    ring
  rw [e, abs_neg, abs_of_nonneg (by positivity)]
  exact (div_le_iff₀ hd).mpr (by nlinarith [mul_nonneg (mul_nonneg hx hp.le) hp.le])

/-- An exponential right-tail approximation to the identity transfers to the rescaled unit. -/
private theorem scaling_discrepancy {f : ℝ → ℝ} {a x : ℝ} (ha : 0 < a) (hx : 0 ≤ x)
    (h1 : |f x - x| ≤ x * Real.exp (-x))
    (h2 : |f (a * x) - a * x| ≤ (a * x) * Real.exp (-(a * x))) :
    |f (a * x) / a - f x| ≤ (4 / min a 1) * Real.exp (-(min a 1 * x / 2)) := by
  let m := min a 1
  have hm : 0 < m := lt_min ha zero_lt_one
  have hmx : m * x ≤ x := by simpa using mul_le_mul_of_nonneg_right (min_le_right a 1) hx
  have hma : m * x ≤ a * x := mul_le_mul_of_nonneg_right (min_le_left a 1) hx
  have h2' : |f (a * x) / a - x| ≤ x * Real.exp (-(a * x)) := by
    rw [show f (a * x) / a - x = (f (a * x) - a * x) / a by field_simp,
      abs_div, abs_of_pos ha]
    apply (div_le_iff₀ ha).mpr
    linarith only [h2, show (a * x) * Real.exp (-(a * x)) = x * Real.exp (-(a * x)) * a by ring]
  have hb : |f (a * x) / a - f x| ≤ 2 * x*Real.exp (-(m * x)) := by
    have h := abs_sub_le (f (a * x) / a) x (f x)
    rw [abs_sub_comm x (f x)] at h
    have ex := mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (neg_le_neg hmx)) hx
    have ea := mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (neg_le_neg hma)) hx
    linarith
  have hcoef : 2 * x ≤ (4 / m) * Real.exp (m * x / 2) := by
    rw [div_mul_eq_mul_div, le_div_iff₀ hm]
    linarith [Real.add_one_le_exp (m * x / 2), mul_comm x m]
  refine hb.trans ?_
  calc
    _ ≤ ((4 / m) * Real.exp (m * x / 2)) * Real.exp (-(m * x)) :=
      mul_le_mul_of_nonneg_right hcoef (Real.exp_pos _).le
    _ = (4 / m) * Real.exp (-(m * x / 2)) := by rw [mul_assoc, ← Real.exp_add]; ring_nf

/-- On positive inputs a fixed positive rescaling has exponentially small behavioral error. -/
theorem silu_rescaling_exp_bound {a x : ℝ} (ha : 0 < a) (hx : 0 ≤ x) :
    |silu (a * x) / a - silu x| ≤ (4 / min a 1) * Real.exp (-(min a 1 * x / 2)) :=
  scaling_discrepancy ha hx (silu_tail hx) (silu_tail (mul_nonneg ha.le hx))

open MeasureTheory ProbabilityTheory Set

/-- The exact Gaussian error linear unit, using the standard normal distribution function. -/
noncomputable def gelu (x : ℝ) : ℝ := x * cdf (gaussianReal 0 1) x

theorem gelu_two_ne_double : gelu 2 ≠ 2 * gelu 1 := by
  let μ := gaussianReal 0 1
  have hI : μ (Ioc 1 2) ≠ 0 := by
    intro h
    have hz := gaussianReal_absolutelyContinuous' 0 (v := 1) one_ne_zero h
    rw [Real.volume_Ioc, ENNReal.ofReal_eq_zero] at hz
    norm_num at hz
  have hlt : cdf μ 1 < cdf μ 2 := by
    by_contra! hn
    apply hI
    calc
      μ (Ioc 1 2) = (cdf μ).measure (Ioc 1 2) := by rw [measure_cdf]
      _ = 0 := by rw [StieltjesFunction.measure_Ioc, ENNReal.ofReal_eq_zero]; linarith
  change 2 * cdf μ 2 ≠ 2 * (1 * cdf μ 1)
  linarith

private theorem gelu_tail {x : ℝ} (hx : 2 ≤ x) : |gelu x - x| ≤ x * Real.exp (-x) := by
  let μ := gaussianReal 0 1
  have hx0 : 0 ≤ x := by linarith
  have mg : mgf id μ x = Real.exp (x ^ 2 / 2) := by
    simpa using mgf_gaussianReal (X := id) (μ := 0) (v := 1) Measure.map_id x
  have hi : Integrable (fun z : ℝ => Real.exp (x * id z)) μ := by
    by_contra hn
    exact (Real.exp_pos _).ne' (mg.symm.trans (mgf_undef hn))
  have htail := measure_ge_le_exp_mul_mgf (X := id) x hx0 hi
  rw [mg, ← Real.exp_add] at htail
  have hpart := congrArg ENNReal.toReal
    (measure_add_measure_compl (μ := μ) (s := Iic x) measurableSet_Iic)
  rw [compl_Iic, ENNReal.toReal_add (measure_ne_top _ _) (measure_ne_top _ _),
    measure_univ, ENNReal.one_toReal, ← cdf_eq_toReal] at hpart
  have hle : (μ (Ioi x)).toReal ≤ (μ (Ici x)).toReal :=
    ENNReal.toReal_mono (measure_ne_top _ _) (measure_mono Ioi_subset_Ici_self)
  have he : Real.exp (-x * x + x ^ 2/2) ≤ Real.exp (-x) := by
    apply Real.exp_le_exp.mpr
    nlinarith [mul_nonneg hx0 (sub_nonneg.mpr hx)]
  have h : 1 - cdf μ x ≤ Real.exp (-x) := by
    change (μ (Ici x)).toReal ≤ _ at htail
    linarith
  change |x * cdf μ x - x| ≤ _
  rw [show x * cdf μ x - x = -(x * (1 - cdf μ x)) by ring, abs_neg,
    abs_of_nonneg (mul_nonneg hx0 (sub_nonneg.mpr (cdf_le_one μ x)))]
  exact mul_le_mul_of_nonneg_left h hx0

/-- Once both preactivations are at least two, Gaussian Chernoff decay gives the same envelope. -/
theorem gelu_rescaling_exp_bound {a x : ℝ} (ha : 0 < a) (hx : 2 ≤ x) (hax : 2 ≤ a * x) :
    |gelu (a * x) / a - gelu x| ≤ (4 / min a 1) * Real.exp (-(min a 1 * x / 2)) :=
  scaling_discrepancy ha (by linarith) (gelu_tail hx) (gelu_tail hax)

end Muat.ClassicalGeometry
