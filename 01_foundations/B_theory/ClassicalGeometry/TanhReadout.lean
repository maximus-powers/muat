import ClassicalGeometry.Activations

namespace Muat.ClassicalGeometry

/-- The responses of the scalar tanh unit at inputs one and two. -/
noncomputable def tanhReadings (a b : ℝ) : ℝ × ℝ :=
  (a * Real.tanh b, a * Real.tanh (2 * b))

/-- The positive branch of the response ratio. -/
noncomputable def tanhRatio (y : ℝ × ℝ) : ℝ :=
  Real.sqrt ((2 * y.1 - y.2) / y.2)

/-- Recover amplitude and input scale from their external readings. -/
noncomputable def tanhWeights (y : ℝ × ℝ) : ℝ × ℝ :=
  let t := tanhRatio y
  (y.1 / t, Real.log ((1 + t) / (1 - t)) / 2)

private theorem tanh_pos {b : ℝ} (hb : 0 < b) : 0 < Real.tanh b := by
  rw [Real.tanh_eq_sinh_div_cosh]
  exact div_pos (Real.sinh_pos_iff.mpr hb) (Real.cosh_pos b)

private theorem tanh_lt_one (b : ℝ) : Real.tanh b < 1 := by
  rw [Real.tanh_eq_sinh_div_cosh, div_lt_one (Real.cosh_pos b)]
  exact Real.sinh_lt_cosh b

theorem tanh_double_angle (b : ℝ) :
    Real.tanh (2 * b) = 2 * Real.tanh b / (1 + Real.tanh b ^ 2) := by
  have hc := (Real.cosh_pos b).ne'
  have hd : Real.cosh b ^ 2 + Real.sinh b ^ 2 ≠ 0 := by positivity
  apply (eq_div_iff (show (1 + Real.tanh b ^ 2) ≠ 0 by positivity)).2
  simp only [Real.tanh_eq_sinh_div_cosh, Real.sinh_two_mul, Real.cosh_two_mul]
  field_simp [hc, hd]
  ring

private theorem tanhRatio_readings {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    tanhRatio (tanhReadings a b) = Real.tanh b := by
  have ht := tanh_pos hb
  have h2 := tanh_pos (show 0 < 2 * b by positivity)
  have h : (2 * (a * Real.tanh b) - a * Real.tanh (2 * b)) /
      (a * Real.tanh (2 * b)) = Real.tanh b ^ 2 := by
    apply (div_eq_iff (mul_pos ha h2).ne').2
    rw [tanh_double_angle]
    field_simp [show 1 + Real.tanh b ^ 2 ≠ 0 by positivity]
    ring
  unfold tanhRatio tanhReadings
  dsimp only
  rw [h, Real.sqrt_sq ht.le]

/-- The two measurements determine the unique positive representative, including its scale. -/
theorem tanh_two_probe_inverse {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    tanhWeights (tanhReadings a b) = (a, b) := by
  have ht := tanh_pos hb
  have ht1 := tanh_lt_one b
  have hc := (Real.cosh_pos b).ne'
  have h : (1 + Real.tanh b) / (1 - Real.tanh b) = Real.exp (b - -b) := by
    rw [Real.exp_sub, ← Real.cosh_add_sinh b, ← Real.cosh_sub_sinh b]
    apply (div_eq_div_iff (by linarith) (sub_ne_zero.mpr (Real.sinh_lt_cosh b).ne')).2
    rw [Real.tanh_eq_sinh_div_cosh]
    field_simp [hc]
  unfold tanhWeights
  dsimp only
  rw [tanhRatio_readings ha hb, h, Real.log_exp]
  apply Prod.ext
  · change a * Real.tanh b / Real.tanh b = a
    field_simp [ht.ne']
  · dsimp
    ring

/-- Ambient continuity at each readout on the positive branch. -/
theorem tanh_weights_continuousAt {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    ContinuousAt tanhWeights (tanhReadings a b) := by
  let y := tanhReadings a b
  have hy : y.2 ≠ 0 := (mul_pos ha (tanh_pos (show 0 < 2 * b by positivity))).ne'
  have ht : tanhRatio y = Real.tanh b := tanhRatio_readings ha hb
  have ht0 : 0 < tanhRatio y := ht ▸ tanh_pos hb
  have ht1 : tanhRatio y < 1 := ht ▸ tanh_lt_one b
  have hcont : ContinuousAt tanhRatio y :=
    Real.continuous_sqrt.continuousAt.comp <|
      ((continuousAt_const.mul continuous_fst.continuousAt).sub
        continuous_snd.continuousAt).div continuous_snd.continuousAt hy
  have hr : ContinuousAt (fun v => (1 + tanhRatio v) / (1 - tanhRatio v)) y :=
    (continuousAt_const.add hcont).div (continuousAt_const.sub hcont) (by dsimp; linarith)
  have hn : (1 + tanhRatio y) / (1 - tanhRatio y) ≠ 0 :=
    (div_pos (by linarith) (by linarith)).ne'
  exact (continuous_fst.continuousAt.div hcont ht0.ne').prod
    ((hr.log hn).div_const 2)

/-- The scalar activation is globally nonexpansive. -/
theorem tanh_abs_sub_le (u v : ℝ) : |Real.tanh u - Real.tanh v| ≤ |u - v| := by
  have hd (x : ℝ) : HasDerivAt Real.tanh (1 / Real.cosh x ^ 2) x := by
    have h := (Real.hasDerivAt_sinh x).div (Real.hasDerivAt_cosh x) (Real.cosh_pos x).ne'
    simpa only [← Real.tanh_eq_sinh_div_cosh, ← sq, Real.cosh_sq_sub_sinh_sq] using h
  have h := (convex_univ : Convex ℝ (Set.univ : Set ℝ)).norm_image_sub_le_of_norm_hasDerivWithin_le
    (C := 1) (fun x _ => (hd x).hasDerivWithinAt)
    (fun x _ => by
      rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
      apply (div_le_iff₀ (sq_pos_of_pos (Real.cosh_pos x))).2
      nlinarith [Real.one_le_cosh x, sq_nonneg (Real.cosh x - 1)])
    (Set.mem_univ v) (Set.mem_univ u)
  simpa only [Real.norm_eq_abs, one_mul] using h

/-- A uniform envelope for the activation on the whole line. -/
theorem tanh_abs_le_one (b : ℝ) : |Real.tanh b| ≤ 1 := by
  have h := tanh_lt_one (-b)
  rw [Real.tanh_neg] at h
  exact abs_le.mpr ⟨by linarith, (tanh_lt_one b).le⟩

end Muat.ClassicalGeometry
