import ClassicalGeometry.Activations

namespace Muat.ClassicalGeometry

open MeasureTheory ProbabilityTheory Set
open scoped ENNReal

private noncomputable abbrev normal := gaussianReal 0 1

private noncomputable abbrev Φ := cdf normal

/-- The standard Gaussian assigns positive mass to every nonempty open interval. -/
theorem gaussian_cdf_strictMono : StrictMono (cdf (gaussianReal 0 1)) := by
  intro x y hxy
  by_contra! h
  have hz : normal (Ioc x y) = 0 := by
    rw [← measure_cdf normal, StieltjesFunction.measure_Ioc, ENNReal.ofReal_eq_zero]
    exact sub_nonpos.mpr h
  have hv := gaussianReal_absolutelyContinuous' 0 (v := 1) one_ne_zero hz
  rw [Real.volume_Ioc, ENNReal.ofReal_eq_zero] at hv
  linarith

/-- Reflection about zero interchanges the two standard Gaussian tails. -/
theorem gaussian_cdf_neg (x : ℝ) :
    cdf (gaussianReal 0 1) (-x) = 1 - cdf (gaussianReal 0 1) x := by
  have hmap : normal.map (fun t : ℝ => -t) = normal := by
    simpa using (gaussianReal_map_const_mul (μ := 0) (v := 1) (-1))
  have hs : normal (Iic (-x)) = normal (Ici x) := by
    calc
      _ = (normal.map (fun t : ℝ => -t)) (Iic (-x)) := by rw [hmap]
      _ = normal (Ici x) := by
        rw [Measure.map_apply measurable_neg measurableSet_Iic]
        congr 1
        ext t
        simp
  have hn : normal {x} = 0 :=
    gaussianReal_absolutelyContinuous 0 (v := 1) one_ne_zero (measure_singleton x)
  have h := congrArg ENNReal.toReal
    (measure_add_measure_compl (μ := normal) (s := Iic x) measurableSet_Iic)
  rw [compl_Iic, measure_congr (Ioi_ae_eq_Ici' hn),
    ENNReal.toReal_add (measure_ne_top _ _) (measure_ne_top _ _),
    measure_univ, ENNReal.one_toReal] at h
  rw [cdf_eq_toReal, hs, cdf_eq_toReal]
  linarith

private theorem phi_sub_le {x y : ℝ} (hxy : x ≤ y) : Φ y - Φ x ≤ y - x := by
  have hpdf (t : ℝ) : gaussianPDF 0 1 t ≤ 1 := by
    rw [gaussianPDF, ← ENNReal.ofReal_one]
    apply ENNReal.ofReal_le_ofReal
    have hr : 1 ≤ Real.sqrt (2 * Real.pi) := Real.one_le_sqrt.mpr (by linarith [Real.two_le_pi])
    have he : Real.exp (-(t ^ 2) / 2) ≤ 1 := Real.exp_le_one_iff.mpr (by nlinarith [sq_nonneg t])
    simpa [gaussianPDFReal] using
      mul_le_one₀ (inv_le_one_of_one_le₀ hr) (Real.exp_pos _).le he
  have hm : normal (Ioc x y) ≤ volume (Ioc x y) := by
    rw [gaussianReal_apply 0 one_ne_zero]
    calc
      _ ≤ ∫⁻ _ in Ioc x y, (1 : ℝ≥0∞) := lintegral_mono hpdf
      _ = _ := by simp
  rw [← measure_cdf normal, StieltjesFunction.measure_Ioc, Real.volume_Ioc] at hm
  exact (ENNReal.ofReal_le_ofReal_iff (sub_nonneg.mpr hxy)).mp hm

private theorem phi_lipschitz : LipschitzWith 1 Φ := by
  apply LipschitzWith.of_dist_le_mul
  intro x y
  simp only [Real.dist_eq, NNReal.coe_one, one_mul]
  rcases le_total x y with h | h
  · rw [abs_of_nonpos (sub_nonpos.mpr (gaussian_cdf_strictMono.monotone h)), abs_of_nonpos (sub_nonpos.mpr h)]
    linarith [phi_sub_le h]
  · rw [abs_of_nonneg (sub_nonneg.mpr (gaussian_cdf_strictMono.monotone h)), abs_of_nonneg (sub_nonneg.mpr h)]
    exact phi_sub_le h

private theorem gelu_reading_diff (a b : ℝ) : a * gelu b - a * gelu (-b) = a * b := by
  change a * (b * Φ b) - a * (-b * Φ (-b)) = a * b
  rw [gaussian_cdf_neg]
  ring

/-- The signed difference gives the product, and the normalized first probe gives the CDF. -/
theorem gelu_readout_identities {a b : ℝ} (ha : a ≠ 0) (hb : b ≠ 0) :
    a * gelu b - a * gelu (-b) = a * b ∧
      a * gelu b / (a * gelu b - a * gelu (-b)) = cdf (gaussianReal 0 1) b := by
  refine ⟨gelu_reading_diff a b, ?_⟩
  rw [gelu_reading_diff]
  change a * (b * Φ b) / (a * b) = Φ b
  field_simp
  ring

/-- Recover the input weight by a Gaussian quantile, then divide the signed difference by it. -/
noncomputable def geluProbeInverse (y : ℝ × ℝ) : ℝ × ℝ :=
  let b := Function.invFun Φ (y.1 / (y.1 - y.2))
  ((y.1 - y.2) / b, b)

/-- The two readings at one and minus one determine the signed input and output weights. -/
theorem gelu_two_probe_inverse {a b : ℝ} (ha : a ≠ 0) (hb : b ≠ 0) :
    geluProbeInverse (a * gelu b, a * gelu (-b)) = (a, b) := by
  simp only [geluProbeInverse, (gelu_readout_identities ha hb).2,
    Function.leftInverse_invFun gaussian_cdf_strictMono.injective b]
  rw [gelu_reading_diff, mul_div_cancel_right₀ _ hb]

private theorem continuousAt_quantile (b : ℝ) : ContinuousAt (Function.invFun Φ) (Φ b) := by
  have hc : OrdConnected (range Φ) := (isPreconnected_range phi_lipschitz.continuous).ordConnected
  have ho : IsOpen (range Φ) := by
    apply isOpen_iff_mem_nhds.mpr
    rintro _ ⟨u, rfl⟩
    apply Filter.mem_of_superset
      (Ioo_mem_nhds (gaussian_cdf_strictMono (sub_one_lt u)) (gaussian_cdf_strictMono (lt_add_one u)))
    exact fun _ h => hc.out (mem_range_self _) (mem_range_self _) ⟨h.1.le, h.2.le⟩
  have he : Topology.IsOpenEmbedding Φ := ⟨gaussian_cdf_strictMono.isEmbedding_of_ordConnected hc, ho⟩
  exact (he.isOpenMap.continuousOn_range_of_leftInverse
    (Function.leftInverse_invFun gaussian_cdf_strictMono.injective) _ (mem_range_self _)).continuousAt
      (ho.mem_nhds (mem_range_self _))

/-- Continuity holds locally at every nondegenerate pair of exact readings. -/
theorem geluProbeInverse_continuousAt {a b : ℝ} (ha : a ≠ 0) (hb : b ≠ 0) :
    ContinuousAt geluProbeInverse (a * gelu b, a * gelu (-b)) := by
  let y := (a * gelu b, a * gelu (-b))
  have hd : y.1 - y.2 = a * b := gelu_reading_diff a b
  have hr : y.1 / (y.1 - y.2) = Φ b := (gelu_readout_identities ha hb).2
  have hc : ContinuousAt (fun z : ℝ × ℝ => z.1 - z.2) y :=
    continuousAt_fst.sub continuousAt_snd
  have ht := continuousAt_fst.div hc (hd ▸ mul_ne_zero ha hb)
  have hq0 : ContinuousAt (Function.invFun Φ) (y.1 / (y.1 - y.2)) :=
    hr ▸ continuousAt_quantile b
  have hq : ContinuousAt (fun z : ℝ × ℝ => Function.invFun Φ (z.1 / (z.1 - z.2))) y :=
    hq0.comp (f := fun z : ℝ × ℝ => z.1 / (z.1 - z.2)) ht
  have hn : Function.invFun Φ (y.1 / (y.1 - y.2)) ≠ 0 := by
    rwa [hr, Function.leftInverse_invFun gaussian_cdf_strictMono.injective b]
  exact (hc.div hq hn).prod hq

/-- Multiplication by the Gaussian CDF cannot increase magnitude. -/
theorem gelu_abs_le (x : ℝ) : |gelu x| ≤ |x| := by
  change |x * Φ x| ≤ |x|
  rw [abs_mul, abs_of_nonneg (cdf_nonneg _ _)]
  exact mul_le_of_le_one_right (abs_nonneg _) (cdf_le_one _ _)

/-- On |t| ≤ C the scalar exact Gaussian unit has Lipschitz constant at most 1 + C. -/
theorem gelu_scalar_lipschitz {s t C : ℝ} (ht : |t| ≤ C) :
    |gelu s - gelu t| ≤ (1 + C) * |s - t| := by
  have hφ := phi_lipschitz.dist_le_mul s t
  rw [Real.dist_eq, Real.dist_eq, NNReal.coe_one, one_mul] at hφ
  have hs : |Φ s| ≤ 1 := by rw [abs_of_nonneg (cdf_nonneg _ _)]; exact cdf_le_one _ _
  change |s * Φ s - t * Φ t| ≤ _
  rw [show s * Φ s - t * Φ t = (s - t) * Φ s + t * (Φ s - Φ t) by ring]
  calc
    _ ≤ |(s - t) * Φ s| + |t * (Φ s - Φ t)| := abs_add_le _ _
    _ ≤ |s - t| * 1 + C * |s - t| := by
      rw [abs_mul, abs_mul]
      exact add_le_add (mul_le_mul_of_nonneg_left hs (abs_nonneg _))
        (mul_le_mul ht hφ (abs_nonneg _) ((abs_nonneg _).trans ht))
    _ = _ := by ring

end Muat.ClassicalGeometry
