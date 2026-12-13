import MuatSynthesis

namespace Muat.PaperOne

open Muat.ProbeTomography Muat.SymmetryCollapse Muat.AdditiveSuperposition Muat.Synthesis

-- These type ascriptions check the statements as well as the declaration names.
example : ProbeGaugeAndCrossArchInvariantStmt := probe_gauge_and_cross_arch_invariant
example : TwoRayExactGeometryStmt := two_ray_exact_geometry
example : BilinearBiLipschitzAndNoiseStmt := bilinear_bi_lipschitz_and_noise
example : ReLUSplineCircuitAccuracyStmt := relu_spline_circuit_accuracy
example : MuatDualWitnessSynthesisStmt := muat_dual_witness_synthesis
example : OneScalarSquareLowerBoundStmt := one_scalar_square_lower_bound
example : AxisOnlyInteractionNonIdentifiabilityStmt := axis_only_interaction_non_identifiability
example : Witness2WidthOneCapacityFloorStmt := witness2_width_one_capacity_floor
example : DiscreteQuantizedTargetFloorStmt := discrete_quantized_target_floor

theorem common_precision (ε : ℝ) (hε : 0 < ε) :
    ∃ m : ℕ, 1 ≤ m ∧ 5 / (4 * (m : ℝ)^2) < ε ∧ 1 / (8 * (m : ℝ)^2) < ε := by
  obtain ⟨m, hm⟩ := exists_nat_gt (max 1 (5 / ε))
  have hm1 : (1 : ℝ) < m := lt_of_le_of_lt (le_max_left _ _) hm
  have hm5 : 5 < (m : ℝ) * ε :=
    (div_lt_iff₀ hε).mp (lt_of_le_of_lt (le_max_right _ _) hm)
  have hs : (m : ℝ) ≤ (m : ℝ)^2 := by
    nlinarith [mul_nonneg (by linarith : 0 ≤ (m : ℝ)) (by linarith : 0 ≤ (m : ℝ) - 1)]
  have hme := mul_le_mul_of_nonneg_right hs hε.le
  have hp : 0 < (m : ℝ)^2 := sq_pos_of_pos (by linarith)
  refine ⟨m, ?_, (div_lt_iff₀ (by positivity)).mpr ?_, (div_lt_iff₀ (by positivity)).mpr ?_⟩
  · exact_mod_cast hm1.le
  · nlinarith
  · nlinarith

theorem uniform_edits (ε : ℝ) (hε : 0 < ε) :
    ∃ m : ℕ, 1 ≤ m ∧ ∀ (z : ℝ × ℝ) (q : ℝ), z ∈ UnitSquare → 0 ≤ q → q ≤ 1 →
      (∀ x ∈ TwoRayDomain,
        |twoRayGraph (twoRayReLUMetaDecoder m (twoRayProbes (twoRaySpec z)) q) x -
          twoRaySpec (q, z.2) x| < ε) ∧
      (let w := bilinearReLUMetaDecoder m (bilinearProbes (bilinearSpec z)) q
       ∀ p ∈ BilinearDomain, |denseB1Eval (w 0) (w 1) p - bilinearSpec (q, z.2) p| < ε) := by
  obtain ⟨m, hm, hR, hB⟩ := common_precision ε hε
  refine ⟨m, hm, ?_⟩
  intro z q hz hq0 hq1
  obtain ⟨r, b, _⟩ := muat_dual_witness_synthesis m 0 hm le_rfl
  have hr := (r z 0 0 q hz hq0 hq1 (by norm_num)).2.2
  have hb := (b z 0 0 q hz hq0 hq1 (by norm_num)).2.1
  constructor
  · intro x hx
    exact lt_of_le_of_lt (by simpa using hr x hx) hR
  · dsimp only
    intro p hp
    exact lt_of_le_of_lt (by simpa using hb p hp) hB

-- Inputs outside the chart and the degenerate mesh give explicit failures.
theorem singular_request (m : ℕ) (s : ℝ × ℝ) :
    twoRayGraph (twoRayReLUMetaDecoder m s (-1)) (0, 1) = 0 ∧
    twoRaySpec (-1, 1) (0, 1) = 1 := by
  norm_num [twoRayReLUMetaDecoder, twoRayGraph, twoRaySpec, relu]

theorem clipped_subject (m : ℕ) :
    let w := bilinearReLUMetaDecoder m (bilinearProbes (bilinearSpec (0, 2))) 0
    denseB1Eval (w 0) (w 1) (matUnit 0 1, 0) = 1 ∧
      bilinearSpec (0, 2) (matUnit 0 1, 0) = 2 := by
  norm_num [denseB1Eval, bilinearReLUMetaDecoder, bilinearProbes, bilinearSpec,
    bilinearL, matUnit, relu, clip01]

theorem zero_mesh :
    twoRayGraph (twoRayReLUMetaDecoder 0 (0, 1) 0) (0, 1) = 0 ∧
      twoRaySpec (0, 1) (0, 1) = 1 := by
  norm_num [twoRayReLUMetaDecoder, twoRayGraph, twoRaySpec, reluMulSpline,
    reluSquareSpline, reluRecipSpline, reluHingeInterp, clip01, relu]

-- Either endpoint could produce the same second observation after corruption.
theorem missing_retained_coordinate (y : ℝ) :
    (1 : ℝ)/2 ≤ max (|y - twoRaySpec (0, 0) (0, 1)|) (|y - twoRaySpec (0, 1) (0, 1)|) := by
  norm_num [twoRaySpec, relu]
  by_cases h : (1 : ℝ)/2 ≤ y
  · left
    linarith [le_abs_self y]
  · right
    linarith [neg_le_abs (y - 1)]

theorem copy_loses_first (m : ℕ) :
    let w := bilinearReLUMetaDecoder m (0, 0) (clip01 0)
    denseB1Eval (w 0) (w 1) (matUnit 1 0, 0) = 0 ∧
      bilinearSpec (1, 0) (matUnit 1 0, 0) = 1 := by
  norm_num [denseB1Eval, bilinearReLUMetaDecoder, bilinearSpec, bilinearL,
    matUnit, relu, clip01]

theorem unbounded_input (m : ℕ) (t : ℝ) (ht : 0 ≤ t) :
    let p : Mat2 × ℝ := (fun i j => t * matUnit 0 1 i j, 0)
    let w := bilinearReLUMetaDecoder m (0, 1) 0
    denseB1Eval (w 0) (w 1) p = t ∧ bilinearSpec (0, 0) p = 0 := by
  simp [denseB1Eval, bilinearReLUMetaDecoder, bilinearSpec, bilinearL,
    matUnit, relu, clip01, max_eq_right ht]

end Muat.PaperOne
