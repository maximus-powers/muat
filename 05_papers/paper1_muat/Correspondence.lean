import MuatSynthesis
import MuatExtensions
import ClassicalGeometry
import BehavioralFingerprinting.Examples
import WeightDecoding.Examples
import WeightEditing.Examples

namespace Muat.PaperOne

open Muat.ProbeTomography Muat.SymmetryCollapse Muat.AdditiveSuperposition Muat.Synthesis
open Muat.ComputeLeverage Muat.Extensions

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

example : LipschitzFillDistanceBoundStmt := lipschitz_fill_distance_bound
example : FiberRadiusPointwiseLowerBoundStmt := fiber_radius_pointwise_lower_bound
example : ProbeLowerBoundCollisionStmt := probe_lower_bound_collision
example : CollinearProbeCollisionStmt := collinear_probe_collision
example : DropSmoothnessSpikeStmt := drop_smoothness_spike_counterexample
example : NoContinuousS2QuotientSection2DStmt := no_continuous_s2_quotient_section_2d
example : Witness2S2CollapseAndGap4LiftStmt := witness2_s2_collapse_and_gap4_lift
example : AttentionHeadGaugeScopeStmt := attention_head_gauge_scope
example : BalancedReLUGaugeInvarianceVsRawWeightFragilityStmt := balanced_relu_gauge_invariance_vs_raw_weight_fragility
example : QuantizationCellMarginWeightCollapseVsHNormStmt := quantization_cell_margin_weight_collapse_vs_h_norm
example : QuantizedSubjectEncoderTrainingTransferToFp32BoundStmt := quantized_subject_encoder_training_transfer_to_fp32_bound
example : DualModeAndOrderedHistoryStmt := dual_mode_and_ordered_history
example : PreTuningJacobianCertificateStmt := pre_tuning_jacobian_certificate
example : SubdomainWeightedDualGramWoodburyEquivalenceAndImbalanceCrowdingStmt := subdomain_weighted_dual_gram_woodbury_equivalence_and_imbalance_crowding
example : PreEditMRISubspaceCosineMinNormBlowupBoundStmt := pre_edit_mri_subspace_cosine_min_norm_blowup_bound
example : SubspaceEditErrorDecompositionStmt := subspace_edit_error_decomposition
example : SubspaceBreakEvenLawStmt := subspace_break_even_law
example : SubspaceApproximationFloorStmt := subspace_approximation_floor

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


-- These bounds distinguish measurement noise, landmark coverage and gauge nullity.
open Muat.ClassicalGeometry

example {X : Type*} [PseudoMetricSpace X] (x y : X) :
    sSup (Set.range (fun p : X => |dist x p - dist y p|)) = dist x y :=
  all_distance_probes_isometry x y

example {X : Type*} [PseudoMetricSpace X] {P : Set X} {h δ : ℝ}
    (reading : X → ℝ) (cover : ∀ x : X, ∃ p ∈ P, dist x p ≤ h) {x y : X}
    (hx : ∀ p ∈ P, |dist x p - reading p| ≤ δ)
    (hy : ∀ p ∈ P, |dist y p - reading p| ≤ δ) : dist x y ≤ 2*δ + 2*h :=
  noisy_net_fiber_diameter reading cover hx hy

example {p n : ℕ} (J : Matrix (Fin p) (Fin n) ℝ) (v : Fin n → ℝ) :
    (J.transpose * J).mulVec v = 0 ↔ J.mulVec v = 0 :=
  pullback_null_iff J v

-- The gauge acts on both linear maps. The estimates compensate the output
-- scale and have different lower thresholds for the two smooth gates.
section Activations
variable {E F ι : Type*} [AddCommGroup E] [Module ℝ E] [AddCommGroup F] [Module ℝ F]
variable (W : E →ₗ[ℝ] (ι → ℝ)) (V : (ι → ℝ) →ₗ[ℝ] F) (x : E)

example : (-V) (fun i => Real.tanh ((-W) x i)) = V (fun i => Real.tanh (W x i)) :=
  tanh_layer_sign_flip W V x

example : ((1/2 : ℝ) • (V + -V)) (fun i => Real.tanh (((1/2 : ℝ) • (W + -W)) x i)) = 0 :=
  tanh_layer_midpoint_zero W V x

example : Real.tanh 2 ≠ 2 * Real.tanh 1 := tanh_two_ne_double
example : silu 2 ≠ 2 * silu 1 := silu_two_ne_double
example : gelu 2 ≠ 2 * gelu 1 := gelu_two_ne_double

example {a t : ℝ} (ha : 0 < a) (ht : 0 ≤ t) :
    |silu (a*t)/a - silu t| ≤ (4/min a 1) * Real.exp (-(min a 1*t/2)) :=
  silu_rescaling_exp_bound ha ht

example {a t : ℝ} (ha : 0 < a) (ht : 2 ≤ t) (hat : 2 ≤ a*t) :
    |gelu (a*t)/a - gelu t| ≤ (4/min a 1) * Real.exp (-(min a 1*t/2)) :=
  gelu_rescaling_exp_bound ha ht hat

end Activations

-- Transfer and smooth receiver theorems in the companion index.
section SmoothReceivers

-- Check recovery using evaluations of the realized networks at the stated inputs.
example {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    tanhWeights (unitPanel Real.tanh 1 2 (a, b)) = (a, b) := by
  rw [← tanh_panel_evaluations]
  exact tanh_two_probe_inverse ha hb

example {w : ScalarWeights} (ha : w.1 ≠ 0) (hb : w.2 ≠ 0) :
    siluInverse (unitPanel silu 1 (-1) w) = w := by
  rw [← silu_panel_evaluations]
  exact silu_inverse_readout ha hb

example {a b : ℝ} (ha : a ≠ 0) (hb : b ≠ 0) :
    geluProbeInverse (unitPanel gelu 1 (-1) (a, b)) = (a, b) := by
  rw [← gelu_panel_evaluations]
  exact gelu_two_probe_inverse ha hb

#print axioms realization_lipschitz_transfer
#print axioms decoder_pullback_synthesis
#print axioms uniform_decoder_pullback
#print axioms lipschitz_decoder_pullback
#print axioms scalar_unit_box_transfer
#print axioms recovered_section_continuous
#print axioms two_probe_decoder_synthesis
#print axioms tanh_double_angle
#print axioms tanh_two_probe_inverse
#print axioms tanh_weights_continuousAt
#print axioms tanh_abs_sub_le
#print axioms tanh_abs_le_one
#print axioms silu_readout_identities
#print axioms silu_inverse_readout
#print axioms silu_inverse_continuousAt
#print axioms silu_abs_le
#print axioms silu_lipschitz_on_box
#print axioms gaussian_cdf_strictMono
#print axioms gaussian_cdf_neg
#print axioms gelu_readout_identities
#print axioms gelu_two_probe_inverse
#print axioms geluProbeInverse_continuousAt
#print axioms gelu_abs_le
#print axioms gelu_scalar_lipschitz
#print axioms tanh_panel_evaluations
#print axioms silu_panel_evaluations
#print axioms tanh_receiver_box_lipschitz
#print axioms silu_receiver_box_lipschitz
#print axioms tanh_two_probe_synthesis
#print axioms silu_two_probe_synthesis
#print axioms gelu_panel_evaluations
#print axioms gelu_receiver_box_lipschitz
#print axioms gelu_two_probe_synthesis

end SmoothReceivers
section CompactFamilies
open Muat.ClassicalGeometry

#print axioms compact_family_finite_panel
#print axioms general_compact_muat
#print axioms softmax_attention_gauge
#print axioms softmax_attention_probe_evaluations
#print axioms softmax_attention_two_probe_inverse
#print axioms softmax_attention_section_continuous
#print axioms softmax_attention_box_lipschitz
#print axioms softmax_attention_two_probe_synthesis
#print axioms quadratic_three_probe_identifiability
#print axioms quadratic_circle_monodromy_obstruction
#print axioms quadratic_three_unit_exact_bypass
#print axioms noisy_decoder_pullback_bound
#print axioms noisy_probe_minimax_floor
#print axioms tanh_saturation_ill_conditioning
#print axioms low_rank_probe_recovery
#print axioms two_ray_block_probe
#print axioms two_ray_block_normalized_noise
#print axioms two_ray_parallel_gate_count
#print axioms two_ray_decoder_hinge_form
#print axioms modular_block_spline_rate
#print axioms modular_block_accuracy_budget

end CompactFamilies
section ExternalSynthesis
open Muat.ClassicalGeometry

#print axioms yoneda_identity_bijection
#print axioms yoneda_identity_naturality
#print axioms yoneda_fully_faithful_on_homs
#print axioms yoneda_iso_iff
#print axioms probe_nerve_restriction
#print axioms probe_nerve_map_apply
#print axioms probe_nerve_faithful_iff
#print axioms probe_nerve_factor_iff
#print axioms probe_nerve_iso_factor_iff
#print axioms behavioral_quotient_descent
#print axioms behavioral_readout_unique
#print axioms behavioral_class_eq_iff
#print axioms lawvere_metric_yoneda_sup
#print axioms lawvere_metric_yoneda_inf
#print axioms kan_envelopes_lipschitz
#print axioms kan_envelopes_restriction_adjunction
#print axioms kan_envelopes_bracket
#print axioms kan_envelopes_interpolate
#print axioms kan_attainable_interval
#print axioms kan_midpoint_minimax_optimal
#print axioms compact_metric_family_finite_panel
#print axioms vector_compact_muat
#print axioms cascade_composition_error_bound
#print axioms cascade_affine_sharpness
#print axioms min_norm_probe_interpolant
#print axioms quantized_probe_cover_bound
#print axioms unrestricted_bit_budget_iff
#print axioms receiving_dimension_ratio
#print axioms meta_scaling_resource_ledger

#print axioms Muat.ClassicalGeometry.WeightCertificate.synthesize
#print axioms Muat.ClassicalGeometry.compact_fiber_affine_modulus
#print axioms Muat.ClassicalGeometry.exists_lipschitz_predictor_iff
#print axioms Muat.ClassicalGeometry.optimal_lipschitz_radius
#print axioms Muat.ClassicalGeometry.convex_selection_iff
#print axioms Muat.ClassicalGeometry.affine_selection_iff
#print axioms Muat.ClassicalGeometry.fixed_panel_synthesis_iff
#print axioms Muat.BehavioralFingerprinting.indistinguishable_pair_floor
#print axioms Muat.BehavioralFingerprinting.two_endpoint_midpoint
#print axioms Muat.WeightDecoding.paired_channel_synthesis
#print axioms Muat.WeightEditing.protected_cascade_synthesis

end ExternalSynthesis
end Muat.PaperOne

-- Axiom audit for the remaining public declarations in the companion.
-- The private multiplication lemma is used by the checked synthesis theorem.
#print axioms Muat.ProbeTomography.probe_gauge_and_cross_arch_invariant
#print axioms Muat.ProbeTomography.two_ray_exact_geometry
#print axioms Muat.ProbeTomography.bilinear_bi_lipschitz_and_noise
#print axioms Muat.ProbeTomography.lipschitz_fill_distance_bound
#print axioms Muat.ProbeTomography.fiber_radius_pointwise_lower_bound
#print axioms Muat.ProbeTomography.probe_lower_bound_collision
#print axioms Muat.ProbeTomography.collinear_probe_collision
#print axioms Muat.ProbeTomography.drop_smoothness_spike_counterexample
#print axioms Muat.SymmetryCollapse.no_continuous_s2_quotient_section_2d
#print axioms Muat.SymmetryCollapse.witness2_s2_collapse_and_gap4_lift
#print axioms Muat.SymmetryCollapse.attention_head_gauge_scope
#print axioms Muat.ClassicalGeometry.tanh_layer_sign_flip
#print axioms Muat.ClassicalGeometry.tanh_layer_midpoint_zero
#print axioms Muat.ClassicalGeometry.tanh_two_ne_double
#print axioms Muat.ClassicalGeometry.silu_two_ne_double
#print axioms Muat.ClassicalGeometry.silu_rescaling_exp_bound
#print axioms Muat.ClassicalGeometry.gelu_two_ne_double
#print axioms Muat.ClassicalGeometry.gelu_rescaling_exp_bound
#print axioms Muat.Extensions.balanced_relu_gauge_invariance_vs_raw_weight_fragility
#print axioms Muat.Synthesis.relu_spline_circuit_accuracy
#print axioms Muat.Synthesis.muat_dual_witness_synthesis
#print axioms Muat.PaperOne.common_precision
#print axioms Muat.PaperOne.uniform_edits
#print axioms Muat.Extensions.quantization_cell_margin_weight_collapse_vs_h_norm
#print axioms Muat.Extensions.quantized_subject_encoder_training_transfer_to_fp32_bound
#print axioms Muat.AdditiveSuperposition.dual_mode_and_ordered_history
#print axioms Muat.AdditiveSuperposition.pre_tuning_jacobian_certificate
#print axioms Muat.Extensions.subdomain_weighted_dual_gram_woodbury_equivalence_and_imbalance_crowding
#print axioms Muat.Extensions.pre_edit_mri_subspace_cosine_min_norm_blowup_bound
#print axioms Muat.ComputeLeverage.subspace_edit_error_decomposition
#print axioms Muat.ComputeLeverage.subspace_break_even_law
#print axioms Muat.ComputeLeverage.subspace_approximation_floor
#print axioms Muat.PaperOne.missing_retained_coordinate
#print axioms Muat.PaperOne.copy_loses_first
#print axioms Muat.PaperOne.unbounded_input
#print axioms Muat.ProbeTomography.one_scalar_square_lower_bound
#print axioms Muat.AdditiveSuperposition.axis_only_interaction_non_identifiability
#print axioms Muat.Synthesis.witness2_width_one_capacity_floor
#print axioms Muat.Synthesis.discrete_quantized_target_floor
#print axioms Muat.PaperOne.singular_request
#print axioms Muat.PaperOne.clipped_subject
#print axioms Muat.PaperOne.zero_mesh
#print axioms Muat.ClassicalGeometry.cayley_faithful
#print axioms Muat.ClassicalGeometry.orbitReadout_mk
#print axioms Muat.ClassicalGeometry.yoneda_identity_determines
#print axioms Muat.ClassicalGeometry.distance_coordinate_contraction
#print axioms Muat.ClassicalGeometry.all_distance_probes_isometry
#print axioms Muat.ClassicalGeometry.net_probe_resolution
#print axioms Muat.ClassicalGeometry.consistent_set_antitone
#print axioms Muat.ClassicalGeometry.noisy_net_fiber_diameter
#print axioms Muat.ClassicalGeometry.midpoint_probe_ambiguity
#print axioms Muat.ClassicalGeometry.binary_transcript_capacity
#print axioms Muat.ClassicalGeometry.gh_of_aligned_anchors
#print axioms Muat.ClassicalGeometry.representer_evaluation
#print axioms Muat.ClassicalGeometry.gram_energy
#print axioms Muat.ClassicalGeometry.projection_preserves_data
#print axioms Muat.ClassicalGeometry.rank_one_inverse_apply
#print axioms Muat.ClassicalGeometry.pullback_inner
#print axioms Muat.ClassicalGeometry.pullback_null_iff
#print axioms Muat.ClassicalGeometry.realization_gauge_tangent
#print axioms Muat.ClassicalGeometry.pullback_gauge_exact_of_transverse
#print axioms Muat.ClassicalGeometry.projection_has_extra_null_direction
#print axioms Muat.ClassicalGeometry.orthogonal_alignment_gram
#print axioms Muat.ClassicalGeometry.procrustes_residual_identity
#print axioms Muat.ClassicalGeometry.procrustes_order_iff
#print axioms Muat.ClassicalGeometry.spectralBridge_change_coordinates
#print axioms Muat.ClassicalGeometry.spectralBridge_orthogonal_pullback
#print axioms Muat.ClassicalGeometry.spectralBridge_common_anchors
#print axioms Muat.ClassicalGeometry.spectralBridge_mode_rotation
#print axioms Muat.ClassicalGeometry.spectralBridge_sign_invariance
#print axioms Muat.ClassicalGeometry.index_mask_breaks_degenerate_rotation
#print axioms Muat.ClassicalGeometry.fixed_mixture_iff
#print axioms Muat.ClassicalGeometry.finite_mixtures_iff
