import ProbeTomography.Spec

namespace Muat.ProbeTomography

theorem probe_gauge_and_cross_arch_invariant : ProbeGaugeAndCrossArchInvariantStmt := by
  intro X Y G₁ Θ₁ G₂ Θ₂ _ _ _ _ A₁ A₂ M probes φ w₁ w₂ g₁ h_eq
  rw [A₁.gauge_invariant, h_eq]

theorem fiber_radius_pointwise_lower_bound : FiberRadiusPointwiseLowerBoundStmt := by
  sorry

theorem fiber_radius_extremum : FiberRadiusExtremumStmt := by
  sorry

theorem lipschitz_fill_distance_bound : LipschitzFillDistanceBoundStmt := by
  sorry

theorem probe_lower_bound_collision : ProbeLowerBoundCollisionStmt := by
  sorry

theorem collinear_probe_collision : CollinearProbeCollisionStmt := by
  sorry

theorem two_ray_exact_geometry : TwoRayExactGeometryStmt := by
  sorry

theorem bilinear_bi_lipschitz_and_noise : BilinearBiLipschitzAndNoiseStmt := by
  sorry

theorem one_scalar_square_lower_bound : OneScalarSquareLowerBoundStmt := by
  sorry

theorem fixed_graph_knockout_ladder : FixedGraphKnockoutLadderStmt := by
  sorry

theorem collinear_split_scope : CollinearSplitScopeStmt := by
  sorry

theorem drop_smoothness_spike_counterexample : DropSmoothnessSpikeStmt := by
  sorry

end Muat.ProbeTomography
