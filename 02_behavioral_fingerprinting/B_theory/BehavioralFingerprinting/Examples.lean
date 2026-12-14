import ClassicalGeometry.MetricEnvelopes

namespace Muat.BehavioralFingerprinting

open ClassicalGeometry

/-- A shared fingerprint leaves at least half the target gap at one subject. -/
theorem indistinguishable_pair_floor {J Z : Type*} (observe : J → Z) (target : J → ℝ)
    (predict : Z → ℝ) {j k : J} (collision : observe j = observe k) :
    |target j - target k| / 2 ≤
      max |predict (observe j) - target j| |predict (observe k) - target k| := by
  rw [collision]
  have h := abs_sub_le (target j) (predict (observe k)) (target k)
  rw [abs_sub_comm (target j) (predict (observe k))] at h
  linarith only [h, le_max_left |predict (observe k) - target j| |predict (observe k) - target k|,
    le_max_right |predict (observe k) - target j| |predict (observe k) - target k|]

/-- On the panel {0,2}, the observed labels 0 and 1 leave [0,1] feasible at 1.
The minimax midpoint and radius are both one half, strictly inside the coverage bound. -/
theorem two_endpoint_midpoint :
    let P : Finset ℝ := {0, 2}
    let hP : P.Nonempty := ⟨0, by simp [P]⟩
    let lo := kanLowerEnvelope P hP 1 (fun x : ℝ => x / 2) 1
    let hi := kanUpperEnvelope P hP 1 (fun x : ℝ => x / 2) 1
    lo = 0 ∧ hi = 1 ∧ (lo + hi)/2 = 1/2 ∧ (hi - lo)/2 = 1/2 ∧
      (hi - lo)/2 < P.inf' hP (fun p => dist p 1) := by
  classical
  norm_num [kanLowerEnvelope, kanUpperEnvelope, Finset.sup'_insert, Finset.inf'_insert,
    Real.dist_eq]

end Muat.BehavioralFingerprinting
