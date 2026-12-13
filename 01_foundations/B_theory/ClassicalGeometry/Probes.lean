import Mathlib.CategoryTheory.Yoneda
import Mathlib.Topology.MetricSpace.GromovHausdorff
import Mathlib.Tactic
import ProbeTomography.Spec

namespace Muat.ClassicalGeometry

/-- Evaluating a regular permutation at the identity recovers its group element. -/
theorem cayley_faithful (G : Type*) [Group G] :
    Function.Injective (MulAction.toPermHom G G) := by
  intro a b h
  have e := congrArg (fun p : Equiv.Perm G => p 1) h
  change a * 1 = b * 1 at e
  simpa using e

/-- Every readout of a gauge-invariant realization descends to the orbit quotient. -/
def orbitReadout {Θ G B S : Type*} [Group G] [MulAction G Θ]
    (sys : ProbeTomography.RealizationSys Θ G B) (readout : B → S) :
    Quotient (MulAction.orbitRel G Θ) → S :=
  Quotient.lift (fun θ => readout (sys.realize θ)) (by
    intro a b h
    obtain ⟨g, rfl⟩ := (MulAction.mem_orbit_iff.mp (MulAction.orbitRel_apply.mp h))
    exact congrArg readout (sys.gauge_invariant g b))

theorem orbitReadout_mk {Θ G B S : Type*} [Group G] [MulAction G Θ]
    (sys : ProbeTomography.RealizationSys Θ G B) (readout : B → S) (θ : Θ) :
    orbitReadout sys readout ⟦θ⟧ = readout (sys.realize θ) := rfl

open CategoryTheory Opposite
universe v u
/-- Classical Yoneda: the identity component determines the full natural family. -/
theorem yoneda_identity_determines {C : Type u} [Category.{v} C] {X : C}
    {F : Cᵒᵖ ⥤ Type v} (α β : yoneda.obj X ⟶ F)
    (h : α.app (op X) (𝟙 X) = β.app (op X) (𝟙 X)) : α = β :=
  yonedaEquiv.injective h

section Metric
variable {X : Type*} [PseudoMetricSpace X]

theorem distance_coordinate_contraction (x y p : X) :
    |dist x p - dist y p| ≤ dist x y := by
  apply abs_le.mpr
  constructor <;> linarith [dist_triangle x y p, dist_triangle y x p, dist_comm x y]

/-- The symmetric real-valued distance-profile version of the enriched embedding. -/
theorem all_distance_probes_isometry (x y : X) :
    sSup (Set.range (fun p : X => |dist x p - dist y p|)) = dist x y := by
  let S := Set.range (fun p : X => |dist x p - dist y p|)
  have upper : ∀ z ∈ S, z ≤ dist x y := by
    rintro z ⟨p, rfl⟩
    exact distance_coordinate_contraction x y p
  have attained : dist x y ∈ S := ⟨y, by simp⟩
  exact le_antisymm (csSup_le ⟨_, attained⟩ upper) (le_csSup ⟨_, upper⟩ attained)

/-- A selected anchor within h of x suffices to recover pair distance up to 2h. -/
theorem net_probe_resolution {P : Set X} {x y : X} {h δ : ℝ}
    (cover : ∃ p ∈ P, dist x p ≤ h)
    (obs : ∀ p ∈ P, |dist x p - dist y p| ≤ δ) : dist x y ≤ δ + 2*h := by
  obtain ⟨p, hp, near⟩ := cover
  have low := (abs_le.mp (obs p hp)).1
  linarith [dist_triangle x p y, dist_comm y p]

/-- Adding probes can only shrink the set of compatible subjects. -/
theorem consistent_set_antitone {P Q : Set X} (hPQ : P ⊆ Q)
    (reading : X → ℝ) (δ : ℝ) :
    {x : X | ∀ p ∈ Q, |dist x p - reading p| ≤ δ} ⊆
      {x : X | ∀ p ∈ P, |dist x p - reading p| ≤ δ} :=
  fun _ hx p hp => hx p (hPQ hp)

/-- Two subjects consistent with noisy measurements on an h-cover lie in a ball
of pairwise diameter at most 2δ + 2h. -/
theorem noisy_net_fiber_diameter {P : Set X} {δ h : ℝ} (reading : X → ℝ)
    (cover : ∀ x : X, ∃ p ∈ P, dist x p ≤ h) {x y : X}
    (hx : ∀ p ∈ P, |dist x p - reading p| ≤ δ)
    (hy : ∀ p ∈ P, |dist y p - reading p| ≤ δ) : dist x y ≤ 2*δ + 2*h := by
  apply net_probe_resolution (cover x)
  intro p hp
  obtain ⟨xl, xu⟩ := abs_le.mp (hx p hp)
  obtain ⟨yl, yu⟩ := abs_le.mp (hy p hp)
  apply abs_le.mpr
  constructor <;> linarith

end Metric

/-- The two-point ambiguity around a single anchor attains the additive error. -/
theorem midpoint_probe_ambiguity (h : ℝ) (hh : 0 ≤ h) :
    dist (-h) (0 : ℝ) = dist h 0 ∧ dist (-h) h = 2*h := by
  simp only [Real.dist_eq, sub_zero, abs_neg, true_and]
  rw [abs_of_nonpos (by linarith : -h - h ≤ 0)]
  ring

/-- This counts complete binary transcripts, including those from adaptive queries. -/
theorem binary_transcript_capacity {A : Type*} [Fintype A] {k : ℕ}
    (transcript : A → Fin k → Bool) (identifies : Function.Injective transcript) :
    Fintype.card A ≤ 2^k := by
  simpa using Fintype.card_le_of_injective transcript identifies

/-- An aligned common readout gives a GH certificate when anchors cover both spaces. -/
theorem gh_of_aligned_anchors {X Y Z : Type*} [MetricSpace X] [MetricSpace Y]
    [PseudoMetricSpace Z] [CompactSpace X] [CompactSpace Y] [Nonempty X] [Nonempty Y]
    {s : Set X} (pair : s → Y) (a : X → Z) (b : Y → Z) (ha : Isometry a)
    (hb : Isometry b) {hx hy r : ℝ} (cx : ∀ x : X, ∃ y ∈ s, dist x y ≤ hx)
    (cy : ∀ y : Y, ∃ x : s, dist y (pair x) ≤ hy)
    (aligned : ∀ i : s, dist (a i) (b (pair i)) ≤ r) :
    GromovHausdorff.ghDist X Y ≤ hx + r + hy := by
  have bound := GromovHausdorff.ghDist_le_of_approx_subsets pair cx cy (ε₂ := 2*r)
  apply le_trans (bound ?_) (by linarith)
  intro i j
  change |dist (i : X) (j : X) - dist (pair i) (pair j)| ≤ 2*r
  rw [← ha.dist_eq (i : X) (j : X), ← hb.dist_eq (pair i) (pair j)]
  apply abs_le.mpr
  constructor <;> linarith [aligned i, aligned j,
    dist_triangle (a i) (b (pair i)) (a j), dist_triangle (b (pair i)) (b (pair j)) (a j),
    dist_triangle (b (pair i)) (a i) (b (pair j)), dist_triangle (a i) (a j) (b (pair j)),
    dist_comm (a i) (b (pair i)), dist_comm (a j) (b (pair j))]

end Muat.ClassicalGeometry
