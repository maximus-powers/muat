import Mathlib.Topology.MetricSpace.Lipschitz
import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.Tactic

namespace Muat.ClassicalGeometry

open scoped NNReal
variable {X : Type*} [PseudoMetricSpace X]

/-- In the all-landmark lower formula the evaluating point attains the supremum. -/
theorem lawvere_metric_yoneda_sup {L : ℝ≥0} {F : X → ℝ} (hF : LipschitzWith L F) (a : X) :
    IsGreatest (Set.range fun p => F p - L * dist p a) (F a) := by
  refine ⟨⟨a, by simp⟩, ?_⟩
  rintro _ ⟨p, rfl⟩
  change F p - L * dist p a ≤ F a
  linarith [hF.le_add_mul p a]

/-- The evaluating point also attains the all-landmark upper infimum. -/
theorem lawvere_metric_yoneda_inf {L : ℝ≥0} {F : X → ℝ} (hF : LipschitzWith L F) (a : X) :
    IsLeast (Set.range fun p => F p + L * dist p a) (F a) := by
  refine ⟨⟨a, by simp⟩, ?_⟩
  rintro _ ⟨p, rfl⟩
  simpa only [dist_comm a p] using hF.le_add_mul a p

/-- The greatest downward cone value among the observed probe labels. -/
noncomputable def kanLowerEnvelope (P : Finset X) (hP : P.Nonempty)
    (L : ℝ≥0) (F : X → ℝ) (a : X) : ℝ :=
  P.sup' hP (fun p => F p - L * dist p a)

/-- The least upward cone value among the observed probe labels. -/
noncomputable def kanUpperEnvelope (P : Finset X) (hP : P.Nonempty)
    (L : ℝ≥0) (F : X → ℝ) (a : X) : ℝ :=
  P.inf' hP (fun p => F p + L * dist p a)

variable (P : Finset X) (hP : P.Nonempty) (L : ℝ≥0) (F : X → ℝ)

/-- The cone formulas preserve the specified Lipschitz constant even for arbitrary labels. -/
theorem kan_envelopes_lipschitz :
    LipschitzWith L (kanLowerEnvelope P hP L F) ∧
    LipschitzWith L (kanUpperEnvelope P hP L F) := by
  constructor
  · apply LipschitzWith.of_le_add_mul L
    intro a b
    apply Finset.sup'_le
    intro p hp
    have h := Finset.le_sup' (fun p => F p - L * dist p b) hp
    change _ ≤ kanLowerEnvelope P hP L F b at h
    have ht := mul_le_mul_of_nonneg_left (dist_triangle p a b) L.coe_nonneg
    linarith
  · apply LipschitzWith.of_le_add_mul L
    intro a b
    obtain ⟨p, hp, heq⟩ := Finset.exists_mem_eq_inf' hP (fun p => F p + L * dist p b)
    have h := Finset.inf'_le (fun p => F p + L * dist p a) hp
    change kanUpperEnvelope P hP L F a ≤ _ at h
    change kanUpperEnvelope P hP L F b = _ at heq
    have ht := mul_le_mul_of_nonneg_left (dist_triangle p b a) L.coe_nonneg
    rw [dist_comm b a] at ht
    linarith

/-- Pointwise-order adjunctions: the lower and upper cone constructions are left and
right adjoint to restriction of a Lipschitz observable to the panel. -/
theorem kan_envelopes_restriction_adjunction {G : X → ℝ} (hG : LipschitzWith L G) :
    ((∀ a, kanLowerEnvelope P hP L F a ≤ G a) ↔ ∀ p ∈ P, F p ≤ G p) ∧
    ((∀ a, G a ≤ kanUpperEnvelope P hP L F a) ↔ ∀ p ∈ P, G p ≤ F p) := by
  constructor
  · constructor
    · intro bound p hp
      have self : F p ≤ kanLowerEnvelope P hP L F p := by
        simpa only [kanLowerEnvelope, dist_self, mul_zero, sub_zero] using
          Finset.le_sup' (fun x => F x - L * dist x p) hp
      exact self.trans (bound p)
    · intro samples a
      apply Finset.sup'_le
      intro p hp
      linarith [samples p hp, hG.le_add_mul p a]
  · constructor
    · intro bound p hp
      have self : kanUpperEnvelope P hP L F p ≤ F p := by
        simpa only [kanUpperEnvelope, dist_self, mul_zero, add_zero] using
          Finset.inf'_le (fun x => F x + L * dist x p) hp
      exact (bound p).trans self
    · intro samples a
      apply Finset.le_inf'
      intro p hp
      rw [dist_comm p a]
      exact (hG.le_add_mul a p).trans (add_le_add_right (samples p hp) _)

/-- Every Lipschitz extension of the observed labels lies between the two cones. -/
theorem kan_envelopes_bracket {G : X → ℝ} (hG : LipschitzWith L G)
    (agree : ∀ p ∈ P, G p = F p) (a : X) :
    kanLowerEnvelope P hP L F a ≤ G a ∧ G a ≤ kanUpperEnvelope P hP L F a := by
  obtain ⟨left, right⟩ := kan_envelopes_restriction_adjunction P hP L F hG
  exact ⟨left.mpr (fun p hp => (agree p hp).ge) a, right.mpr (fun p hp => (agree p hp).le) a⟩

/-- For consistent labels both extremizers interpolate every observed value. -/
theorem kan_envelopes_interpolate (hF : LipschitzOnWith L F (P : Set X)) (p : X) (hp : p ∈ P) :
    kanLowerEnvelope P hP L F p = F p ∧ kanUpperEnvelope P hP L F p = F p := by
  have sample (j : X) (hj : j ∈ P) : |F j - F p| ≤ L * dist j p := by
    simpa only [Real.dist_eq] using hF.dist_le_mul j hj p hp
  constructor
  · apply le_antisymm (Finset.sup'_le hP _ (fun j hj => ?_))
    · simpa only [kanLowerEnvelope, dist_self, mul_zero, sub_zero] using
          Finset.le_sup' (fun x => F x - L * dist x p) hp
    · linarith [(abs_le.mp (sample j hj)).2]
  · apply le_antisymm _ (Finset.le_inf' hP _ (fun j hj => ?_))
    · simpa only [kanUpperEnvelope, dist_self, mul_zero, add_zero] using
          Finset.inf'_le (fun x => F x + L * dist x p) hp
    · linarith [(abs_le.mp (sample j hj)).1]

/-- Every value in the closed bracket occurs for an extension of the same finite data. -/
theorem kan_attainable_interval (hF : LipschitzOnWith L F (P : Set X)) (a : X) (y : ℝ) :
    (∃ G : X → ℝ, LipschitzWith L G ∧ (∀ p ∈ P, G p = F p) ∧ G a = y) ↔
      kanLowerEnvelope P hP L F a ≤ y ∧ y ≤ kanUpperEnvelope P hP L F a := by
  constructor
  · rintro ⟨G, hG, eqP, rfl⟩
    exact kan_envelopes_bracket P hP L F hG eqP a
  · rintro ⟨hl, hu⟩
    obtain ⟨hlo, hhi⟩ := kan_envelopes_lipschitz P hP L F
    refine ⟨fun x => max (kanLowerEnvelope P hP L F x) (min (kanUpperEnvelope P hP L F x) y),
      by simpa using hlo.max (hhi.min_const y), ?_, ?_⟩
    · intro p hp
      obtain ⟨h₁, h₂⟩ := kan_envelopes_interpolate P hP L F hF p hp
      simp only [h₁, h₂, max_eq_left (min_le_left ..)]
    · simp only [min_eq_right hu, max_eq_right hl]

private theorem midpoint_loss {lo hi : ℝ} (order : lo ≤ hi) (y : ℝ) :
    (hi - lo) / 2 ≤ max |y - lo| |y - hi| ∧
    (max |y - lo| |y - hi| = (hi - lo) / 2 ↔ y = (lo + hi) / 2) := by
  have h₁ := (le_abs_self (y-lo)).trans (le_max_left |y-lo| |y-hi|)
  have h₂ := (neg_le_abs (y-hi)).trans (le_max_right |y-lo| |y-hi|)
  refine ⟨by linarith, ⟨fun _ => by linarith, ?_⟩⟩
  rintro rfl
  rw [abs_of_nonneg (by linarith : 0 ≤ (lo+hi)/2-lo),
    abs_of_nonpos (by linarith : (lo+hi)/2-hi ≤ 0)]
  apply le_antisymm (max_le (by linarith) (by linarith))
  exact (by linarith : (hi-lo)/2 ≤ (lo+hi)/2-lo).trans (le_max_left ..)

/-- The midpoint of the two admissible extrema is the unique pointwise minimax decoder.
The radius is data dependent and bounded by the slope times nearest-probe distance. -/
theorem kan_midpoint_minimax_optimal (hF : LipschitzOnWith L F (P : Set X)) (a : X) :
    let lo := kanLowerEnvelope P hP L F a
    let hi := kanUpperEnvelope P hP L F a
    let c := (lo + hi) / 2
    let r := (hi - lo) / 2
    (∀ G : X → ℝ, LipschitzWith L G → (∀ p ∈ P, G p = F p) → |G a - c| ≤ r) ∧
    r ≤ L * P.inf' hP (fun p => dist p a) ∧
    ∀ y : ℝ, r ≤ max |y-lo| |y-hi| ∧ (max |y-lo| |y-hi| = r ↔ y = c) := by
  intro lo hi c r
  have hadm := (kan_envelopes_lipschitz P hP L F).1
  have hb := (kan_envelopes_bracket P hP L F hadm
    (fun p hp => (kan_envelopes_interpolate P hP L F hF p hp).1) a).2
  refine ⟨?_, ?_, midpoint_loss hb⟩
  · intro G hG hagree
    obtain ⟨hl, hu⟩ := kan_envelopes_bracket P hP L F hG hagree a
    change lo ≤ G a at hl
    change G a ≤ hi at hu
    dsimp [c, r]
    apply abs_le.mpr
    constructor <;> linarith
  · obtain ⟨p, hp, hnear⟩ := Finset.exists_mem_eq_inf' hP (fun p => dist p a)
    have h₁ := Finset.le_sup' (fun p => F p - L * dist p a) hp
    have h₂ := Finset.inf'_le (fun p => F p + L * dist p a) hp
    change F p - L * dist p a ≤ lo at h₁
    change hi ≤ F p + L * dist p a at h₂
    rw [hnear]
    dsimp [r]
    linarith

end Muat.ClassicalGeometry
