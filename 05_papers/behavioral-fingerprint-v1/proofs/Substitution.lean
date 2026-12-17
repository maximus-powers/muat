import Comparison

/-! A fingerprint can replace a subject up to its within-family copy cost.
The two weighted cases of Proposition 5 share the same substitution argument.
The flag selects continuous generators (true) or arbitrary rules (false). -/

noncomputable section
namespace Muat.Substitution

variable {B : Type*} [NormedAddCommGroup B]
variable {X Y W : Type*} [TopologicalSpace X] [TopologicalSpace Y] [TopologicalSpace W]

/-- Uniform upper bounds for rules reading S and evaluated by R. -/
def bounds (c : Bool) (S : C(X, Y)) (T : C(X, B)) (R : C(W, B)) : Set ℝ :=
  {e | ∃ h : Y → W, (c = true → Continuous h) ∧ ∀ x, ‖T x - R (h (S x))‖ ≤ e}

def err (c : Bool) (S : C(X, Y)) (T : C(X, B)) (R : C(W, B)) : ℝ :=
  sInf (bounds c S T R)

theorem bounds_nonneg [Nonempty X] (c : Bool) (S : C(X, Y)) (T : C(X, B)) (R : C(W, B)) :
    0 ∈ lowerBounds (bounds c S T R) := by
  rintro e ⟨_, _, h⟩
  exact (norm_nonneg _).trans (h (Classical.arbitrary X))

theorem bounds_nonempty [CompactSpace X] [Nonempty W]
    (c : Bool) (S : C(X, Y)) (T : C(X, B)) (R : C(W, B)) :
    (bounds c S T R).Nonempty := by
  let w := Classical.arbitrary W
  have hc := (T.continuous.sub (continuous_const (y := R w))).norm
  obtain ⟨b, hb⟩ := (isCompact_range hc).bddAbove
  exact ⟨b, fun _ => w, fun _ => continuous_const, fun x => hb ⟨x, rfl⟩⟩

variable [Nonempty X] [CompactSpace X] [Nonempty W]

/-- With the identity observation this is the directed error of Comparison. -/
theorem id_continuous (T : C(X, B)) (R : C(W, B)) :
    err true (ContinuousMap.id X) T R = Muat.Comparison.d T R := by
  unfold err Muat.Comparison.d
  congr 1
  ext e
  constructor
  · rintro ⟨k, hk, h⟩
    exact ⟨⟨k, hk rfl⟩, h⟩
  · rintro ⟨k, h⟩
    exact ⟨k, fun _ => k.continuous, h⟩

/-- Every rule allowed for the fingerprint is available with the full subject. -/
theorem full_le (c : Bool) (S : C(X, Y)) (T : C(X, B)) (R : C(W, B)) :
    err c (ContinuousMap.id X) T R ≤ err c S T R := by
  apply csInf_le_csInf ⟨0, bounds_nonneg c (ContinuousMap.id X) T R⟩ (bounds_nonempty c S T R)
  rintro e ⟨h, hc, he⟩
  exact ⟨h ∘ S, fun a => (hc a).comp S.continuous, he⟩

/-- Uniform increase for each particular question and output model. -/
theorem increase_le_copy (c : Bool) (S : C(X, Y)) (F T : C(X, B)) (R : C(W, B))
    (hT : ∀ x z, ‖T x - T z‖ ≤ ‖F x - F z‖) :
    err c S T R - err c (ContinuousMap.id X) T R ≤ err c S F F := by
  apply le_csInf (bounds_nonempty c S F F)
  rintro a ⟨h, hc, ha⟩
  rw [sub_le_iff_le_add, ← sub_le_iff_le_add']
  apply le_csInf (bounds_nonempty c (ContinuousMap.id X) T R)
  rintro b ⟨g, gc, hb⟩
  rw [sub_le_iff_le_add']
  apply csInf_le ⟨0, bounds_nonneg c S T R⟩
  refine ⟨g ∘ h, fun e => (gc e).comp (hc e), fun x => ?_⟩
  exact (norm_sub_le_norm_sub_add_norm_sub _ (T (h (S x))) _).trans
    (add_le_add ((hT x _).trans (ha x)) (hb (h (S x))))

/-- The very same profile as both target and receiver attains the bound. -/
theorem increase_eq_copy (c : Bool) (S : C(X, Y)) (F : C(X, B)) :
    err c S F F - err c (ContinuousMap.id X) F F = err c S F F := by
  have h0 : err c (ContinuousMap.id X) F F = 0 := by
    apply le_antisymm
    · apply csInf_le ⟨0, bounds_nonneg c (ContinuousMap.id X) F F⟩
      exact ⟨id, fun _ => continuous_id, fun x => by simp⟩
    · exact le_csInf (bounds_nonempty c (ContinuousMap.id X) F F)
        (bounds_nonneg c (ContinuousMap.id X) F F)
  rw [h0, sub_zero]

end Muat.Substitution
