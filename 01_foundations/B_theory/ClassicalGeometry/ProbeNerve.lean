import Mathlib.CategoryTheory.Yoneda
import Mathlib.Data.Setoid.Basic

namespace Muat.ClassicalGeometry

open CategoryTheory Opposite
universe v w u t

private theorem quotient_factor_iff {Θ V : Type*} (s : Setoid Θ) (T : Θ → V) :
    (∃! D : Quotient s → V, ∀ θ, D ⟦θ⟧ = T θ) ↔
      ∀ θ θ', s.r θ θ' → T θ = T θ' := by
  constructor
  · rintro ⟨D, hD, _⟩ θ θ' h
    rw [← hD θ, ← hD θ']
    exact congrArg D (Quotient.sound h)
  · intro invariant
    refine ⟨Quotient.lift T (fun _ _ h => invariant _ _ h), fun _ => rfl, ?_⟩
    intro D hD
    funext a
    exact Quotient.inductionOn a hD

section Categories

variable {C : Type u} [Category.{v} C] {P : Type t} [Category.{w} P]

/-- Yoneda's bijection in the form of its actual evaluation function. -/
theorem yoneda_identity_bijection (A : C) (F : Cᵒᵖ ⥤ Type v) :
    Function.Bijective (fun α : yoneda.obj A ⟶ F => α.app (op A) (𝟙 A)) :=
  yonedaEquiv.bijective

/-- The same identity evaluation is natural contravariantly in the representing
object and covariantly in the presheaf. -/
theorem yoneda_identity_naturality {A B : C} {F G : Cᵒᵖ ⥤ Type v}
    (g : B ⟶ A) (α : yoneda.obj A ⟶ F) (β : F ⟶ G) :
    yonedaEquiv ((yoneda.map g ≫ α) ≫ β) = β.app (op B) (F.map g.op (yonedaEquiv α)) := by
  rw [yonedaEquiv_comp, yonedaEquiv_naturality]

theorem yoneda_fully_faithful_on_homs (A B : C) :
    Function.Bijective ((yoneda (C := C)).map : (A ⟶ B) → (yoneda.obj A ⟶ yoneda.obj B)) :=
  ⟨yoneda.map_injective, yoneda.map_surjective⟩

theorem yoneda_iso_iff (A B : C) :
    Nonempty (yoneda.obj A ≅ yoneda.obj B) ↔ Nonempty (A ≅ B) :=
  ⟨Nonempty.map Yoneda.fullyFaithful.preimageIso, Nonempty.map yoneda.mapIso⟩

/-- Restriction along the probe functor acts on presheaves and their natural maps. -/
def restrictProbes (J : P ⥤ C) : (Cᵒᵖ ⥤ Type v) ⥤ Pᵒᵖ ⥤ Type v :=
  (whiskeringLeft Pᵒᵖ Cᵒᵖ (Type v)).obj J.op

def probeNerve (J : P ⥤ C) : C ⥤ Pᵒᵖ ⥤ Type v :=
  yoneda ⋙ restrictProbes J

/-- Restriction evaluates a full natural transformation at the selected probe. -/
theorem probe_nerve_restriction {J : P ⥤ C} {A : C} {F : Cᵒᵖ ⥤ Type v}
    (α : yoneda.obj A ⟶ F) (Y : P) (h : J.obj Y ⟶ A) :
    ((restrictProbes J).map α).app (op Y) h = α.app (op (J.obj Y)) h := rfl

/-- A morphism on nerve profiles acts by postcomposition on probe arrows. -/
theorem probe_nerve_map_apply (J : P ⥤ C) {A B : C} (g : A ⟶ B) (Y : P) (h : J.obj Y ⟶ A) :
    ((probeNerve J).map g).app (op Y) h = h ≫ g := rfl

/-- A restricted nerve is faithful precisely when its probe objects separate parallel arrows. -/
theorem probe_nerve_faithful_iff (J : P ⥤ C) :
    (probeNerve J).Faithful ↔
      ∀ {A B : C} (g g' : A ⟶ B), (∀ Y (h : J.obj Y ⟶ A), h ≫ g = h ≫ g') → g = g' := by
  constructor
  · intro hF A B g g' agree
    apply hF.map_injective
    ext Y h
    exact agree Y.unop h
  · intro separate
    constructor
    intro A B g g' same
    apply separate g g'
    intro Y h
    exact congrArg (fun α : (probeNerve J).obj A ⟶ (probeNerve J).obj B => α.app (op Y) h) same

/-- Targets factor through attained restricted profiles exactly when they are
constant on the fibers. Uniqueness is on the image, including when it is empty. -/
theorem probe_nerve_factor_iff (J : P ⥤ C) {V : Type*} (T : C → V) :
    (∃! D : Set.range (probeNerve J).obj → V,
      ∀ A, D ⟨(probeNerve J).obj A, ⟨A, rfl⟩⟩ = T A) ↔
      ∀ A B, (probeNerve J).obj A = (probeNerve J).obj B → T A = T B := by
  constructor
  · rintro ⟨D, hD, _⟩ A B h
    rw [← hD A, ← hD B]
    exact congrArg D (Subtype.ext h)
  · intro invariant
    classical
    let D (y : Set.range (probeNerve J).obj) := T (Classical.choose y.property)
    have hD (A : C) : D ⟨(probeNerve J).obj A, ⟨A, rfl⟩⟩ = T A :=
      invariant _ _ (Classical.choose_spec (show (probeNerve J).obj A ∈ Set.range (probeNerve J).obj
        from ⟨A, rfl⟩))
    refine ⟨D, hD, ?_⟩
    intro D' hD'
    funext y
    obtain ⟨y, A, rfl⟩ := y
    exact (hD' A).trans (hD A).symm

/-- The equivalence for a decoder receiving a restricted profile up to natural isomorphism. -/
def probeProfileIso (J : P ⥤ C) : Setoid C where
  r A B := Nonempty ((probeNerve J).obj A ≅ (probeNerve J).obj B)
  iseqv :=
    ⟨fun _ => ⟨Iso.refl _⟩, fun ⟨i⟩ => ⟨i.symm⟩, fun ⟨i⟩ ⟨j⟩ => ⟨i.trans j⟩⟩

theorem probe_nerve_iso_factor_iff (J : P ⥤ C) {V : Type*} (T : C → V) :
    (∃! D : Quotient (probeProfileIso J) → V, ∀ A, D ⟦A⟧ = T A) ↔
      ∀ A B, Nonempty ((probeNerve J).obj A ≅ (probeNerve J).obj B) → T A = T B :=
  quotient_factor_iff (probeProfileIso J) T

end Categories

/-- A behavioral class is the entire fiber of the realization, irrespective of
whether a particular gauge group is known to generate that fiber. -/
abbrev BehavioralQuotient {Θ B : Type*} (R : Θ → B) := Quotient (Setoid.ker R)

theorem behavioral_quotient_descent {Θ B V : Type*} (R : Θ → B) (T : Θ → V) :
    (∃! D : BehavioralQuotient R → V, ∀ θ, D ⟦θ⟧ = T θ) ↔
      ∀ θ θ', R θ = R θ' → T θ = T θ' :=
  quotient_factor_iff (Setoid.ker R) T

/-- Instantiate with a probe readout or a target operator at a fixed request. -/
theorem behavioral_readout_unique {Θ B V : Type*} (R : Θ → B) (S : B → V) :
    ∃! D : BehavioralQuotient R → V, ∀ θ, D ⟦θ⟧ = S (R θ) :=
  (behavioral_quotient_descent R (S ∘ R)).mpr fun _ _ h => congrArg S h

theorem behavioral_class_eq_iff {Θ X V : Type*} (R : Θ → X → V) (a b : Θ) :
    (⟦a⟧ : BehavioralQuotient R) = ⟦b⟧ ↔ ∀ x, R a x = R b x := by
  constructor
  · intro h
    exact congrFun (show R a = R b from Quotient.exact h)
  · intro h
    exact Quotient.sound (funext h : R a = R b)

end Muat.ClassicalGeometry
