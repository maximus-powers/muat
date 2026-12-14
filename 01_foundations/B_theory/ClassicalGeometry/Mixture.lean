import ClassicalGeometry.ContinuousSelection
import Mathlib.Analysis.Convex.Topology

/-! A family can approach every behavioral error bound with continuous weights
up to an allowance iff the same allowance suffices on every finite simplex.
One architecture is chosen for a whole simplex, before its coordinates vary. -/

namespace Muat.ClassicalGeometry

open Set

variable {B : Type} [NormedAddCommGroup B] [NormedSpace ℝ B]
    {I : Type*} {W : I → Type*} [∀ i, TopologicalSpace (W i)]

private def barycenter {ι : Type} [Fintype ι] (b : ι → B) : (ι → ℝ) →ₗ[ℝ] B where
  toFun p := ∑ i, p i • b i
  map_add' := by intros; simp [add_smul, Finset.sum_add_distrib]
  map_smul' := by intros; simp [Finset.smul_sum, mul_smul]

/-- The same allowance that handles one list of behaviors suffices for all
tasks served by arbitrary blends of this list. The coefficients of the free
predictor need not vary continuously with its reading. -/
theorem fixed_mixture_iff (R : ∀ i, W i → B) (allowance : ℝ)
    {ι : Type} [Fintype ι] (b : ι → B) :
    (∀ δ : ℝ, 0 < δ → ∃ i, ∃ H : C(stdSimplex ℝ ι, W i),
      ∀ p, dist (R i (H p)) (∑ k, p.val k • b k) < allowance + δ) ↔
    (∀ (J Y : Type) [TopologicalSpace J] [CompactSpace J] [MetricSpace Y] [CompactSpace Y]
      (O : J → Y) (T : J → B), Continuous O → Continuous T →
      ∀ (a δ : ℝ), (∀ y, ∃ p ∈ stdSimplex ℝ ι,
        ∀ j, O j = y → dist (∑ k, p k • b k) (T j) < a) → 0 < δ →
      ∃ i, ∃ H : C(Y, W i), ∀ j, dist (R i (H (O j))) (T j) < a + (allowance + δ)) := by
  classical
  constructor
  · intro mix J Y _ _ _ _ O T hO hT a δ localFit hδ
    obtain ⟨p, hp, hfit⟩ := (affine_selection_iff hO hT (barycenter b).toAffineMap
      (convex_stdSimplex ℝ ι)).mpr localFit
    obtain ⟨i, H, hH⟩ := mix δ hδ
    let g : C(Y, stdSimplex ℝ ι) := ⟨fun y => ⟨p y, hp y⟩, p.continuous.subtype_mk hp⟩
    refine ⟨i, H.comp g, fun j => ?_⟩
    rw [add_comm]
    exact lt_of_le_of_lt (dist_triangle _ ((barycenter b) (p (O j))) _)
      (add_lt_add (hH (g (O j))) (hfit j))
  · intro universal δ hδ
    let T : stdSimplex ℝ ι → B := fun p => ∑ k, p.val k • b k
    have hT : Continuous T := by
      unfold T
      exact continuous_finset_sum _ fun k _ =>
        ((continuous_apply k).comp continuous_subtype_val).smul continuous_const
    have h : ∀ y : stdSimplex ℝ ι, ∃ p ∈ stdSimplex ℝ ι,
        ∀ j, id j = y → dist (∑ k, p k • b k) (T j) < δ / 2 := by
      intro y
      refine ⟨y.val, y.property, ?_⟩
      rintro j rfl
      change dist (T j) (T j) < δ / 2
      simpa using half_pos hδ
    obtain ⟨i, H, hH⟩ := universal _ _ id T continuous_id hT _ _ h (half_pos hδ)
    rw [add_left_comm (δ / 2) allowance, add_halves] at hH
    exact ⟨i, H, hH⟩

/-- Error bounds are strict so equality of the infima requires no minimizers.
Set the allowance to zero for universality. The predictor A may be discontinuous. The reading space is compact and may
contain additional unattained readings. -/
theorem finite_mixtures_iff (R : ∀ i, W i → B) (allowance : ℝ) :
    (∀ (ι : Type) [Fintype ι] (b : ι → B) (δ : ℝ), 0 < δ →
      ∃ i, ∃ H : C(stdSimplex ℝ ι, W i),
        ∀ p, dist (R i (H p)) (∑ k, p.val k • b k) < allowance + δ) ↔
    (∀ (J Y : Type) [TopologicalSpace J] [CompactSpace J] [MetricSpace Y] [CompactSpace Y]
      (O : J → Y) (T : J → B), Continuous O → Continuous T →
      ∀ (A : Y → B) (a δ : ℝ), (∀ j, dist (A (O j)) (T j) < a) → 0 < δ →
      ∃ i, ∃ H : C(Y, W i), ∀ j, dist (R i (H (O j))) (T j) < a + (allowance + δ)) := by
  classical
  constructor
  · intro mix J Y _ _ _ _ O T hO hT A a δ hA hδ
    let U (y : Y) := (O '' {j | a ≤ dist (A y) (T j)})ᶜ
    have hopen (y) : IsOpen (U y) := by
      have hc : IsClosed {j | a ≤ dist (A y) (T j)} :=
        isClosed_le continuous_const (continuous_const.dist hT)
      exact (hc.isCompact.image hO).isClosed.isOpen_compl
    have cover : univ ⊆ ⋃ y, U y := by
      intro y _
      refine mem_iUnion.mpr ⟨y, ?_⟩
      rintro ⟨j, hj, rfl⟩
      exact not_le_of_gt (hA j) hj
    obtain ⟨s, hs⟩ := isCompact_univ.elim_finite_subcover U hopen cover
    let b : s → B := fun i => A i
    have localFit : ∀ y, ∃ p ∈ stdSimplex ℝ s,
        ∀ j, O j = y → dist ((barycenter b).toAffineMap p) (T j) < a := by
      intro y
      obtain ⟨i, hi⟩ := mem_iUnion.mp (hs (mem_univ y))
      obtain ⟨his, hgood⟩ := mem_iUnion.mp hi
      let k : s := ⟨i, his⟩
      refine ⟨Pi.single k 1, single_mem_stdSimplex ℝ k, ?_⟩
      intro j hj
      have he : dist (b k) (T j) < a :=
        lt_of_not_ge fun h => hgood ⟨j, h, hj⟩
      change dist (∑ l, (Pi.single k (1 : ℝ) : s → ℝ) l • b l) (T j) < a
      simpa [Pi.single_apply, ite_smul] using he
    exact (fixed_mixture_iff R allowance b).mp (mix s b) J Y O T hO hT a δ localFit hδ
  · intro universal ι _ b δ hδ
    let T : stdSimplex ℝ ι → B := fun p => ∑ k, p.val k • b k
    have hT : Continuous T := by
      unfold T
      exact continuous_finset_sum _ fun k _ =>
        ((continuous_apply k).comp continuous_subtype_val).smul continuous_const
    have h : ∀ j, dist (T (id j)) (T j) < δ / 2 := by
      intro j
      simpa using half_pos hδ
    obtain ⟨i, H, hH⟩ := universal _ _ id T continuous_id hT T _ _ h (half_pos hδ)
    rw [add_left_comm (δ / 2) allowance, add_halves] at hH
    exact ⟨i, H, hH⟩

end Muat.ClassicalGeometry
