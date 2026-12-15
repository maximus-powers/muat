import ClassicalGeometry.VectorFamily
import ClassicalGeometry.FiberModulus
import Mathlib.Topology.Order.Compact

namespace Muat.ClassicalGeometry

open Set
open scoped BigOperators NNReal

noncomputable section

/-- A prescribed Lipschitz constant and uniform error are feasible exactly when
every pair of targets satisfies the corresponding observation inequality. The
coordinatewise lower McShane--Whitney envelope constructs the predictor on all of Z. -/
theorem exists_lipschitz_predictor_iff {J K Z : Type*}
    [MetricSpace J] [CompactSpace J] [Nonempty J] [MetricSpace K] [CompactSpace K]
    [MetricSpace Z] {d : ℕ} (O : J → Z) (hO : Continuous O)
    (T : J → C(K, Fin d → ℝ)) (hT : Continuous T) (L : ℝ≥0) {r : ℝ} (hr : 0 ≤ r) :
    (∃ A : Z → C(K, Fin d → ℝ), LipschitzWith L A ∧ ∀ j, dist (A (O j)) (T j) ≤ r) ↔
      ∀ j k, dist (T j) (T k) ≤ 2*r + L * dist (O j) (O k) := by
  classical
  constructor
  · rintro ⟨A, hA, fit⟩ j k
    have left := fit j
    rw [dist_comm] at left
    calc dist (T j) (T k) ≤ dist (T j) (A (O j)) + dist (A (O j)) (A (O k)) +
        dist (A (O k)) (T k) := (dist_triangle _ _ _).trans
          (add_le_add_right (dist_triangle _ (A (O j)) _) _)
      _ ≤ _ := by linarith only [left, fit k, hA.dist_le_mul (O j) (O k)]
  · intro pair
    let v (z : Z) (x : K) (i : Fin d) (j : J) : ℝ := T j x i - L * dist z (O j)
    let e (z : Z) (x : K) (i : Fin d) := ⨆ j, v z x i j
    have vc (z : Z) (i : Fin d) : Continuous (fun p : K × J => v z p.1 i p.2) := by
      dsimp [v]
      fun_prop
    have bdd (z : Z) (x : K) (i : Fin d) : BddAbove (range (v z x i)) := by
      have c : Continuous (v z x i) := (vc z i).comp (continuous_const.prod_mk continuous_id)
      exact (isCompact_range c).bddAbove
    have ec (z : Z) (i : Fin d) : Continuous (fun x => e z x i) := by
      simpa [e, iSup] using (isCompact_univ : IsCompact (univ : Set J)).continuous_sSup (vc z i)
    let A (z : Z) : C(K, Fin d → ℝ) :=
      ⟨fun x i => e z x i - r, continuous_pi (fun i => (ec z i).sub continuous_const)⟩
    have side (z z' : Z) (x : K) (i : Fin d) : e z x i ≤ e z' x i + L * dist z z' := by
      apply ciSup_le
      intro j
      have lo : v z' x i j ≤ e z' x i := le_ciSup (bdd z' x i) j
      have tri := mul_le_mul_of_nonneg_left (dist_triangle_left z' (O j) z) L.coe_nonneg
      dsimp [v] at lo ⊢
      linarith only [lo, tri]
    refine ⟨A, LipschitzWith.of_dist_le_mul (fun z z' => ?_), fun j => ?_⟩
    · apply (ContinuousMap.dist_le (mul_nonneg L.coe_nonneg dist_nonneg)).mpr
      intro x
      apply (dist_pi_le_iff (mul_nonneg L.coe_nonneg dist_nonneg)).mpr
      intro i
      rw [Real.dist_eq, abs_le]
      change -(↑L * dist z z') ≤ (e z x i - r) - (e z' x i - r) ∧
        (e z x i - r) - (e z' x i - r) ≤ ↑L * dist z z'
      have yz := side z' z x i
      rw [dist_comm z' z] at yz
      constructor <;> linarith only [yz, side z z' x i]
    · apply (ContinuousMap.dist_le hr).mpr
      intro x
      apply (dist_pi_le_iff hr).mpr
      intro i
      rw [Real.dist_eq, abs_le]
      change -r ≤ (e (O j) x i - r) - T j x i ∧ (e (O j) x i - r) - T j x i ≤ r
      have low : v (O j) x i j ≤ e (O j) x i := le_ciSup (bdd (O j) x i) j
      simp only [v, dist_self, mul_zero, sub_zero] at low
      have high : e (O j) x i ≤ T j x i + 2*r := by
        apply ciSup_le
        intro k
        have t := (dist_le_pi_dist (T k x) (T j x) i).trans
          ((ContinuousMap.dist_apply_le_dist x).trans (pair k j))
        rw [Real.dist_eq, dist_comm (O k) (O j)] at t
        dsimp [v]
        linarith only [le_abs_self (T k x i - T j x i), t]
      constructor <;> linarith only [low, high]

/-- Uniform error strictly below a given tolerance from one fixed observation.
The common margin makes this formulation meaningful even for decoder classes
which include unbounded functions. -/
def FixedPanelSynthesis {J K Z : Type*} [MetricSpace K] [CompactSpace K] [MetricSpace Z]
    {d : ℕ} (O : J → Z) (T : J → C(K, Fin d → ℝ)) (B : Set C(K, ℝ)) (ε : ℝ) : Prop :=
  ∃ M : ℕ, ∃ b : Fin M → B,
    ∀ D : Set (range O → Fin d → Fin M → ℝ), UniformDecoderDense D →
      ∃ H ∈ D, ∃ e : ℝ, 0 ≤ e ∧ e < ε ∧ ∀ j x i,
        |basisHead (fun k => (b k : C(K, ℝ))) (H (rangeFactorization O j) i) x - T j x i| ≤ e

/-- A finite linear head from a dense dictionary can synthesize at a strict
tolerance exactly when the target diameter of every observation fiber is less
than twice that tolerance. The bank is chosen before the dense decoder class. -/
theorem fixed_panel_synthesis_iff {J K Z : Type*}
    [MetricSpace J] [CompactSpace J] [Nonempty J] [MetricSpace K] [CompactSpace K] [Nonempty K]
    [MetricSpace Z] {d : ℕ} (O : J → Z) (hO : Continuous O)
    (T : J → C(K, Fin d → ℝ)) (hT : Continuous T) (B : Set C(K, ℝ))
    (dense : Dense (Submodule.span ℝ B : Set C(K, ℝ))) {ε : ℝ} (hε : 0 < ε) :
    FixedPanelSynthesis O T B ε ↔ ∀ j k, O j = O k → dist (T j) (T k) < 2*ε := by
  classical
  constructor
  · rintro ⟨M, b, h⟩
    have hu : UniformDecoderDense (univ : Set (range O → Fin d → Fin M → ℝ)) := by
      intro w _ δ hδ
      exact ⟨w, mem_univ _, fun z => by simpa using hδ⟩
    obtain ⟨H, _, e, he, hε', hfit⟩ := h univ hu
    intro j k hjk
    have obs : rangeFactorization O j = rangeFactorization O k := Subtype.ext hjk
    apply lt_of_le_of_lt (b := 2*e) _ (by linarith)
    apply (ContinuousMap.dist_le (by positivity)).mpr
    intro x
    apply (dist_pi_le_iff (by positivity)).mpr
    intro i
    have hj := hfit j x i
    have hk := hfit k x i
    rw [obs] at hj
    rw [Real.dist_eq, abs_le]
    rw [abs_le] at hj hk
    constructor <;> linarith [hj.1, hj.2, hk.1, hk.2]
  · intro fiber
    obtain ⟨r, hr, hgap, L, pair⟩ := compact_fiber_affine_modulus O T hO hT hε fiber
    obtain ⟨A, hA, fit⟩ := (exists_lipschitz_predictor_iff O hO T hT L hr).mpr pair
    letI : CompactSpace (range O) := isCompact_iff_compactSpace.mp (isCompact_range hO)
    let F : Set C(K, Fin d → ℝ) := {0}
    let f : F := ⟨0, mem_singleton _⟩
    let U (j : F × range O) := A j.2.val
    have hU : Continuous U := hA.continuous.comp (continuous_subtype_val.comp continuous_snd)
    let t := ε-r
    have ht : 0 < t := sub_pos.mpr hgap
    obtain ⟨P, M, b, Φ, hΦ, app, _⟩ :=
      vector_compact_muat F isCompact_singleton U hU B dense ht
    let read (z : range O) := vectorPanelRequest F P (f,z)
    have cread : Continuous read := by
      change Continuous (fun z : range O => ((vectorPanelRequest F P (f,z)).1, z))
      exact (continuous_const (y := (⟨vectorPanelReading P f, f, f.property, rfl⟩ :
        VectorPanelImage F P))).prod_mk continuous_id
    let basis := fun k => (b k : C(K, ℝ))
    let C := ∑ k, ‖basis k‖
    have hC : 0 ≤ C := Finset.sum_nonneg fun k _ => norm_nonneg _
    have hCp : 0 < C + 1 := by linarith
    refine ⟨M, b, ?_⟩
    intro D hdense
    obtain ⟨H, hH, close⟩ := hdense (Φ ∘ read) (hΦ.comp cread) _ (div_pos (by positivity : 0 < t/4) hCp)
    refine ⟨H, hH, r+3*t/4, by positivity, by dsimp [t]; linarith, ?_⟩
    intro j x i
    let z := rangeFactorization O j
    have w := (lt_div_iff₀ hCp).mp (close z)
    have row := dist_le_pi_dist (H z) (Φ (read z)) i
    have hs := (basisHead_stable basis (H z i) (Φ (read z) i)).trans
      (mul_le_mul_of_nonneg_right row hC)
    have h₁ := (ContinuousMap.dist_apply_le_dist x).trans hs
    have h₂ := app (f,z) x i
    have h₃ := (dist_le_pi_dist (A (O j) x) (T j x) i).trans
      ((ContinuousMap.dist_apply_le_dist x).trans (fit j))
    change dist (H z) (Φ (read z)) * (C+1) < t/4 at w
    change dist (basisHead basis (H z i) x) (basisHead basis (Φ (read z) i) x) ≤
      dist (H z) (Φ (read z)) * C at h₁
    change |basisHead basis (Φ (read z) i) x - A (O j) x i| ≤ t/2 at h₂
    rw [← Real.dist_eq] at h₂ ⊢
    calc
      _ ≤ dist (basisHead basis (H z i) x) (basisHead basis (Φ (read z) i) x) +
          dist (basisHead basis (Φ (read z) i) x) (A (O j) x i) +
          dist (A (O j) x i) (T j x i) := (dist_triangle _ _ _).trans
            (add_le_add_right (dist_triangle _ _ _) _)
      _ ≤ _ := by linarith only [h₁, h₂, h₃, w, dist_nonneg (x := H z) (y := Φ (read z))]


/-- A pair of tasks witnesses the exact least uniform error for a prescribed
sensitivity of the realized predictor. In particular the infimum is attained. -/
theorem optimal_lipschitz_radius {J K Z : Type*}
    [MetricSpace J] [CompactSpace J] [Nonempty J] [MetricSpace K] [CompactSpace K]
    [MetricSpace Z] {d : ℕ} (O : J → Z) (hO : Continuous O)
    (T : J → C(K, Fin d → ℝ)) (hT : Continuous T) (L : ℝ≥0) :
    ∃ j k : J, IsLeast
      {r : ℝ | ∃ A : Z → C(K, Fin d → ℝ), LipschitzWith L A ∧
        ∀ i, dist (A (O i)) (T i) ≤ r}
      ((dist (T j) (T k) - L * dist (O j) (O k)) / 2) := by
  let gap : J × J → ℝ := fun p => dist (T p.1) (T p.2) - L * dist (O p.1) (O p.2)
  have hc : Continuous gap := ((hT.comp continuous_fst).dist (hT.comp continuous_snd)).sub
    (continuous_const.mul ((hO.comp continuous_fst).dist (hO.comp continuous_snd)))
  obtain ⟨⟨j,k⟩, _, hmax⟩ := isCompact_univ.exists_isMaxOn univ_nonempty hc.continuousOn
  have hbound (a b : J) : gap (a,b) ≤ gap (j,k) := hmax (mem_univ (a,b))
  have hn : 0 ≤ gap (j,k) / 2 := by
    have hz : gap (j,j) = 0 := by simp [gap]
    exact div_nonneg (hz ▸ hbound j j) (by norm_num)
  refine ⟨j, k, (exists_lipschitz_predictor_iff O hO T hT L hn).mpr ?_, ?_⟩
  · intro a b
    have h := hbound a b
    dsimp [gap] at h ⊢
    linarith
  · rintro r ⟨A, hA, hfit⟩
    have hr : 0 ≤ r := dist_nonneg.trans (hfit j)
    have h := (exists_lipschitz_predictor_iff O hO T hT L hr).mp ⟨A, hA, hfit⟩ j k
    linarith

end
end Muat.ClassicalGeometry
