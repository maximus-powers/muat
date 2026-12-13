import Mathlib.Data.Fin.Tuple.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import Mathlib.Topology.Order.IntermediateValue
import ProbeTomography.Spec

namespace Muat.ProbeTomography

open scoped BigOperators

private lemma abs_relu_sub_relu_le (a b : ℝ) : |relu a - relu b| ≤ |a - b| := by
  dsimp [relu]
  rw [abs_le]
  constructor
  · cases le_total 0 b with
    | inl hb =>
      rw [max_eq_right hb]
      have h1 : a ≤ max 0 a := le_max_right 0 a
      have h2 : -|a - b| ≤ a - b := neg_abs_le (a - b)
      linarith
    | inr hb =>
      rw [max_eq_left hb]
      have h1 : 0 ≤ max 0 a := le_max_left 0 a
      have h2 : 0 ≤ |a - b| := abs_nonneg (a - b)
      linarith
  · cases le_total 0 a with
    | inl ha =>
      rw [max_eq_right ha]
      have h1 : b ≤ max 0 b := le_max_right 0 b
      have h2 : a - b ≤ |a - b| := le_abs_self (a - b)
      linarith
    | inr ha =>
      rw [max_eq_left ha]
      have h1 : 0 ≤ max 0 b := le_max_left 0 b
      have h2 : 0 ≤ |a - b| := abs_nonneg (a - b)
      linarith

private lemma clip01_mem_Icc (s : ℝ) : 0 ≤ clip01 s ∧ clip01 s ≤ 1 := by
  dsimp [clip01]
  exact ⟨le_max_left 0 _, max_le (by norm_num) (min_le_left 1 s)⟩

private lemma abs_clip01_sub_le (s z : ℝ) (hz0 : 0 ≤ z) (hz1 : z ≤ 1) :
    |clip01 s - z| ≤ |s - z| := by
  dsimp [clip01]
  rcases lt_trichotomy s 0 with hs0 | rfl | hs_pos
  · rw [min_eq_right (by linarith), max_eq_left (le_of_lt hs0),
      abs_of_nonpos (by linarith), abs_of_neg (by linarith)]
    linarith
  · simp [abs_of_nonpos (by linarith : -z ≤ 0)]
  · by_cases hs1 : s ≤ 1
    · rw [min_eq_right hs1, max_eq_right (le_of_lt hs_pos)]
    · push_neg at hs1
      rw [min_eq_left (le_of_lt hs1), max_eq_right (by norm_num),
        abs_of_nonneg (by linarith), abs_of_pos (by linarith)]
      linarith

theorem probe_gauge_and_cross_arch_invariant : ProbeGaugeAndCrossArchInvariantStmt := by
  intro X Y G₁ Θ₁ G₂ Θ₂ _ _ _ _ A₁ A₂ M probes φ w₁ w₂ g₁ h_eq
  rw [A₁.gauge_invariant, h_eq]

theorem fiber_radius_pointwise_lower_bound : FiberRadiusPointwiseLowerBoundStmt := by
  intro ΘA ΘB S Behav _ adm obs dS η s RA RB Ta θ₁ θ₂ _ _ w
  have htri : dist (Ta (RA θ₁)) (Ta (RA θ₂)) ≤
      dist (RB w) (Ta (RA θ₁)) + dist (RB w) (Ta (RA θ₂)) :=
    dist_triangle_left (Ta (RA θ₁)) (Ta (RA θ₂)) (RB w)
  have h1 : dist (RB w) (Ta (RA θ₁)) ≤
      max (dist (RB w) (Ta (RA θ₁))) (dist (RB w) (Ta (RA θ₂))) := le_max_left _ _
  have h2 : dist (RB w) (Ta (RA θ₂)) ≤
      max (dist (RB w) (Ta (RA θ₁))) (dist (RB w) (Ta (RA θ₂))) := le_max_right _ _
  linarith

theorem fiber_radius_extremum : FiberRadiusExtremumStmt := by
  intro ΘA ΘB S Behav _ hneB adm obs dS η s RA RB Ta H hH ⟨B, hB⟩
  obtain ⟨w₀⟩ := hneB
  obtain ⟨θ₀, hθ₀⟩ := hH
  refine le_csInf ⟨fiberWorstErr H RA RB Ta w₀, w₀, rfl⟩ ?_
  rintro e ⟨w, rfl⟩
  have hBddW : BddAbove {r : ℝ | ∃ θ ∈ H, r = dist (RB w) (Ta (RA θ))} := by
    refine ⟨dist (RB w) (Ta (RA θ₀)) + B, ?_⟩
    rintro r ⟨θ, hθ, rfl⟩
    have htri := dist_triangle (RB w) (Ta (RA θ₀)) (Ta (RA θ))
    have hdiam := hB θ₀ hθ₀ θ hθ
    linarith
  have hD_le : fiberTargetDiam H RA Ta ≤ 2 * fiberWorstErr H RA RB Ta w := by
    refine csSup_le ⟨dist (Ta (RA θ₀)) (Ta (RA θ₀)), θ₀, hθ₀, θ₀, hθ₀, rfl⟩ ?_
    rintro r ⟨θ₁, hθ₁, θ₂, hθ₂, rfl⟩
    have htri := dist_triangle_left (Ta (RA θ₁)) (Ta (RA θ₂)) (RB w)
    have hle1 : dist (RB w) (Ta (RA θ₁)) ≤ fiberWorstErr H RA RB Ta w :=
      le_csSup hBddW ⟨θ₁, hθ₁, rfl⟩
    have hle2 : dist (RB w) (Ta (RA θ₂)) ≤ fiberWorstErr H RA RB Ta w :=
      le_csSup hBddW ⟨θ₂, hθ₂, rfl⟩
    linarith
  linarith

theorem lipschitz_fill_distance_bound : LipschitzFillDistanceBoundStmt := by
  intro X _ M D probes f g L h εSamp hL _ _ hf hg hcov hsamp x hx
  obtain ⟨i, hi⟩ := hcov x hx
  have hf_i : |f x - f (probes i)| ≤ L * dist x (probes i) := hf x (probes i)
  have hg_i : |g (probes i) - g x| ≤ L * dist x (probes i) := by
    rw [abs_sub_comm]
    exact hg x (probes i)
  have hs_i : |f (probes i) - g (probes i)| ≤ εSamp := hsamp i
  have h_decomp : f x - g x =
      (f x - f (probes i)) + ((f (probes i) - g (probes i)) + (g (probes i) - g x)) := by ring
  have h_abs1 : |f x - g x| ≤
      |f x - f (probes i)| + |(f (probes i) - g (probes i)) + (g (probes i) - g x)| := by
    rw [h_decomp]
    exact abs_add_le _ _
  have h_abs2 : |(f (probes i) - g (probes i)) + (g (probes i) - g x)| ≤
      |f (probes i) - g (probes i)| + |g (probes i) - g x| := abs_add_le _ _
  have h_Lh : L * dist x (probes i) ≤ L * h := mul_le_mul_of_nonneg_left hi hL
  linarith

private lemma linear_collision_aux :
    ∀ (M k : ℕ), M < k → ∀ E : (Fin k → ℝ) →ₗ[ℝ] (Fin M → ℝ),
      ∃ c₁ c₂ : Fin k → ℝ, c₁ ≠ c₂ ∧ E c₁ = E c₂
  | 0, k, h0k, _E => by
    let i₀ : Fin k := ⟨0, h0k⟩
    refine ⟨0, fun _ => 1, ?_, ?_⟩
    · intro h_eq
      have : (0 : Fin k → ℝ) i₀ = (fun _ : Fin k => (1 : ℝ)) i₀ := congrFun h_eq i₀
      norm_num at this
    · funext j
      exact Fin.elim0 j
  | _M + 1, 0, h, _ => by omega
  | M + 1, k' + 1, hMk, E => by
    have hMk' : M < k' := Nat.lt_of_succ_lt_succ hMk
    let basis : Fin (k' + 1) → (Fin (k' + 1) → ℝ) :=
      fun j i => if i = j then 1 else 0
    by_cases h_all_zero : ∀ j : Fin (k' + 1), E (basis j) (Fin.last M) = 0
    · let emb : (Fin k' → ℝ) →ₗ[ℝ] (Fin (k' + 1) → ℝ) :=
        { toFun := fun c => Fin.snoc c 0
          map_add' := fun x y => by
            funext i; refine Fin.lastCases ?_ ?_ i <;> simp [Fin.snoc]
          map_smul' := fun r x => by
            funext i; refine Fin.lastCases ?_ ?_ i <;> simp [Fin.snoc] }
      let proj : (Fin (M + 1) → ℝ) →ₗ[ℝ] (Fin M → ℝ) :=
        { toFun := fun y r => y r.castSucc
          map_add' := fun _ _ => rfl
          map_smul' := fun _ _ => rfl }
      obtain ⟨c₁, c₂, hne, heq⟩ := linear_collision_aux M k' hMk' (proj.comp (E.comp emb))
      refine ⟨emb c₁, emb c₂, ?_, ?_⟩
      · intro h_emb
        apply hne
        funext r
        have := congrFun h_emb r.castSucc
        simpa [emb, Fin.snoc] using this
      · have hlast_zero : ∀ x : Fin (k' + 1) → ℝ, E x (Fin.last M) = 0 := by
          intro x
          have hx : x = ∑ j : Fin (k' + 1), x j • basis j := by
            funext i
            simp [basis, Finset.sum_apply]
          rw [hx, map_sum]
          simp [Finset.sum_apply, h_all_zero]
        funext i
        refine Fin.lastCases ?_ ?_ i
        · rw [hlast_zero, hlast_zero]
        · intro r
          exact congrFun heq r
    · push_neg at h_all_zero
      obtain ⟨j₀, hj₀⟩ := h_all_zero
      set α := E (basis j₀) (Fin.last M)
      let lift : (Fin k' → ℝ) →ₗ[ℝ] (Fin (k' + 1) → ℝ) :=
        { toFun := fun c => ∑ r : Fin k', c r • basis (j₀.succAbove r)
          map_add' := fun x y => by
            simp only [Pi.add_apply, add_smul, Finset.sum_add_distrib]
          map_smul' := fun s x => by
            simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply, mul_smul, ← Finset.smul_sum] }
      let killLast : (Fin k' → ℝ) →ₗ[ℝ] (Fin (k' + 1) → ℝ) :=
        { toFun := fun c => lift c - (E (lift c) (Fin.last M) / α) • basis j₀
          map_add' := fun x y => by
            funext i
            simp only [map_add, Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
            ring
          map_smul' := fun s x => by
            funext i
            simp only [map_smul, Pi.sub_apply, Pi.smul_apply, smul_eq_mul, RingHom.id_apply]
            ring }
      let proj : (Fin (M + 1) → ℝ) →ₗ[ℝ] (Fin M → ℝ) :=
        { toFun := fun y r => y r.castSucc
          map_add' := fun _ _ => rfl
          map_smul' := fun _ _ => rfl }
      obtain ⟨c₁, c₂, hne, heq⟩ := linear_collision_aux M k' hMk' (proj.comp (E.comp killLast))
      refine ⟨killLast c₁, killLast c₂, ?_, ?_⟩
      · intro h_kl
        apply hne
        funext r
        have h_eval : ∀ c : Fin k' → ℝ, killLast c (j₀.succAbove r) = c r := by
          intro c
          have hne_j : j₀.succAbove r ≠ j₀ := Fin.succAbove_ne j₀ r
          dsimp [killLast, lift, basis]
          simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, hne_j, ↓reduceIte,
            mul_zero, sub_zero]
          rw [Finset.sum_eq_single r]
          · simp
          · intro b _ hbr
            have : j₀.succAbove r ≠ j₀.succAbove b :=
              (Fin.succAbove_right_injective).ne hbr.symm
            simp [this]
          · intro hr; exact absurd (Finset.mem_univ r) hr
        have := congrFun h_kl (j₀.succAbove r)
        rw [h_eval c₁, h_eval c₂] at this
        exact this
      · have hkl_last : ∀ c : Fin k' → ℝ, E (killLast c) (Fin.last M) = 0 := by
          intro c
          dsimp [killLast]
          rw [map_sub, map_smul]
          simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
          change E (lift c) (Fin.last M) - (E (lift c) (Fin.last M) / α) * α = 0
          rw [div_mul_cancel₀ _ hj₀, sub_self]
        funext i
        refine Fin.lastCases ?_ ?_ i
        · rw [hkl_last, hkl_last]
        · intro r
          exact congrFun heq r

theorem probe_lower_bound_collision : ProbeLowerBoundCollisionStmt := by
  intro M k hMk E
  exact linear_collision_aux M k hMk E

theorem collinear_probe_collision : CollinearProbeCollisionStmt := by
  refine ⟨(0, 0), (0, 1), ?_, ?_, ?_, ?_⟩
  · norm_num [UnitSquare]
  · norm_num [UnitSquare]
  · norm_num
  · funext i
    fin_cases i <;> norm_num [probeSignature]

theorem two_ray_exact_geometry : TwoRayExactGeometryStmt := by
  intro z z' ⟨hz10, hz11, hz20, hz21⟩ ⟨hz'10, hz'11, hz'20, hz'21⟩
  have hprobes : ∀ w : ℝ × ℝ, 0 ≤ w.1 → 0 ≤ w.2 → twoRayProbes (twoRaySpec w) = w := by
    intro w hw1 hw2
    ext
    · dsimp [twoRayProbes, twoRaySpec, relu]
      have : (1 + w.1) * 1 + (1 + w.2) * 0 - 1 = w.1 := by ring
      rw [this, max_eq_right hw1]
    · dsimp [twoRayProbes, twoRaySpec, relu]
      have : (1 + w.1) * 0 + (1 + w.2) * 1 - 1 = w.2 := by ring
      rw [this, max_eq_right hw2]
  refine ⟨hprobes z hz10 hz20, ?_, ?_, ?_⟩
  · intro x _hx
    dsimp [twoRayGraph, twoRayCompiler, twoRaySpec]
    have hpos : (1 : ℝ) + z.1 ≠ 0 := by linarith
    congr 1
    field_simp [hpos]
    ring
  · intro x hx
    rcases hx with ⟨hx10, hx11, hx2⟩ | ⟨hx1, hx20, hx21⟩
    · dsimp [twoRaySpec]
      refine le_trans (abs_relu_sub_relu_le _ _) ?_
      have heq : ((1 + z.1) * x.1 + (1 + z.2) * x.2 - 1) -
          ((1 + z'.1) * x.1 + (1 + z'.2) * x.2 - 1) = (z.1 - z'.1) * x.1 := by
        rw [hx2]; ring
      rw [heq, abs_mul, abs_of_nonneg hx10]
      have hmul : |z.1 - z'.1| * x.1 ≤ |z.1 - z'.1| * 1 :=
        mul_le_mul_of_nonneg_left hx11 (abs_nonneg _)
      exact le_trans (by linarith) (le_max_left _ _)
    · dsimp [twoRaySpec]
      refine le_trans (abs_relu_sub_relu_le _ _) ?_
      have heq : ((1 + z.1) * x.1 + (1 + z.2) * x.2 - 1) -
          ((1 + z'.1) * x.1 + (1 + z'.2) * x.2 - 1) = (z.2 - z'.2) * x.2 := by
        rw [hx1]; ring
      rw [heq, abs_mul, abs_of_nonneg hx20]
      have hmul : |z.2 - z'.2| * x.2 ≤ |z.2 - z'.2| * 1 :=
        mul_le_mul_of_nonneg_left hx21 (abs_nonneg _)
      exact le_trans (by linarith) (le_max_right _ _)
  · have hz_p := hprobes z hz10 hz20
    have hz'_p := hprobes z' hz'10 hz'20
    cases le_total |z.1 - z'.1| |z.2 - z'.2| with
    | inl hle =>
      refine ⟨(0, 1), Or.inr ⟨rfl, by norm_num, by norm_num⟩, ?_⟩
      rw [max_eq_right hle]
      have h1 : twoRaySpec z (0, 1) = z.2 := congrArg Prod.snd hz_p
      have h2 : twoRaySpec z' (0, 1) = z'.2 := congrArg Prod.snd hz'_p
      rw [h1, h2]
    | inr hle =>
      refine ⟨(1, 0), Or.inl ⟨by norm_num, by norm_num, rfl⟩, ?_⟩
      rw [max_eq_left hle]
      have h1 : twoRaySpec z (1, 0) = z.1 := congrArg Prod.fst hz_p
      have h2 : twoRaySpec z' (1, 0) = z'.1 := congrArg Prod.fst hz'_p
      rw [h1, h2]

private lemma bilinear_probes_eval (w : ℝ × ℝ) (hw1 : 0 ≤ w.1) (hw2 : 0 ≤ w.2) :
    bilinearProbes (bilinearSpec w) = w := by
  ext
  · dsimp [bilinearProbes, bilinearSpec, bilinearL, matUnit, relu]
    norm_num
    have : max (0 : ℝ) w.1 = w.1 := max_eq_right hw1
    linarith
  · dsimp [bilinearProbes, bilinearSpec, bilinearL, matUnit, relu]
    norm_num
    have : max (0 : ℝ) w.2 = w.2 := max_eq_right hw2
    linarith

private lemma matUnit_mem_bilinear (i₀ j₀ : Fin 2) : (matUnit i₀ j₀, (0 : ℝ)) ∈ BilinearDomain := by
  refine ⟨?_, by norm_num⟩
  intro i j
  dsimp [matUnit]
  split_ifs <;> norm_num

private lemma bilinear_upper_lip (z z' : ℝ × ℝ) (hz : z ∈ UnitSquare) (hz' : z' ∈ UnitSquare)
    (p : Mat2 × ℝ) (hp : p ∈ BilinearDomain) :
    |bilinearSpec z p - bilinearSpec z' p| ≤ 4 * max |z.1 - z'.1| |z.2 - z'.2| := by
  rcases hz with ⟨hz10, hz11, hz20, hz21⟩
  rcases hz' with ⟨hz'10, hz'11, _hz'20, _hz'21⟩
  rcases hp with ⟨hpX, _hpt⟩
  have hspec : |bilinearSpec z p - bilinearSpec z' p| ≤
      |bilinearL z p.1 - bilinearL z' p.1| := by
    dsimp [bilinearSpec]
    have hdecomp :
        (relu (bilinearL z p.1 + p.2) + relu (bilinearL z p.1 - p.2)) / 2 -
        (relu (bilinearL z' p.1 + p.2) + relu (bilinearL z' p.1 - p.2)) / 2 =
        ((relu (bilinearL z p.1 + p.2) - relu (bilinearL z' p.1 + p.2)) +
         (relu (bilinearL z p.1 - p.2) - relu (bilinearL z' p.1 - p.2))) / 2 := by ring
    rw [hdecomp, abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
    have ha := abs_relu_sub_relu_le (bilinearL z p.1 + p.2) (bilinearL z' p.1 + p.2)
    have hb := abs_relu_sub_relu_le (bilinearL z p.1 - p.2) (bilinearL z' p.1 - p.2)
    have hab := abs_add_le
      (relu (bilinearL z p.1 + p.2) - relu (bilinearL z' p.1 + p.2))
      (relu (bilinearL z p.1 - p.2) - relu (bilinearL z' p.1 - p.2))
    have heq1 : (bilinearL z p.1 + p.2) - (bilinearL z' p.1 + p.2) =
        bilinearL z p.1 - bilinearL z' p.1 := by ring
    have heq2 : (bilinearL z p.1 - p.2) - (bilinearL z' p.1 - p.2) =
        bilinearL z p.1 - bilinearL z' p.1 := by ring
    rw [heq1] at ha
    rw [heq2] at hb
    linarith
  refine le_trans hspec ?_
  have hL : bilinearL z p.1 - bilinearL z' p.1 =
      (z.2 - z'.2) * p.1 0 1 + (z.1 - z'.1) * p.1 1 0 +
      ((z.1 - z'.1) * z.2 + z'.1 * (z.2 - z'.2)) * p.1 1 1 := by
    dsimp [bilinearL]; ring
  rw [hL]
  have h1 : |(z.2 - z'.2) * p.1 0 1| ≤ |z.2 - z'.2| := by
    rw [abs_mul]
    have := mul_le_mul_of_nonneg_left (hpX 0 1) (abs_nonneg (z.2 - z'.2))
    linarith
  have h2 : |(z.1 - z'.1) * p.1 1 0| ≤ |z.1 - z'.1| := by
    rw [abs_mul]
    have := mul_le_mul_of_nonneg_left (hpX 1 0) (abs_nonneg (z.1 - z'.1))
    linarith
  have h3 : |((z.1 - z'.1) * z.2 + z'.1 * (z.2 - z'.2)) * p.1 1 1| ≤
      |z.1 - z'.1| + |z.2 - z'.2| := by
    rw [abs_mul]
    have h_inner : |(z.1 - z'.1) * z.2 + z'.1 * (z.2 - z'.2)| ≤
        |z.1 - z'.1| + |z.2 - z'.2| := by
      refine le_trans (abs_add_le _ _) ?_
      rw [abs_mul, abs_mul, abs_of_nonneg hz20, abs_of_nonneg hz'10]
      have hm1 := mul_le_mul_of_nonneg_left hz21 (abs_nonneg (z.1 - z'.1))
      have hm2 := mul_le_mul_of_nonneg_right hz'11 (abs_nonneg (z.2 - z'.2))
      linarith
    have hm3 := mul_le_mul_of_nonneg_left (hpX 1 1)
      (abs_nonneg ((z.1 - z'.1) * z.2 + z'.1 * (z.2 - z'.2)))
    linarith
  have hsum1 := abs_add_le
    ((z.2 - z'.2) * p.1 0 1 + (z.1 - z'.1) * p.1 1 0)
    (((z.1 - z'.1) * z.2 + z'.1 * (z.2 - z'.2)) * p.1 1 1)
  have hsum2 := abs_add_le ((z.2 - z'.2) * p.1 0 1) ((z.1 - z'.1) * p.1 1 0)
  have hm_left : |z.1 - z'.1| ≤ max |z.1 - z'.1| |z.2 - z'.2| := le_max_left _ _
  have hm_right : |z.2 - z'.2| ≤ max |z.1 - z'.1| |z.2 - z'.2| := le_max_right _ _
  linarith

theorem bilinear_bi_lipschitz_and_noise : BilinearBiLipschitzAndNoiseStmt := by
  intro z z' hz hz'
  have hzp := bilinear_probes_eval z hz.1 hz.2.2.1
  have hz'p := bilinear_probes_eval z' hz'.1 hz'.2.2.1
  refine ⟨hzp, ?_, bilinear_upper_lip z z' hz hz', ?_⟩
  · cases le_total |z.1 - z'.1| |z.2 - z'.2| with
    | inl hle =>
      refine ⟨(matUnit 0 1, 0), matUnit_mem_bilinear 0 1, ?_⟩
      rw [max_eq_right hle]
      have h1 : bilinearSpec z (matUnit 0 1, 0) = z.2 := congrArg Prod.snd hzp
      have h2 : bilinearSpec z' (matUnit 0 1, 0) = z'.2 := congrArg Prod.snd hz'p
      rw [h1, h2]
    | inr hle =>
      refine ⟨(matUnit 1 0, 0), matUnit_mem_bilinear 1 0, ?_⟩
      rw [max_eq_left hle]
      have h1 : bilinearSpec z (matUnit 1 0, 0) = z.1 := congrArg Prod.fst hzp
      have h2 : bilinearSpec z' (matUnit 1 0, 0) = z'.1 := congrArg Prod.fst hz'p
      rw [h1, h2]
  · intro s η _hη hs1 hs2 p hp
    have hclip_sq : (clip01 s.1, clip01 s.2) ∈ UnitSquare := by
      rcases clip01_mem_Icc s.1 with ⟨c10, c11⟩
      rcases clip01_mem_Icc s.2 with ⟨c20, c21⟩
      exact ⟨c10, c11, c20, c21⟩
    have hlip := bilinear_upper_lip (clip01 s.1, clip01 s.2) z hclip_sq hz p hp
    have hc1 : |clip01 s.1 - z.1| ≤ η :=
      le_trans (abs_clip01_sub_le s.1 z.1 hz.1 hz.2.1) hs1
    have hc2 : |clip01 s.2 - z.2| ≤ η :=
      le_trans (abs_clip01_sub_le s.2 z.2 hz.2.2.1 hz.2.2.2) hs2
    have hmax : max |clip01 s.1 - z.1| |clip01 s.2 - z.2| ≤ η := max_le hc1 hc2
    linarith

theorem one_scalar_square_lower_bound : OneScalarSquareLowerBoundStmt := by
  intro obs h_cont
  let α : ℝ → ℝ × ℝ := fun t => (min 1 (2 * t), min 1 (2 - 2 * t))
  let β : ℝ → ℝ × ℝ := fun t => (max 0 (1 - 2 * t), max 0 (2 * t - 1))
  let φ : ℝ → ℝ := fun t => obs (α t) - obs (β t)
  have hα_cont : Continuous α :=
    (continuous_const.min (continuous_const.mul continuous_id)).prod_mk
      (continuous_const.min (continuous_const.sub (continuous_const.mul continuous_id)))
  have hβ_cont : Continuous β :=
    (continuous_const.max (continuous_const.sub (continuous_const.mul continuous_id))).prod_mk
      (continuous_const.max ((continuous_const.mul continuous_id).sub continuous_const))
  have hφ_cont : Continuous φ := (h_cont.comp hα_cont).sub (h_cont.comp hβ_cont)
  have hα0 : α 0 = (0, 1) := by norm_num [α]
  have hβ0 : β 0 = (1, 0) := by norm_num [β]
  have hα1 : α 1 = (1, 0) := by norm_num [α]
  have hβ1 : β 1 = (0, 1) := by norm_num [β]
  have hφ1 : φ 1 = -φ 0 := by
    dsimp [φ]
    rw [hα0, hβ0, hα1, hβ1]
    ring
  have h_zero : ∃ t₀ ∈ Set.Icc (0 : ℝ) 1, φ t₀ = 0 := by
    rcases le_total 0 (φ 0) with h0 | h0
    · have hmem : (0 : ℝ) ∈ Set.Icc (φ 1) (φ 0) := ⟨by linarith, h0⟩
      obtain ⟨t₀, ht₀, hval⟩ :=
        intermediate_value_Icc' (by norm_num : (0 : ℝ) ≤ 1) hφ_cont.continuousOn hmem
      exact ⟨t₀, ht₀, hval⟩
    · have hmem : (0 : ℝ) ∈ Set.Icc (φ 0) (φ 1) := ⟨h0, by linarith⟩
      obtain ⟨t₀, ht₀, hval⟩ :=
        intermediate_value_Icc (by norm_num : (0 : ℝ) ≤ 1) hφ_cont.continuousOn hmem
      exact ⟨t₀, ht₀, hval⟩
  obtain ⟨t₀, ⟨ht0, ht1⟩, hφ0⟩ := h_zero
  have hα_sq : α t₀ ∈ UnitSquare := by
    dsimp [UnitSquare, α]
    refine ⟨le_min (by norm_num) (by linarith), min_le_left 1 _,
      le_min (by norm_num) (by linarith), min_le_left 1 _⟩
  have hβ_sq : β t₀ ∈ UnitSquare := by
    dsimp [UnitSquare, β]
    refine ⟨le_max_left 0 _, max_le (by norm_num) (by linarith),
      le_max_left 0 _, max_le (by norm_num) (by linarith)⟩
  have hdist : max |(α t₀).1 - (β t₀).1| |(α t₀).2 - (β t₀).2| = 1 := by
    by_cases hhalf : t₀ ≤ (1 : ℝ) / 2
    · have ha1 : (α t₀).1 = 2 * t₀ := min_eq_right (by linarith)
      have ha2 : (α t₀).2 = 1 := min_eq_left (by linarith)
      have hb1 : (β t₀).1 = 1 - 2 * t₀ := max_eq_right (by linarith)
      have hb2 : (β t₀).2 = 0 := max_eq_left (by linarith)
      rw [ha1, ha2, hb1, hb2]
      have hsub1 : |2 * t₀ - (1 - 2 * t₀)| ≤ 1 := by
        rw [abs_le]; constructor <;> linarith
      have hsub2 : |(1 : ℝ) - 0| = 1 := by norm_num
      rw [hsub2, max_eq_right hsub1]
    · push_neg at hhalf
      have ha1 : (α t₀).1 = 1 := min_eq_left (by linarith)
      have ha2 : (α t₀).2 = 2 - 2 * t₀ := min_eq_right (by linarith)
      have hb1 : (β t₀).1 = 0 := max_eq_left (by linarith)
      have hb2 : (β t₀).2 = 2 * t₀ - 1 := max_eq_right (by linarith)
      rw [ha1, ha2, hb1, hb2]
      have hsub2 : |2 - 2 * t₀ - (2 * t₀ - 1)| ≤ 1 := by
        rw [abs_le]; constructor <;> linarith
      have hsub1 : |(1 : ℝ) - 0| = 1 := by norm_num
      rw [hsub1, max_eq_left hsub2]
  refine ⟨α t₀, β t₀, hα_sq, hβ_sq, sub_eq_zero.mp hφ0, hdist, ?_⟩
  intro g
  obtain ⟨p, hp, hbil⟩ := (bilinear_bi_lipschitz_and_noise (α t₀) (β t₀) hα_sq hβ_sq).2.1
  rw [hdist] at hbil
  by_contra h_neither
  push_neg at h_neither
  have h1 : |g p - bilinearSpec (α t₀) p| < (1 : ℝ) / 2 := h_neither.1 p hp
  have h2 : |g p - bilinearSpec (β t₀) p| < (1 : ℝ) / 2 := h_neither.2 p hp
  have htri : |bilinearSpec (α t₀) p - bilinearSpec (β t₀) p| ≤
      |g p - bilinearSpec (α t₀) p| + |g p - bilinearSpec (β t₀) p| := by
    have heq : bilinearSpec (α t₀) p - bilinearSpec (β t₀) p =
        -(g p - bilinearSpec (α t₀) p) + (g p - bilinearSpec (β t₀) p) := by ring
    rw [heq]
    refine le_trans (abs_add_le _ _) ?_
    rw [abs_neg]
  linarith

theorem fixed_graph_knockout_ladder : FixedGraphKnockoutLadderStmt := by
  have h_io :
      (fun x => ∑ i : Fin 2, (![(1 : ℝ) / 2, (1 : ℝ) / 2] : Fin 2 → ℝ) i * relu x) =
      (fun x => ∑ i : Fin 2, (![(1 : ℝ) / 4, (3 : ℝ) / 4] : Fin 2 → ℝ) i * relu x) := by
    funext x
    simp [Fin.sum_univ_two]
    ring
  have h_max_even :
      max |singleUnitKOEffect ![(1 : ℝ) / 2, (1 : ℝ) / 2] (fun _ x => relu x) 0 1|
          |singleUnitKOEffect ![(1 : ℝ) / 2, (1 : ℝ) / 2] (fun _ x => relu x) 1 1| =
        (1 : ℝ) / 2 := by
    norm_num [singleUnitKOEffect, Fin.sum_univ_two, relu]
  have h_max_skew :
      max |singleUnitKOEffect ![(1 : ℝ) / 4, (3 : ℝ) / 4] (fun _ x => relu x) 0 1|
          |singleUnitKOEffect ![(1 : ℝ) / 4, (3 : ℝ) / 4] (fun _ x => relu x) 1 1| =
        (3 : ℝ) / 4 := by
    have he0 : singleUnitKOEffect ![(1 : ℝ) / 4, (3 : ℝ) / 4] (fun _ x => relu x) 0 1 = (1 : ℝ) / 4 := by
      norm_num [singleUnitKOEffect, Fin.sum_univ_two, relu]
    have he1 : singleUnitKOEffect ![(1 : ℝ) / 4, (3 : ℝ) / 4] (fun _ x => relu x) 1 1 = (3 : ℝ) / 4 := by
      norm_num [singleUnitKOEffect, Fin.sum_univ_two, relu]
    rw [he0, he1, abs_of_pos (by norm_num), abs_of_pos (by norm_num), max_eq_right (by norm_num)]
  refine ⟨h_io, ?_, ?_, h_max_even, h_max_skew, ?_, ?_, ?_, ?_, ?_⟩
  · norm_num [singleUnitKOSqSum, singleUnitKOEffect, Fin.sum_univ_two, relu]
  · norm_num [singleUnitKOSqSum, singleUnitKOEffect, Fin.sum_univ_two, relu]
  · intro S obsBB pred
    simp only [h_io, h_max_even, h_max_skew]
    set y := pred (obsBB (fun x => ∑ i : Fin 2, (![(1 : ℝ) / 4, (3 : ℝ) / 4] : Fin 2 → ℝ) i * relu x))
    have hdiff : ((3 : ℝ) / 4 - (1 : ℝ) / 2) ≤ |y - (1 : ℝ) / 2| + |y - (3 : ℝ) / 4| := by
      linarith [le_abs_self (y - (1 : ℝ) / 2), neg_le_abs (y - (3 : ℝ) / 4)]
    have hm1 : |y - (1 : ℝ) / 2| ≤ max |y - (1 : ℝ) / 2| |y - (3 : ℝ) / 4| := le_max_left _ _
    have hm2 : |y - (3 : ℝ) / 4| ≤ max |y - (1 : ℝ) / 2| |y - (3 : ℝ) / 4| := le_max_right _ _
    linarith
  · intro α hα
    have h0 : α 0 ≠ 0 := ne_of_gt (hα 0)
    have h1 : α 1 ≠ 0 := ne_of_gt (hα 1)
    dsimp [singleUnitKOSqSum, singleUnitKOEffect]
    simp only [Fin.sum_univ_two, Fin.isValue, Matrix.cons_val_zero, Matrix.cons_val_one,
      Matrix.head_cons, relu]
    have hr1 : max (0 : ℝ) 1 = 1 := by norm_num
    rw [hr1]
    field_simp [h0, h1]
    ring
  · intro x
    simp [max2Agg, max3Agg]
  · intro i x
    fin_cases i <;> simp [max2Agg, max3Agg, maskSingle3, relu]
  · refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · simp [max2Agg, maskPair3, relu, Fin.ext_iff]
    · simp [max2Agg, maskPair3, relu, Fin.ext_iff]
    · simp [max2Agg, maskPair3, relu, Fin.ext_iff]
    · intro i j hij
      fin_cases i <;> fin_cases j
      all_goals try exact absurd hij (by decide)
      all_goals simp [max3Agg, maskPair3, relu, Fin.ext_iff]
    · simp [pairKOSqSum3, Fin.sum_univ_three, max2Agg, maskPair3, relu, Fin.ext_iff]
    · simp [pairKOSqSum3, Fin.sum_univ_three, max3Agg, maskPair3, relu, Fin.ext_iff]
    · intro agg h π
      dsimp [pairKOSqSum3]
      congr 1
      rw [← Equiv.sum_comp π]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [← Equiv.sum_comp π]
      refine Finset.sum_congr rfl fun j _ => ?_
      have hne_iff : (π i ≠ π j) ↔ (i ≠ j) := π.injective.ne_iff
      have h1 : (fun k => h (π.symm (π k))) = h := by
        funext k; simp
      have h2 : (fun k => maskPair3 (π i) (π j) (fun m => h (π.symm m)) (π k)) =
          maskPair3 i j h := by
        funext k
        dsimp [maskPair3]
        simp [π.injective.eq_iff]
      by_cases hij : i = j
      · subst hij; simp
      · have hπij : π i ≠ π j := hne_iff.mpr hij
        simp only [hij, hπij, Ne, not_false_eq_true, ↓reduceIte, h1, h2]

theorem collinear_split_scope : CollinearSplitScopeStmt := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro M c α β φ hα hβ hsum
    have hl1 : ∀ (s : ℝ), 0 ≤ s → l1NormVec (fun j => s * c j) = s * l1NormVec c := by
      intro s hs
      dsimp [l1NormVec]
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [abs_mul, abs_of_nonneg hs]
    dsimp [evalAttr]
    simp only [Fin.sum_univ_two, Fin.sum_univ_one, Fin.isValue,
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons]
    rw [hl1 α hα, hl1 β hβ]
    set m := l1NormVec c
    by_cases hm : m = 0
    · simp [hm]
    · by_cases hα0 : α = 0
      · have hβ1 : β = 1 := by linarith
        simp [hα0, hβ1, hm]
      · by_cases hβ0 : β = 0
        · have hα1 : α = 1 := by linarith
          simp [hα1, hβ0, hm]
        · have hαm : α * m ≠ 0 := mul_ne_zero hα0 hm
          have hβm : β * m ≠ 0 := mul_ne_zero hβ0 hm
          have hdivα : (fun j => α * c j / (α * m)) = (fun j => c j / m) := by
            funext j; exact mul_div_mul_left (c j) m hα0
          have hdivβ : (fun j => β * c j / (β * m)) = (fun j => c j / m) := by
            funext j; exact mul_div_mul_left (c j) m hβ0
          simp only [hαm, hβm, hm, ↓reduceIte, hdivα, hdivβ]
          calc
            α * m * φ (fun j => c j / m) + β * m * φ (fun j => c j / m)
                = (α + β) * m * φ (fun j => c j / m) := by ring
            _ = m * φ (fun j => c j / m) := by rw [hsum]; ring
  · intro φ
    have habs2 : |(1 : ℝ) / 2| = (1 : ℝ) / 2 := abs_of_pos (by norm_num)
    have habs4 : |(1 : ℝ) / 4| = (1 : ℝ) / 4 := abs_of_pos (by norm_num)
    have habs34 : |(3 : ℝ) / 4| = (3 : ℝ) / 4 := abs_of_pos (by norm_num)
    have h1 : (fun _ : Fin 1 => ((1 : ℝ) / 2) / ((1 : ℝ) / 2)) = (fun _ => (1 : ℝ)) := by
      funext _; norm_num
    have h2 : (fun _ : Fin 1 => ((1 : ℝ) / 4) / ((1 : ℝ) / 4)) = (fun _ => (1 : ℝ)) := by
      funext _; norm_num
    have h3 : (fun _ : Fin 1 => ((3 : ℝ) / 4) / ((3 : ℝ) / 4)) = (fun _ => (1 : ℝ)) := by
      funext _; norm_num
    constructor
    · dsimp [evalAttr, l1NormVec]
      simp only [Fin.sum_univ_two, Fin.sum_univ_four, Fin.sum_univ_one, Fin.isValue,
        Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons, habs2, habs4]
      norm_num [h1, h2]
      ring
    · dsimp [evalAttr, l1NormVec]
      simp only [Fin.sum_univ_two, Fin.sum_univ_four, Fin.sum_univ_one, Fin.isValue,
        Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons, habs4, habs34]
      norm_num [h2, h3]
      ring
  · intro x hx0 hx1
    simp only [Fin.sum_univ_two, Fin.sum_univ_one, Fin.isValue,
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons, relu]
    rw [max_eq_right (by linarith : (0 : ℝ) ≤ x + 1),
      max_eq_right (by linarith : (0 : ℝ) ≤ 1 - x),
      max_eq_right (by norm_num : (0 : ℝ) ≤ 1)]
    ring
  · refine ⟨fun v => (v 0) ^ 2, ?_⟩
    have habs_two : |(2 : ℝ)| = 2 := abs_of_pos (by norm_num)
    simp only [evalAttr, l1NormVec, Fin.sum_univ_two, Fin.sum_univ_three, Fin.sum_univ_one,
      Fin.isValue, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
      Matrix.head_cons, Matrix.tail_cons, relu]
    norm_num [habs_two]

theorem drop_smoothness_spike_counterexample : DropSmoothnessSpikeStmt := by
  intro X _ M probes x_star h_miss
  refine ⟨fun _ => 0, fun x => if x = x_star then 1 else 0, ?_, ?_⟩
  · funext i
    simp [probeSignature, h_miss i]
  · simp

end Muat.ProbeTomography
