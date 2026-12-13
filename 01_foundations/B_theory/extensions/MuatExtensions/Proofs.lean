import Mathlib.Data.Fin.Tuple.Basic
import Mathlib.LinearAlgebra.Dimension.Constructions
import Mathlib.LinearAlgebra.Dimension.Finite
import Mathlib.LinearAlgebra.Dimension.LinearMap
import Mathlib.LinearAlgebra.Dimension.StrongRankCondition
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import MuatExtensions.Spec

noncomputable section

namespace Muat.Extensions

open scoped BigOperators

private def vecDot {d : ℕ} (x y : Fin d → ℝ) : ℝ :=
  ∑ i : Fin d, x i * y i

private lemma sum_sq_pos_of_ne_zero {d : ℕ} {u : Fin d → ℝ} (hu : u ≠ 0) :
    0 < ∑ i : Fin d, (u i) ^ 2 := by
  have hex : ∃ i : Fin d, u i ≠ 0 := by
    by_contra hall
    push_neg at hall
    apply hu
    funext i
    exact hall i
  obtain ⟨i₀, hi₀⟩ := hex
  have hpos : 0 < (u i₀) ^ 2 := sq_pos_of_ne_zero hi₀
  have hle : (u i₀) ^ 2 ≤ ∑ i : Fin d, (u i) ^ 2 :=
    Finset.single_le_sum (fun i _ => sq_nonneg (u i)) (Finset.mem_univ i₀)
  linarith

private lemma orthonormal_span_aux {d : ℕ} :
    ∀ (r : ℕ) (f : Fin r → (Fin d → ℝ)),
      ∃ (r₀ : ℕ), r₀ ≤ r ∧
        ∃ (q : Fin r₀ → (Fin d → ℝ)) (coeff : Fin r → Fin r₀ → ℝ),
          (∀ a b : Fin r₀, vecDot (q a) (q b) = if a = b then 1 else 0) ∧
          (∀ s : Fin r, ∀ i : Fin d, f s i = ∑ a : Fin r₀, coeff s a * q a i)
  | 0, _f =>
    ⟨0, le_rfl, Fin.elim0, Fin.elim0,
      fun a => Fin.elim0 a, fun s => Fin.elim0 s⟩
  | r + 1, f => by
    obtain ⟨r₀, hr, q, coeff₀, h_ortho, h_span⟩ :=
      orthonormal_span_aux r (fun s : Fin r => f s.castSucc)
    let x : Fin d → ℝ := f (Fin.last r)
    let α : Fin r₀ → ℝ := fun a => vecDot x (q a)
    let u : Fin d → ℝ := fun i => x i - ∑ a : Fin r₀, α a * q a i
    by_cases hu : u = 0
    · refine ⟨r₀, Nat.le_succ_of_le hr, q, Fin.lastCases α coeff₀, h_ortho, ?_⟩
      intro s i
      refine Fin.lastCases ?_ ?_ s
      · simp only [Fin.lastCases_last]
        have hui : u i = 0 := congrFun hu i
        dsimp [u] at hui
        linarith
      · intro s₀
        simp only [Fin.lastCases_castSucc]
        exact h_span s₀ i
    · have hS : 0 < ∑ i : Fin d, (u i) ^ 2 := sum_sq_pos_of_ne_zero hu
      set σ := Real.sqrt (∑ i : Fin d, (u i) ^ 2)
      have hσ_pos : 0 < σ := Real.sqrt_pos.mpr hS
      have hσ_ne : σ ≠ 0 := ne_of_gt hσ_pos
      have hσ_sq : σ ^ 2 = ∑ i : Fin d, (u i) ^ 2 := Real.sq_sqrt (le_of_lt hS)
      let qLast : Fin d → ℝ := fun i => u i / σ
      have hu_orth : ∀ b : Fin r₀, vecDot u (q b) = 0 := by
        intro b
        dsimp [vecDot, u]
        have h1 : (∑ i : Fin d, (x i - ∑ a : Fin r₀, α a * q a i) * q b i) =
            (∑ i : Fin d, x i * q b i) - ∑ i : Fin d, (∑ a : Fin r₀, α a * q a i) * q b i := by
          rw [← Finset.sum_sub_distrib]
          refine Finset.sum_congr rfl fun i _ => by ring
        rw [h1]
        have h2 : (∑ i : Fin d, (∑ a : Fin r₀, α a * q a i) * q b i) =
            ∑ a : Fin r₀, α a * vecDot (q a) (q b) := by
          simp_rw [Finset.sum_mul]
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun a _ => ?_
          dsimp [vecDot]
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun i _ => by ring
        rw [h2]
        simp only [h_ortho, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ,
          ↓reduceIte]
        dsimp [α, vecDot]
        ring
      have hqLast_norm : vecDot qLast qLast = 1 := by
        dsimp [vecDot, qLast]
        have : (∑ i : Fin d, (u i / σ) * (u i / σ)) = (∑ i : Fin d, (u i) ^ 2) / σ ^ 2 := by
          rw [Finset.sum_div]
          refine Finset.sum_congr rfl fun i _ => by ring
        rw [this, hσ_sq, div_self (ne_of_gt hS)]
      let q' : Fin (r₀ + 1) → (Fin d → ℝ) := Fin.snoc q qLast
      let coeff' : Fin (r + 1) → Fin (r₀ + 1) → ℝ :=
        Fin.lastCases (Fin.snoc α σ) (fun s₀ => Fin.snoc (coeff₀ s₀) 0)
      refine ⟨r₀ + 1, Nat.succ_le_succ hr, q', coeff', ?_, ?_⟩
      · intro a b
        refine Fin.lastCases ?_ ?_ a
        · refine Fin.lastCases ?_ ?_ b
          · simp [q', hqLast_norm]
          · intro b₀
            have hne : Fin.last r₀ ≠ b₀.castSucc := (Fin.castSucc_lt_last b₀).ne'
            simp only [hne, ↓reduceIte, q', Fin.snoc_last, Fin.snoc_castSucc]
            dsimp [vecDot, qLast]
            have : (∑ i : Fin d, (u i / σ) * q b₀ i) = vecDot u (q b₀) / σ := by
              dsimp [vecDot]
              rw [Finset.sum_div]
              refine Finset.sum_congr rfl fun i _ => by ring
            rw [this, hu_orth b₀, zero_div]
        · intro a₀
          refine Fin.lastCases ?_ ?_ b
          · have hne : a₀.castSucc ≠ Fin.last r₀ := (Fin.castSucc_lt_last a₀).ne
            simp only [hne, ↓reduceIte, q', Fin.snoc_last, Fin.snoc_castSucc]
            dsimp [vecDot, qLast]
            have : (∑ i : Fin d, q a₀ i * (u i / σ)) = vecDot u (q a₀) / σ := by
              dsimp [vecDot]
              rw [Finset.sum_div]
              refine Finset.sum_congr rfl fun i _ => by ring
            rw [this, hu_orth a₀, zero_div]
          · intro b₀
            have heq : (a₀.castSucc = b₀.castSucc) ↔ (a₀ = b₀) := Fin.castSucc_inj
            simp only [heq, q', Fin.snoc_castSucc]
            exact h_ortho a₀ b₀
      · intro s i
        refine Fin.lastCases ?_ ?_ s
        · simp only [coeff', Fin.lastCases_last, Fin.sum_univ_castSucc, q',
            Fin.snoc_castSucc, Fin.snoc_last]
          dsimp [qLast, u]
          rw [mul_div_cancel₀ _ hσ_ne]
          ring
        · intro s₀
          simp only [coeff', Fin.lastCases_castSucc, Fin.sum_univ_castSucc, q',
            Fin.snoc_castSucc, Fin.snoc_last, zero_mul, add_zero]
          exact h_span s₀ i

private lemma matFrobInner_singleton {d : ℕ} (A : Fin d → Fin d → ℝ) (p q : Fin d) (c : ℝ) :
    matFrobInner A (singletonMat p q c) = c * A p q := by
  dsimp [matFrobInner, singletonMat]
  have h1 : ∀ i : Fin d,
      (∑ j : Fin d, A i j * (if i = p ∧ j = q then c else 0)) =
        if i = p then c * A p q else 0 := by
    intro i
    by_cases hi : i = p
    · subst hi
      simp only [true_and, ↓reduceIte]
      rw [Finset.sum_eq_single q]
      · simp [mul_comm]
      · intro j _ hj
        simp [hj]
      · intro hq
        exact False.elim (hq (Finset.mem_univ q))
    · simp [hi]
  simp_rw [h1]
  simp

private lemma matFrobNormSq_singleton {d : ℕ} (p q : Fin d) (c : ℝ) :
    matFrobNormSq (singletonMat p q c) = c ^ 2 := by
  have h := matFrobInner_singleton (singletonMat p q c) p q c
  dsimp [matFrobNormSq]
  have heq : (∑ i : Fin d, ∑ j : Fin d, (singletonMat p q c i j) ^ 2) =
      matFrobInner (singletonMat p q c) (singletonMat p q c) := by
    dsimp [matFrobInner]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  rw [heq, h]
  dsimp [singletonMat]
  simp
  ring

private lemma mat_orthonormal_proj_residual_le {d r : ℕ}
    (B : Fin r → (Fin d → Fin d → ℝ))
    (hOrtho : ∀ k l : Fin r, matFrobInner (B k) (B l) = if k = l then 1 else 0)
    (X : Fin d → Fin d → ℝ) (α : Fin r → ℝ) :
    matFrobNormSq X - ∑ k : Fin r, (matFrobInner (B k) X) ^ 2 ≤
      matFrobNormSq (fun i j => X i j - ∑ k : Fin r, α k * B k i j) := by
  let P : Fin d → Fin d → ℝ := fun i j => ∑ k : Fin r, α k * B k i j
  have hexp : matFrobNormSq (fun i j => X i j - P i j) =
      matFrobNormSq X - 2 * matFrobInner P X + matFrobInner P P := by
    dsimp [matFrobNormSq, matFrobInner]
    simp_rw [Finset.mul_sum]
    rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => by ring
  have hPX : matFrobInner P X = ∑ k : Fin r, α k * matFrobInner (B k) X := by
    dsimp [matFrobInner, P]
    have h1 : ∀ i : Fin d,
        (∑ j : Fin d, (∑ k : Fin r, α k * B k i j) * X i j) =
          ∑ k : Fin r, ∑ j : Fin d, α k * (B k i j * X i j) := by
      intro i
      simp_rw [Finset.sum_mul]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun k _ =>
        Finset.sum_congr rfl fun j _ => by ring
    simp_rw [h1]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum]
  have hPP : matFrobInner P P = ∑ k : Fin r, (α k) ^ 2 := by
    dsimp [matFrobInner, P]
    have hstep : ∀ i : Fin d,
        (∑ j : Fin d, (∑ k : Fin r, α k * B k i j) * (∑ l : Fin r, α l * B l i j)) =
          ∑ k : Fin r, ∑ l : Fin r, ∑ j : Fin d, α k * α l * (B k i j * B l i j) := by
      intro i
      have hj : ∀ j : Fin d,
          (∑ k : Fin r, α k * B k i j) * (∑ l : Fin r, α l * B l i j) =
            ∑ k : Fin r, ∑ l : Fin r, α k * α l * (B k i j * B l i j) := by
        intro j
        rw [Finset.sum_mul]
        refine Finset.sum_congr rfl fun k _ => ?_
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun l _ => by ring
      simp_rw [hj]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [Finset.sum_comm]
    simp_rw [hstep]
    have hswap : (∑ i : Fin d, ∑ k : Fin r, ∑ l : Fin r, ∑ j : Fin d,
          α k * α l * (B k i j * B l i j)) =
        ∑ k : Fin r, ∑ l : Fin r, α k * α l * matFrobInner (B k) (B l) := by
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun l _ => ?_
      dsimp [matFrobInner]
      simp_rw [Finset.mul_sum]
    rw [hswap]
    simp only [hOrtho, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]
    refine Finset.sum_congr rfl fun k _ => by ring
  have hdiff : matFrobNormSq (fun i j => X i j - P i j) -
      (matFrobNormSq X - ∑ k : Fin r, (matFrobInner (B k) X) ^ 2) =
      ∑ k : Fin r, (α k - matFrobInner (B k) X) ^ 2 := by
    rw [hexp, hPX, hPP]
    have hsq : (∑ k : Fin r, (α k - matFrobInner (B k) X) ^ 2) =
        (∑ k : Fin r, (α k) ^ 2) - 2 * (∑ k : Fin r, α k * matFrobInner (B k) X) +
          ∑ k : Fin r, (matFrobInner (B k) X) ^ 2 := by
      have : (∑ k : Fin r, (α k - matFrobInner (B k) X) ^ 2) =
          ∑ k : Fin r, ((α k) ^ 2 - 2 * (α k * matFrobInner (B k) X) +
            (matFrobInner (B k) X) ^ 2) := by
        refine Finset.sum_congr rfl fun k _ => by ring
      rw [this, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    rw [hsq]
    ring
  have hnn : 0 ≤ ∑ k : Fin r, (α k - matFrobInner (B k) X) ^ 2 :=
    Finset.sum_nonneg fun k _ => sq_nonneg _
  dsimp [P] at hdiff
  linarith

private lemma vec_orthonormal_proj_residual_le {d r₀ : ℕ}
    (q : Fin r₀ → (Fin d → ℝ))
    (hOrtho : ∀ a b : Fin r₀, vecDot (q a) (q b) = if a = b then 1 else 0)
    (x : Fin d → ℝ) (α : Fin r₀ → ℝ) :
    (∑ j : Fin d, (x j) ^ 2) - ∑ s : Fin r₀, (vecDot (q s) x) ^ 2 ≤
      ∑ j : Fin d, (x j - ∑ s : Fin r₀, α s * q s j) ^ 2 := by
  let p : Fin d → ℝ := fun j => ∑ s : Fin r₀, α s * q s j
  have hexp : (∑ j : Fin d, (x j - p j) ^ 2) =
      (∑ j : Fin d, (x j) ^ 2) - 2 * vecDot p x + vecDot p p := by
    dsimp [vecDot]
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => by ring
  have hpx : vecDot p x = ∑ s : Fin r₀, α s * vecDot (q s) x := by
    dsimp [vecDot, p]
    simp_rw [Finset.sum_mul]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun s _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => by ring
  have hpp : vecDot p p = ∑ s : Fin r₀, (α s) ^ 2 := by
    dsimp [vecDot, p]
    have hstep : ∀ j : Fin d,
        (∑ s : Fin r₀, α s * q s j) * (∑ t : Fin r₀, α t * q t j) =
          ∑ s : Fin r₀, ∑ t : Fin r₀, α s * α t * (q s j * q t j) := by
      intro j
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun s _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun t _ => by ring
    simp_rw [hstep]
    rw [Finset.sum_comm]
    have h0 : (∑ s : Fin r₀, ∑ j : Fin d, ∑ t : Fin r₀, α s * α t * (q s j * q t j)) =
        ∑ s : Fin r₀, ∑ t : Fin r₀, ∑ j : Fin d, α s * α t * (q s j * q t j) := by
      refine Finset.sum_congr rfl fun s _ => ?_
      rw [Finset.sum_comm]
    rw [h0]
    have h1 : (∑ s : Fin r₀, ∑ t : Fin r₀, ∑ j : Fin d, α s * α t * (q s j * q t j)) =
        ∑ s : Fin r₀, ∑ t : Fin r₀, α s * α t * vecDot (q s) (q t) := by
      refine Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun t _ => ?_
      dsimp [vecDot]
      rw [Finset.mul_sum]
    rw [h1]
    simp only [hOrtho, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]
    refine Finset.sum_congr rfl fun s _ => by ring
  have hdiff : (∑ j : Fin d, (x j - p j) ^ 2) -
      ((∑ j : Fin d, (x j) ^ 2) - ∑ s : Fin r₀, (vecDot (q s) x) ^ 2) =
      ∑ s : Fin r₀, (α s - vecDot (q s) x) ^ 2 := by
    rw [hexp, hpx, hpp]
    have hsq : (∑ s : Fin r₀, (α s - vecDot (q s) x) ^ 2) =
        (∑ s : Fin r₀, (α s) ^ 2) - 2 * (∑ s : Fin r₀, α s * vecDot (q s) x) +
          ∑ s : Fin r₀, (vecDot (q s) x) ^ 2 := by
      have : (∑ s : Fin r₀, (α s - vecDot (q s) x) ^ 2) =
          ∑ s : Fin r₀, ((α s) ^ 2 - 2 * (α s * vecDot (q s) x) + (vecDot (q s) x) ^ 2) := by
        refine Finset.sum_congr rfl fun s _ => by ring
      rw [this, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    rw [hsq]
    ring
  have hnn : 0 ≤ ∑ s : Fin r₀, (α s - vecDot (q s) x) ^ 2 :=
    Finset.sum_nonneg fun s _ => sq_nonneg _
  dsimp [p] at hdiff
  linarith

theorem singleton_energy_and_diag_skip_rank : SingletonEnergyAndDiagSkipRankStmt := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro d r hd B hOrtho
    have hd_pos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr hd
    have hd_ne : (d : ℝ) ≠ 0 := ne_of_gt hd_pos
    have hBk_norm : ∀ k : Fin r, (∑ p : Fin d, ∑ q : Fin d, (B k p q) ^ 2) = 1 := by
      intro k
      have hk := hOrtho k k
      simp only [↓reduceIte, matFrobInner] at hk
      convert hk using 1
      refine Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl fun q _ => by ring
    have h_energy_sum :
        (∑ p : Fin d, ∑ q : Fin d,
          ((∑ k : Fin r, (matFrobInner (B k) (singletonMat p q 1)) ^ 2) +
           (∑ k : Fin r, (matFrobInner (B k) (singletonMat p q (-1))) ^ 2))) =
        2 * (r : ℝ) := by
      have hterm : ∀ p q : Fin d,
          (∑ k : Fin r, (matFrobInner (B k) (singletonMat p q 1)) ^ 2) +
            (∑ k : Fin r, (matFrobInner (B k) (singletonMat p q (-1))) ^ 2) =
          2 * ∑ k : Fin r, (B k p q) ^ 2 := by
        intro p q
        simp_rw [matFrobInner_singleton]
        have hpos : (∑ k : Fin r, (1 * B k p q) ^ 2) = ∑ k : Fin r, (B k p q) ^ 2 :=
          Finset.sum_congr rfl fun k _ => by ring
        have hneg : (∑ k : Fin r, ((-1 : ℝ) * B k p q) ^ 2) = ∑ k : Fin r, (B k p q) ^ 2 :=
          Finset.sum_congr rfl fun k _ => by ring
        rw [hpos, hneg]
        ring
      simp_rw [hterm, ← Finset.mul_sum]
      have hswap : (∑ p : Fin d, ∑ q : Fin d, ∑ k : Fin r, (B k p q) ^ 2) =
          ∑ k : Fin r, ∑ p : Fin d, ∑ q : Fin d, (B k p q) ^ 2 := by
        have hinner_sw : ∀ p : Fin d,
            (∑ q : Fin d, ∑ k : Fin r, (B k p q) ^ 2) =
              ∑ k : Fin r, ∑ q : Fin d, (B k p q) ^ 2 := by
          intro p
          rw [Finset.sum_comm]
        simp_rw [hinner_sw]
        rw [Finset.sum_comm]
      rw [hswap]
      simp_rw [hBk_norm]
      simp
    refine ⟨?_, ?_⟩
    · rw [h_energy_sum]
      field_simp [hd_ne]
      ring
    · intro coef
      have hpair : ∀ p q : Fin d,
          (2 : ℝ) - ((∑ k : Fin r, (matFrobInner (B k) (singletonMat p q 1)) ^ 2) +
            (∑ k : Fin r, (matFrobInner (B k) (singletonMat p q (-1))) ^ 2)) ≤
          matFrobNormSq (fun i j => singletonMat p q 1 i j - ∑ k : Fin r, coef p q true k * B k i j) +
            matFrobNormSq (fun i j => singletonMat p q (-1) i j - ∑ k : Fin r, coef p q false k * B k i j) := by
        intro p q
        have h1 := mat_orthonormal_proj_residual_le B hOrtho (singletonMat p q 1) (coef p q true)
        have h2 := mat_orthonormal_proj_residual_le B hOrtho (singletonMat p q (-1)) (coef p q false)
        rw [matFrobNormSq_singleton p q 1] at h1
        rw [matFrobNormSq_singleton p q (-1)] at h2
        norm_num at h1 h2
        linarith
      have hsum_le :
          (∑ p : Fin d, ∑ q : Fin d,
            ((2 : ℝ) - ((∑ k : Fin r, (matFrobInner (B k) (singletonMat p q 1)) ^ 2) +
              (∑ k : Fin r, (matFrobInner (B k) (singletonMat p q (-1))) ^ 2)))) ≤
          ∑ p : Fin d, ∑ q : Fin d,
            (matFrobNormSq (fun i j => singletonMat p q 1 i j - ∑ k : Fin r, coef p q true k * B k i j) +
              matFrobNormSq (fun i j => singletonMat p q (-1) i j - ∑ k : Fin r, coef p q false k * B k i j)) :=
        Finset.sum_le_sum fun p _ => Finset.sum_le_sum fun q _ => hpair p q
      have hlhs :
          (∑ p : Fin d, ∑ q : Fin d,
            ((2 : ℝ) - ((∑ k : Fin r, (matFrobInner (B k) (singletonMat p q 1)) ^ 2) +
              (∑ k : Fin r, (matFrobInner (B k) (singletonMat p q (-1))) ^ 2)))) =
          2 * (d : ℝ) ^ 2 - 2 * (r : ℝ) := by
        simp_rw [Finset.sum_sub_distrib]
        rw [h_energy_sum]
        simp
        ring
      rw [hlhs] at hsum_le
      have hfac_nn : 0 ≤ (1 : ℝ) / (2 * (d : ℝ) ^ 2) := by positivity
      have hmul := mul_le_mul_of_nonneg_left hsum_le hfac_nn
      have hsimp : ((1 : ℝ) / (2 * (d : ℝ) ^ 2)) * (2 * (d : ℝ) ^ 2 - 2 * (r : ℝ)) =
          1 - (r : ℝ) / ((d : ℝ) ^ 2) := by
        field_simp [hd_ne]
        ring
      linarith
  · intro d r hd hr a U V ha
    have hd_pos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr hd
    have hd_ne : (d : ℝ) ≠ 0 := ne_of_gt hd_pos
    obtain ⟨r₀, hr₀, q, coeff, h_ortho, h_span⟩ :=
      orthonormal_span_aux r (fun k : Fin r => fun j : Fin d => V j k)
    let α : Fin d → Fin r₀ → ℝ := fun i s => ∑ k : Fin r, U i k * coeff k s
    have hrank_rewrite : ∀ i j : Fin d,
        rankRMat U V i j = ∑ s : Fin r₀, α i s * q s j := by
      intro i j
      dsimp [rankRMat, α]
      have hV : ∀ k : Fin r, U i k * V j k = ∑ s : Fin r₀, (U i k * coeff k s) * q s j := by
        intro k
        rw [h_span k j, Finset.mul_sum]
        refine Finset.sum_congr rfl fun s _ => by ring
      simp_rw [hV]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun s _ => ?_
      rw [← Finset.sum_mul]
    have hrow_le : ∀ i : Fin d,
        a ^ 2 - ∑ s : Fin r₀, a ^ 2 * (q s i) ^ 2 ≤
          ∑ j : Fin d, (scaledIdMat a i j - rankRMat U V i j) ^ 2 := by
      intro i
      have hproj := vec_orthonormal_proj_residual_le q h_ortho (scaledIdMat a i) (α i)
      have hrow_norm : (∑ j : Fin d, (scaledIdMat a i j) ^ 2) = a ^ 2 := by
        dsimp [scaledIdMat]
        rw [Finset.sum_eq_single i]
        · simp
        · intro j _ hj; simp [hj.symm]
        · intro hi; exact False.elim (hi (Finset.mem_univ i))
      have hrow_dot : ∀ s : Fin r₀, (vecDot (q s) (scaledIdMat a i)) ^ 2 = a ^ 2 * (q s i) ^ 2 := by
        intro s
        dsimp [vecDot, scaledIdMat]
        rw [Finset.sum_eq_single i]
        · simp; ring
        · intro j _ hj; simp [hj.symm]
        · intro hi; exact False.elim (hi (Finset.mem_univ i))
      simp_rw [hrow_norm, hrow_dot] at hproj
      refine le_trans hproj ?_
      apply le_of_eq
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [hrank_rewrite i j]
    have hq_norm : ∀ s : Fin r₀, (∑ i : Fin d, (q s i) ^ 2) = 1 := by
      intro s
      have hs := h_ortho s s
      simp only [↓reduceIte, vecDot] at hs
      convert hs using 1
      refine Finset.sum_congr rfl fun i _ => by ring
    have hsum_rows :
        ((d : ℝ) - (r₀ : ℝ)) * a ^ 2 ≤
          matFrobNormSq (fun i j => scaledIdMat a i j - rankRMat U V i j) := by
      dsimp [matFrobNormSq]
      have hle := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => hrow_le i
      have hlhs : (∑ i : Fin d, (a ^ 2 - ∑ s : Fin r₀, a ^ 2 * (q s i) ^ 2)) =
          ((d : ℝ) - (r₀ : ℝ)) * a ^ 2 := by
        rw [Finset.sum_sub_distrib, Finset.sum_comm]
        simp_rw [← Finset.mul_sum, hq_norm]
        simp
        ring
      linarith
    have hr_cast : (r₀ : ℝ) ≤ (r : ℝ) := Nat.cast_le.mpr hr₀
    have hfrob_id : matFrobNormSq (@scaledIdMat d a) = (d : ℝ) * a ^ 2 := by
      dsimp [matFrobNormSq, scaledIdMat]
      have h1 : ∀ i : Fin d, (∑ j : Fin d, (if i = j then a else 0) ^ 2) = a ^ 2 := by
        intro i
        rw [Finset.sum_eq_single i]
        · simp
        · intro j _ hj; simp [hj.symm]
        · intro hi; exact False.elim (hi (Finset.mem_univ i))
      simp_rw [h1]
      simp
    have hdenom_pos : 0 < (d : ℝ) * a ^ 2 := mul_pos hd_pos (sq_pos_of_ne_zero ha)
    apply Real.sqrt_le_sqrt
    rw [hfrob_id, le_div_iff₀ hdenom_pos]
    have hsub : ((d : ℝ) - (r : ℝ)) * a ^ 2 ≤ ((d : ℝ) - (r₀ : ℝ)) * a ^ 2 :=
      mul_le_mul_of_nonneg_right (by linarith) (sq_nonneg a)
    have hratio : (1 - (r : ℝ) / (d : ℝ)) * ((d : ℝ) * a ^ 2) = ((d : ℝ) - (r : ℝ)) * a ^ 2 := by
      field_simp [hd_ne]
      ring
    linarith
  · intro d a
    refine ⟨a, fun _ => 0, fun _ => 0, ?_⟩
    funext i j
    simp [diagPlusRankOne, scaledIdMat]
  · intro d p q c
    refine ⟨0, (fun i => if i = p then c else 0), (fun j => if j = q then 1 else 0), ?_⟩
    funext i j
    dsimp [diagPlusRankOne, singletonMat]
    by_cases hi : i = p <;> by_cases hj : j = q <;> simp [hi, hj]
  · intro d
    simp [Fintype.card_sum]
    omega

theorem world_sign_independent_interaction_floor : WorldSignIndependentInteractionFloorStmt := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro u v huv
    rcases huv with rfl | rfl <;> simp [coupledInteractionProb]
  · intro pred
    have hdiff : coupledInteractionProb 1 1 1 - coupledInteractionProb (-1) 1 1 = (1 : ℝ) / 2 := by
      norm_num [coupledInteractionProb]
    have htri : coupledInteractionProb 1 1 1 - coupledInteractionProb (-1) 1 1 ≤
        |pred (1, 1) - coupledInteractionProb 1 1 1| +
          |pred (1, 1) - coupledInteractionProb (-1) 1 1| := by
      have h1 : coupledInteractionProb 1 1 1 - pred (1, 1) ≤
          |pred (1, 1) - coupledInteractionProb 1 1 1| := by
        rw [abs_sub_comm]
        exact le_abs_self _
      have h2 : pred (1, 1) - coupledInteractionProb (-1) 1 1 ≤
          |pred (1, 1) - coupledInteractionProb (-1) 1 1| := le_abs_self _
      linarith
    have hm1 := le_max_left
      |pred (1, 1) - coupledInteractionProb 1 1 1|
      |pred (1, 1) - coupledInteractionProb (-1) 1 1|
    have hm2 := le_max_right
      |pred (1, 1) - coupledInteractionProb 1 1 1|
      |pred (1, 1) - coupledInteractionProb (-1) 1 1|
    linarith
  · intro pred
    set S₁ := ((1 : ℝ) / 4) * ∑ k : Fin 4,
      |pred (c1CornerGrid k) - coupledInteractionProb 1 (c1CornerGrid k).1 (c1CornerGrid k).2|
    set S₂ := ((1 : ℝ) / 4) * ∑ k : Fin 4,
      |pred (c1CornerGrid k) - coupledInteractionProb (-1) (c1CornerGrid k).1 (c1CornerGrid k).2|
    have hpt : ∀ k : Fin 4,
        coupledInteractionProb 1 (c1CornerGrid k).1 (c1CornerGrid k).2 -
          coupledInteractionProb (-1) (c1CornerGrid k).1 (c1CornerGrid k).2 ≤
        |pred (c1CornerGrid k) - coupledInteractionProb 1 (c1CornerGrid k).1 (c1CornerGrid k).2| +
          |pred (c1CornerGrid k) -
            coupledInteractionProb (-1) (c1CornerGrid k).1 (c1CornerGrid k).2| := by
      intro k
      have h1 : coupledInteractionProb 1 (c1CornerGrid k).1 (c1CornerGrid k).2 -
          pred (c1CornerGrid k) ≤
          |pred (c1CornerGrid k) -
            coupledInteractionProb 1 (c1CornerGrid k).1 (c1CornerGrid k).2| := by
        rw [abs_sub_comm]
        exact le_abs_self _
      have h2 : pred (c1CornerGrid k) -
          coupledInteractionProb (-1) (c1CornerGrid k).1 (c1CornerGrid k).2 ≤
          |pred (c1CornerGrid k) -
            coupledInteractionProb (-1) (c1CornerGrid k).1 (c1CornerGrid k).2| := le_abs_self _
      linarith
    have hsum_le :
        (∑ k : Fin 4,
          (coupledInteractionProb 1 (c1CornerGrid k).1 (c1CornerGrid k).2 -
            coupledInteractionProb (-1) (c1CornerGrid k).1 (c1CornerGrid k).2)) ≤
        (∑ k : Fin 4,
          |pred (c1CornerGrid k) -
            coupledInteractionProb 1 (c1CornerGrid k).1 (c1CornerGrid k).2|) +
        (∑ k : Fin 4,
          |pred (c1CornerGrid k) -
            coupledInteractionProb (-1) (c1CornerGrid k).1 (c1CornerGrid k).2|) := by
      rw [← Finset.sum_add_distrib]
      exact Finset.sum_le_sum fun k _ => hpt k
    have hval :
        (∑ k : Fin 4,
          (coupledInteractionProb 1 (c1CornerGrid k).1 (c1CornerGrid k).2 -
            coupledInteractionProb (-1) (c1CornerGrid k).1 (c1CornerGrid k).2)) =
        (49 : ℝ) / 32 := by
      norm_num [Fin.sum_univ_four, c1CornerGrid, coupledInteractionProb]
    have hm1 : S₁ ≤ max S₁ S₂ := le_max_left S₁ S₂
    have hm2 : S₂ ≤ max S₁ S₂ := le_max_right S₁ S₂
    dsimp [S₁, S₂] at hm1 hm2 ⊢
    linarith
  · intro s₁ s₂ u₀ v₀ hu₀ hv₀ heq
    dsimp [coupledInteractionProb] at heq
    have hprod_ne : ((1 : ℝ) / 4) * u₀ * v₀ ≠ 0 :=
      mul_ne_zero (mul_ne_zero (by norm_num) hu₀) hv₀
    have hsub : (s₁ - s₂) * (((1 : ℝ) / 4) * u₀ * v₀) = 0 := by linarith
    have hs : s₁ = s₂ := by
      rcases mul_eq_zero.mp hsub with h0 | h0
      · linarith
      · exact False.elim (hprod_ne h0)
    refine ⟨hs, ?_⟩
    intro u v
    rw [hs]

theorem disjoint_prompt_block_affine_rank : DisjointPromptBlockAffineRankStmt := by
  intro M F V blockOf baseResp activeResp
  dsimp only
  let sig : (∀ f : Fin F, Option (Fin (V f))) → (Fin M → ℝ) :=
    fun r m =>
      match r (blockOf m) with
      | none => baseResp m
      | some v => activeResp m v
  let sigZero : Fin M → ℝ := sig (fun _ => none)
  let contrast : (Σ f : Fin F, Fin (V f)) → (Fin M → ℝ) :=
    fun fv m =>
      if h : blockOf m = fv.1 then
        activeResp m (h ▸ fv.2) - baseResp m
      else 0
  have hdecomp : ∀ r : (∀ f : Fin F, Option (Fin (V f))),
      (fun m => sig r m - sigZero m) =
        ∑ fv : (Σ f : Fin F, Fin (V f)),
          (if r fv.1 = some fv.2 then (1 : ℝ) else 0) • contrast fv := by
    intro r
    funext m
    simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
    dsimp [sig, sigZero, contrast]
    cases hr : r (blockOf m) with
    | none =>
      rw [sub_self]
      symm
      refine Finset.sum_eq_zero fun fv _ => ?_
      rcases fv with ⟨f, v⟩
      dsimp only
      by_cases h : blockOf m = f
      · subst h
        simp [hr]
      · simp [h]
    | some v₀ =>
      symm
      rw [Finset.sum_eq_single ⟨blockOf m, v₀⟩]
      · simp [hr]
      · intro fv _ hne
        rcases fv with ⟨f, v⟩
        dsimp only
        by_cases h : blockOf m = f
        · subst h
          have hv : v ≠ v₀ := fun hv_eq => hne (by subst hv_eq; rfl)
          simp [hr, hv.symm]
        · simp [h]
      · intro hmem
        exact False.elim (hmem (Finset.mem_univ _))
  refine ⟨hdecomp, ?_⟩
  let T : ((Σ f : Fin F, Fin (V f)) → ℝ) →ₗ[ℝ] (Fin M → ℝ) :=
    { toFun := fun c => ∑ fv : (Σ f : Fin F, Fin (V f)), c fv • contrast fv
      map_add' := fun c₁ c₂ => by
        simp_rw [Pi.add_apply, add_smul, Finset.sum_add_distrib]
      map_smul' := fun a c => by
        simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply, Finset.smul_sum]
        refine Finset.sum_congr rfl fun fv _ => ?_
        rw [mul_smul] }
  have hsub : Submodule.span ℝ
      (Set.range (fun r : (∀ f : Fin F, Option (Fin (V f))) => sig r - sigZero)) ≤
      LinearMap.range T := by
    rw [Submodule.span_le]
    rintro y ⟨r, rfl⟩
    refine ⟨fun fv => if r fv.1 = some fv.2 then (1 : ℝ) else 0, ?_⟩
    dsimp [T]
    exact (hdecomp r).symm
  have h1 : Module.finrank ℝ
      (Submodule.span ℝ
        (Set.range (fun r : (∀ f : Fin F, Option (Fin (V f))) => sig r - sigZero))) ≤
      Module.finrank ℝ (LinearMap.range T) :=
    Submodule.finrank_mono hsub
  have h2 : Module.finrank ℝ (LinearMap.range T) ≤
      Module.finrank ℝ ((Σ f : Fin F, Fin (V f)) → ℝ) :=
    LinearMap.finrank_range_le T
  have h3 : Module.finrank ℝ ((Σ f : Fin F, Fin (V f)) → ℝ) = ∑ f : Fin F, V f := by
    rw [Module.finrank_pi (R := ℝ)]
    simp [Fintype.card_sigma]
  exact le_trans h1 (h3 ▸ h2)

theorem rare_motif_sampling_and_abstention : RareMotifSamplingAndAbstentionStmt := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro p M _ _
    simp [Finset.prod_const, Finset.card_fin]
  · intro U M₀ _ motif prompts R hR
    constructor
    · intro h m
      exact h m ⟨0, by omega⟩
    · intro h m _r
      exact h m
  · intro U _ pool motif M hsub
    have hset : (pool.powersetCard M).filter (fun s => Disjoint s motif) =
        (pool \ motif).powersetCard M := by
      ext s
      simp only [Finset.mem_filter, Finset.mem_powersetCard, Finset.subset_sdiff]
      tauto
    rw [hset, Finset.card_powersetCard, Finset.card_sdiff hsub]
  · intro q cNon aCtrl cov hq0 hq1 hc0 hc1 ha0 ha1 hcov
    have hmul : (1 - q) * cNon ≤ 1 - q := by
      have h1q : 0 ≤ 1 - q := by linarith
      nlinarith
    refine ⟨by linarith, ?_⟩
    intro hc_eq
    subst hc_eq
    linarith
  · intro Pop Transcript _ S C obs s₀ abstainProb hS hC hCS hobs
    have hsumC : (∑ i ∈ C, abstainProb (obs i)) = (C.card : ℝ) * abstainProb s₀ := by
      calc
        (∑ i ∈ C, abstainProb (obs i)) = ∑ _i ∈ C, abstainProb s₀ := by
          refine Finset.sum_congr rfl fun i hi => ?_
          rw [hobs i (hCS hi)]
        _ = (C.card : ℝ) * abstainProb s₀ := by
          simp
    have hsumS : (∑ i ∈ S, abstainProb (obs i)) = (S.card : ℝ) * abstainProb s₀ := by
      calc
        (∑ i ∈ S, abstainProb (obs i)) = ∑ _i ∈ S, abstainProb s₀ := by
          refine Finset.sum_congr rfl fun i hi => ?_
          rw [hobs i hi]
        _ = (S.card : ℝ) * abstainProb s₀ := by
          simp
    have hC_ne : (C.card : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hC.card_ne_zero
    have hS_ne : (S.card : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hS.card_ne_zero
    rw [hsumC, hsumS, mul_div_cancel_left₀ _ hC_ne, mul_div_cancel_left₀ _ hS_ne]

theorem gram_right_isometry_and_rescaling_scope : GramRightIsometryAndRescalingScopeStmt := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro M d₁ d₂ H Q hQ m₁ m₂
    have hstep : ∀ k : Fin d₂,
        (∑ a : Fin d₁, H m₁ a * Q a k) * (∑ b : Fin d₁, H m₂ b * Q b k) =
          ∑ a : Fin d₁, ∑ b : Fin d₁, H m₁ a * H m₂ b * (Q a k * Q b k) := by
      intro k
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun a _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun b _ => by ring
    simp_rw [hstep]
    rw [Finset.sum_comm]
    simp_rw [Finset.sum_comm (s := Finset.univ (α := Fin d₂))]
    have hinner : (∑ a : Fin d₁, ∑ b : Fin d₁, ∑ k : Fin d₂, H m₁ a * H m₂ b * (Q a k * Q b k)) =
        ∑ a : Fin d₁, ∑ b : Fin d₁, H m₁ a * H m₂ b * (∑ k : Fin d₂, Q a k * Q b k) := by
      refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => ?_
      rw [Finset.mul_sum]
    rw [hinner]
    simp only [hQ, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]
  · norm_num
  · simp [Fin.sum_univ_two]
    norm_num
  · intro H h w s σ A hs
    dsimp only
    refine ⟨?_, ?_⟩
    · intro i
      have hsi : |s (σ i)| ≠ 0 := abs_ne_zero.mpr (hs (σ i))
      rw [abs_mul, abs_div]
      field_simp [hsi]
      ring
    · have hterm : ∀ i : Fin H, (s (σ i) * h (σ i)) * (w (σ i) / s (σ i)) = h (σ i) * w (σ i) := by
        intro i
        have hsi := hs (σ i)
        field_simp [hsi]
        ring
      simp_rw [hterm]
      refine Finset.sum_bij (fun i _ => σ i) ?_ ?_ ?_ ?_
      · intro i hi
        simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hi ⊢
        exact hi
      · intro i₁ _ i₂ _ heq
        exact σ.injective heq
      · intro k hk
        simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hk
        refine ⟨σ.symm k, ?_, σ.apply_symm_apply k⟩
        simp [hk]
      · intro i _
        rfl
  · intro α _ l₁ l₂ hperm
    have hm : Multiset.ofList l₁ = Multiset.ofList l₂ := Multiset.coe_eq_coe.mpr hperm
    rw [hm]
  · dsimp only
    have hf1 : Int.floor ((1 : ℝ) / 2 + (1 : ℝ) / 2) = 1 := by
      norm_num
    have hf1_0 : Int.floor (((1 : ℤ) : ℝ) + 0) = 1 := by
      norm_num
    have hf_half : Int.floor ((1 : ℝ) / 2) = 0 := by
      rw [Int.floor_eq_iff]
      norm_num
    have hf_half_0 : Int.floor ((1 : ℝ) / 2 + 0) = 0 := by
      norm_num [hf_half]
    have hf_0_half : Int.floor (((0 : ℤ) : ℝ) + (1 : ℝ) / 2) = 0 := by
      norm_num [hf_half]
    rw [hf1, hf1_0, hf_half_0, hf_0_half]
    norm_num

end Muat.Extensions

end
