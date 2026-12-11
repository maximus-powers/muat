import Mathlib.LinearAlgebra.Basis.VectorSpace
import Mathlib.LinearAlgebra.Dimension.LinearMap
import Mathlib.Tactic
import MuatExtensions.AddonProofs
import MuatExtensions.FrameworkWave2Proofs
import MuatExtensions.FrameworkWave3Proofs
import MuatExtensions.FrameworkWave4Proofs
import MuatExtensions.FrameworkWave5Proofs
import MuatExtensions.FrameworkWave6Spec

noncomputable section

namespace Muat.Extensions

open scoped BigOperators Matrix

private def w6FinSuccPiEquiv (R : ℕ) (α : Type*) :
    (Fin (R + 1) → α) ≃ α × (Fin R → α) where
  toFun a := (a 0, fun i => a i.succ)
  invFun x := Fin.cases x.1 x.2
  left_inv a := by
    funext j
    refine Fin.cases ?_ ?_ j
    · rfl
    · intro _; rfl
  right_inv x := by
    rcases x with ⟨c, a⟩
    simp

private lemma w6IidDrawWeight_fin_cases {R k : ℕ} (p : Fin k → ℝ)
    (c : Fin k) (a : Fin R → Fin k) :
    iidDrawWeight p (Fin.cases c a) = p c * iidDrawWeight p a := by
  unfold iidDrawWeight
  rw [Fin.prod_univ_succ]
  simp

private lemma w6Sum_iidDrawWeight_eq_one {R k : ℕ} (p : Fin k → ℝ)
    (hp_sum : (∑ c : Fin k, p c) = 1) :
    (∑ a : Fin R → Fin k, iidDrawWeight p a) = 1 := by
  induction R with
  | zero =>
    let a0 : Fin 0 → Fin k := Fin.elim0
    have huniv : (Finset.univ : Finset (Fin 0 → Fin k)) = {a0} := by
      ext a
      simp only [Finset.mem_univ, Finset.mem_singleton, true_iff]
      funext i
      exact Fin.elim0 i
    rw [huniv, Finset.sum_singleton]
    unfold iidDrawWeight
    simp
  | succ m ih =>
    rw [← Equiv.sum_comp (w6FinSuccPiEquiv m (Fin k)).symm
      (fun a => iidDrawWeight p a)]
    rw [Fintype.sum_prod_type]
    have hrow : ∀ c : Fin k,
        (∑ a' : Fin m → Fin k,
          iidDrawWeight p ((w6FinSuccPiEquiv m (Fin k)).symm (c, a'))) =
        p c * (∑ a' : Fin m → Fin k, iidDrawWeight p a') := by
      intro c
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl (fun a' _ => ?_)
      exact w6IidDrawWeight_fin_cases p c a'
    simp_rw [hrow, ih, mul_one]
    exact hp_sum

private def w6PiPermLeftEquiv {R : ℕ} (σ : Equiv.Perm (Fin R)) (α : Type*) :
    (Fin R → α) ≃ (Fin R → α) where
  toFun a := a ∘ σ
  invFun a := a ∘ σ.symm
  left_inv a := by
    funext t
    simp
  right_inv a := by
    funext t
    simp

private lemma w6IidDrawWeight_comp_perm {R k : ℕ} (p : Fin k → ℝ)
    (σ : Equiv.Perm (Fin R)) (a : Fin R → Fin k) :
    iidDrawWeight p (a ∘ σ) = iidDrawWeight p a := by
  unfold iidDrawWeight
  exact Equiv.prod_comp σ (fun t => p (a t))

private lemma w6Iid_expect_one {R k : ℕ} (p : Fin k → ℝ)
    (hp_sum : (∑ c : Fin k, p c) = 1) (t₀ : Fin R) (g : Fin k → ℝ) :
    (∑ a : Fin R → Fin k, iidDrawWeight p a * g (a t₀)) =
      ∑ c : Fin k, p c * g c := by
  cases R with
  | zero => exact Fin.elim0 t₀
  | succ m =>
    let σ : Equiv.Perm (Fin (m + 1)) := Equiv.swap 0 t₀
    have hperm :
        (∑ a : Fin (m + 1) → Fin k, iidDrawWeight p a * g (a t₀)) =
          ∑ a : Fin (m + 1) → Fin k, iidDrawWeight p a * g (a 0) := by
      rw [← Equiv.sum_comp (w6PiPermLeftEquiv σ (Fin k))
        (fun a => iidDrawWeight p a * g (a t₀))]
      refine Finset.sum_congr rfl (fun a _ => ?_)
      change iidDrawWeight p (a ∘ σ) * g (a (σ t₀)) = iidDrawWeight p a * g (a 0)
      rw [w6IidDrawWeight_comp_perm]
      have hst : σ t₀ = 0 := Equiv.swap_apply_right 0 t₀
      rw [hst]
    rw [hperm]
    rw [← Equiv.sum_comp (w6FinSuccPiEquiv m (Fin k)).symm
      (fun a => iidDrawWeight p a * g (a 0))]
    rw [Fintype.sum_prod_type]
    refine Finset.sum_congr rfl (fun c _ => ?_)
    have hrow :
        (∑ a' : Fin m → Fin k,
          iidDrawWeight p (Fin.cases c a') *
            g ((Fin.cases c a' : Fin (m + 1) → Fin k) 0)) =
        (p c * g c) * ∑ a' : Fin m → Fin k, iidDrawWeight p a' := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl (fun a' _ => ?_)
      rw [w6IidDrawWeight_fin_cases]
      simp only [Fin.cases_zero]
      ring
    change (∑ a' : Fin m → Fin k,
        iidDrawWeight p (Fin.cases c a') *
          g ((Fin.cases c a' : Fin (m + 1) → Fin k) 0)) =
      p c * g c
    rw [hrow, w6Sum_iidDrawWeight_eq_one p hp_sum, mul_one]

private lemma w6Iid_expect_two {R k : ℕ} (p : Fin k → ℝ)
    (hp_sum : (∑ c : Fin k, p c) = 1) {t₁ t₂ : Fin R} (hne : t₁ ≠ t₂)
    (h : Fin k → Fin k → ℝ) :
    (∑ a : Fin R → Fin k, iidDrawWeight p a * h (a t₁) (a t₂)) =
      ∑ c₁ : Fin k, ∑ c₂ : Fin k, p c₁ * p c₂ * h c₁ c₂ := by
  rcases R with _ | _ | m
  · exact Fin.elim0 t₁
  · have h1 : t₁ = t₂ := Fin.ext (by omega)
    exact False.elim (hne h1)
  · let z0 : Fin (m + 2) := 0
    let z1 : Fin (m + 2) := (0 : Fin (m + 1)).succ
    have hz01 : z0 ≠ z1 := by
      intro heq
      have hv := congr_arg Fin.val heq
      simp [z0, z1] at hv
    let σ₁ : Equiv.Perm (Fin (m + 2)) := Equiv.swap t₁ z0
    have hs1_t1 : σ₁ t₁ = z0 := Equiv.swap_apply_left t₁ z0
    have hs1_t2_ne : σ₁ t₂ ≠ z0 := by
      intro heq
      apply hne
      apply σ₁.injective
      rw [hs1_t1, heq]
    let σ₂ : Equiv.Perm (Fin (m + 2)) := Equiv.swap (σ₁ t₂) z1
    have hs2_z0 : σ₂ z0 = z0 :=
      Equiv.swap_apply_of_ne_of_ne (Ne.symm hs1_t2_ne) hz01
    have hs2_t2 : σ₂ (σ₁ t₂) = z1 := Equiv.swap_apply_left (σ₁ t₂) z1
    let σ : Equiv.Perm (Fin (m + 2)) := σ₁.trans σ₂
    have hst1 : σ t₁ = z0 := by
      change σ₂ (σ₁ t₁) = z0
      rw [hs1_t1, hs2_z0]
    have hst2 : σ t₂ = z1 := hs2_t2
    have hperm :
        (∑ a : Fin (m + 2) → Fin k, iidDrawWeight p a * h (a t₁) (a t₂)) =
          ∑ a : Fin (m + 2) → Fin k, iidDrawWeight p a * h (a z0) (a z1) := by
      rw [← Equiv.sum_comp (w6PiPermLeftEquiv σ (Fin k))
        (fun a => iidDrawWeight p a * h (a t₁) (a t₂))]
      refine Finset.sum_congr rfl (fun a _ => ?_)
      change iidDrawWeight p (a ∘ σ) * h (a (σ t₁)) (a (σ t₂)) =
        iidDrawWeight p a * h (a z0) (a z1)
      rw [w6IidDrawWeight_comp_perm, hst1, hst2]
    rw [hperm]
    rw [← Equiv.sum_comp (w6FinSuccPiEquiv (m + 1) (Fin k)).symm
      (fun a => iidDrawWeight p a * h (a z0) (a z1))]
    rw [Fintype.sum_prod_type]
    refine Finset.sum_congr rfl (fun c₁ _ => ?_)
    have hstep1 :
        (∑ a1 : Fin (m + 1) → Fin k,
          iidDrawWeight p (Fin.cases c₁ a1) *
            h ((Fin.cases c₁ a1 : Fin (m + 2) → Fin k) z0)
              ((Fin.cases c₁ a1 : Fin (m + 2) → Fin k) z1)) =
        ∑ a1 : Fin (m + 1) → Fin k,
          iidDrawWeight p a1 * (p c₁ * h c₁ (a1 0)) := by
      refine Finset.sum_congr rfl (fun a1 _ => ?_)
      rw [w6IidDrawWeight_fin_cases]
      have hz0_eq : ((Fin.cases c₁ a1 : Fin (m + 2) → Fin k) z0) = c₁ := by
        change Fin.cases c₁ a1 0 = c₁
        simp only [Fin.cases_zero]
      have hz1_eq : ((Fin.cases c₁ a1 : Fin (m + 2) → Fin k) z1) = a1 0 := by
        change Fin.cases c₁ a1 (Fin.succ 0) = a1 0
        simp only [Fin.cases_succ]
      rw [hz0_eq, hz1_eq]
      ring
    change (∑ a1 : Fin (m + 1) → Fin k,
        iidDrawWeight p (Fin.cases c₁ a1) *
          h ((Fin.cases c₁ a1 : Fin (m + 2) → Fin k) z0)
            ((Fin.cases c₁ a1 : Fin (m + 2) → Fin k) z1)) =
      ∑ c₂ : Fin k, p c₁ * p c₂ * h c₁ c₂
    rw [hstep1, w6Iid_expect_one p hp_sum 0 (fun c₂ => p c₁ * h c₁ c₂)]
    refine Finset.sum_congr rfl (fun c₂ _ => by ring)

private lemma w6ExpectedHistBrier_eq {R k : ℕ} (p q : Fin k → ℝ)
    (hp_sum : (∑ c : Fin k, p c) = 1) (hR : 1 ≤ R) :
    expectedHistBrier R p q =
      l2DiffSq q p + (1 - ∑ c : Fin k, (p c) ^ 2) / (R : ℝ) := by
  have hR_pos : (0 : ℝ) < (R : ℝ) :=
    Nat.cast_pos.mpr (lt_of_lt_of_le Nat.zero_lt_one hR)
  have hR_ne : (R : ℝ) ≠ 0 := ne_of_gt hR_pos
  have h_emp_first : ∀ c : Fin k,
      (∑ a : Fin R → Fin k, iidDrawWeight p a * empHistFreq a c) = p c := by
    intro c
    unfold empHistFreq
    have hpull :
        (∑ a : Fin R → Fin k,
          iidDrawWeight p a * ((∑ t : Fin R, if a t = c then (1 : ℝ) else 0) / (R : ℝ))) =
        (∑ t : Fin R, ∑ a : Fin R → Fin k,
          iidDrawWeight p a * (if a t = c then (1 : ℝ) else 0)) / (R : ℝ) := by
      have h1 : ∀ a : Fin R → Fin k,
          iidDrawWeight p a * ((∑ t : Fin R, if a t = c then (1 : ℝ) else 0) / (R : ℝ)) =
            (∑ t : Fin R, iidDrawWeight p a * (if a t = c then (1 : ℝ) else 0)) / (R : ℝ) := by
        intro a
        rw [← Finset.mul_sum]
        ring
      simp_rw [h1]
      rw [← Finset.sum_div, Finset.sum_comm]
    rw [hpull]
    have hterm : ∀ t : Fin R,
        (∑ a : Fin R → Fin k, iidDrawWeight p a * (if a t = c then (1 : ℝ) else 0)) = p c := by
      intro t
      rw [w6Iid_expect_one p hp_sum t (fun x => if x = c then (1 : ℝ) else 0)]
      simp only [mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
    simp_rw [hterm, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    exact mul_div_cancel_left₀ (p c) hR_ne
  have h_emp_second : ∀ c : Fin k,
      (∑ a : Fin R → Fin k, iidDrawWeight p a * (empHistFreq a c) ^ 2) =
        (p c) ^ 2 + (p c - (p c) ^ 2) / (R : ℝ) := by
    intro c
    unfold empHistFreq
    have hsq_exp : ∀ a : Fin R → Fin k,
        iidDrawWeight p a *
          (((∑ t : Fin R, if a t = c then (1 : ℝ) else 0) / (R : ℝ)) ^ 2) =
        (∑ t : Fin R, ∑ s : Fin R,
          iidDrawWeight p a *
            ((if a t = c then (1 : ℝ) else 0) * (if a s = c then (1 : ℝ) else 0))) /
          ((R : ℝ) ^ 2) := by
      intro a
      have hprod :
          (∑ t : Fin R, if a t = c then (1 : ℝ) else 0) ^ 2 =
            ∑ t : Fin R, ∑ s : Fin R,
              (if a t = c then (1 : ℝ) else 0) * (if a s = c then (1 : ℝ) else 0) := by
        rw [sq, Finset.sum_mul]
        refine Finset.sum_congr rfl (fun t _ => Finset.mul_sum _ _ _)
      have hmul :
          iidDrawWeight p a *
            (∑ t : Fin R, ∑ s : Fin R,
              (if a t = c then (1 : ℝ) else 0) * (if a s = c then (1 : ℝ) else 0)) =
          ∑ t : Fin R, ∑ s : Fin R,
            iidDrawWeight p a *
              ((if a t = c then (1 : ℝ) else 0) * (if a s = c then (1 : ℝ) else 0)) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl (fun t _ => Finset.mul_sum _ _ _)
      rw [div_pow, hprod, ← hmul]
      ring
    simp_rw [hsq_exp]
    rw [← Finset.sum_div, Finset.sum_comm]
    have hswap2 :
        (∑ t : Fin R, ∑ a : Fin R → Fin k, ∑ s : Fin R,
          iidDrawWeight p a *
            ((if a t = c then (1 : ℝ) else 0) * (if a s = c then (1 : ℝ) else 0))) =
        ∑ t : Fin R, ∑ s : Fin R, ∑ a : Fin R → Fin k,
          iidDrawWeight p a *
            ((if a t = c then (1 : ℝ) else 0) * (if a s = c then (1 : ℝ) else 0)) :=
      Finset.sum_congr rfl (fun _ _ => Finset.sum_comm)
    rw [hswap2]
    have hrow : ∀ t : Fin R,
        (∑ s : Fin R, ∑ a : Fin R → Fin k,
          iidDrawWeight p a *
            ((if a t = c then (1 : ℝ) else 0) * (if a s = c then (1 : ℝ) else 0))) =
        p c + ((R : ℝ) - 1) * (p c) ^ 2 := by
      intro t
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ t)]
      have hdiag :
          (∑ a : Fin R → Fin k,
            iidDrawWeight p a *
              ((if a t = c then (1 : ℝ) else 0) * (if a t = c then (1 : ℝ) else 0))) =
          p c := by
        have h1 : ∀ a : Fin R → Fin k,
            (if a t = c then (1 : ℝ) else 0) * (if a t = c then (1 : ℝ) else 0) =
              if a t = c then (1 : ℝ) else 0 := by
          intro a
          by_cases h : a t = c <;> simp [h]
        simp_rw [h1]
        rw [w6Iid_expect_one p hp_sum t (fun x => if x = c then (1 : ℝ) else 0)]
        simp only [mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
      have hoff : ∀ s ∈ (Finset.univ : Finset (Fin R)).erase t,
          (∑ a : Fin R → Fin k,
            iidDrawWeight p a *
              ((if a t = c then (1 : ℝ) else 0) * (if a s = c then (1 : ℝ) else 0))) =
          (p c) ^ 2 := by
        intro s hs
        have hts : t ≠ s := Ne.symm (Finset.ne_of_mem_erase hs)
        rw [w6Iid_expect_two p hp_sum hts
          (fun c₁ c₂ => (if c₁ = c then (1 : ℝ) else 0) * (if c₂ = c then (1 : ℝ) else 0))]
        have hin : ∀ c₁ : Fin k,
            (∑ c₂ : Fin k, p c₁ * p c₂ *
              ((if c₁ = c then (1 : ℝ) else 0) * (if c₂ = c then (1 : ℝ) else 0))) =
            if c₁ = c then p c₁ * p c else 0 := by
          intro c₁
          by_cases hc1 : c₁ = c
          · simp only [hc1, ↓reduceIte, one_mul, mul_ite, mul_one, mul_zero,
              Finset.sum_ite_eq', Finset.mem_univ]
          · simp [hc1]
        simp_rw [hin]
        simp only [Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
        ring
      rw [hdiag, Finset.sum_congr rfl hoff, Finset.sum_const, nsmul_eq_mul]
      have hcard : ((Finset.univ : Finset (Fin R)).erase t).card = R - 1 := by
        rw [Finset.card_erase_of_mem (Finset.mem_univ t), Finset.card_univ, Fintype.card_fin]
      rw [hcard, Nat.cast_sub hR, Nat.cast_one]
    simp_rw [hrow, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hR_ne]
    ring
  unfold expectedHistBrier l2DiffSq
  have hswap_outer :
      (∑ a : Fin R → Fin k, iidDrawWeight p a * ∑ c : Fin k, (q c - empHistFreq a c) ^ 2) =
      ∑ c : Fin k, ∑ a : Fin R → Fin k, iidDrawWeight p a * (q c - empHistFreq a c) ^ 2 := by
    simp_rw [Finset.mul_sum]
    exact Finset.sum_comm
  rw [hswap_outer]
  have h_per_c : ∀ c : Fin k,
      (∑ a : Fin R → Fin k, iidDrawWeight p a * (q c - empHistFreq a c) ^ 2) =
        (q c - p c) ^ 2 + (p c - (p c) ^ 2) / (R : ℝ) := by
    intro c
    have hexp_a : ∀ a : Fin R → Fin k,
        iidDrawWeight p a * (q c - empHistFreq a c) ^ 2 =
          (q c) ^ 2 * iidDrawWeight p a -
            (2 * q c) * (iidDrawWeight p a * empHistFreq a c) +
            iidDrawWeight p a * (empHistFreq a c) ^ 2 := by
      intro a
      ring
    simp_rw [hexp_a]
    rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum,
      w6Sum_iidDrawWeight_eq_one p hp_sum, h_emp_first c, h_emp_second c]
    ring
  simp_rw [h_per_c]
  rw [Finset.sum_add_distrib, ← Finset.sum_div, Finset.sum_sub_distrib, hp_sum]

theorem histogram_sampled_excess_brier_and_collision_unbiasedness :
    HistogramSampledExcessBrierAndCollisionUnbiasednessStmt := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro R k p q hp_nn hp_sum hR
    refine ⟨?_, w6Sum_iidDrawWeight_eq_one p hp_sum, w6ExpectedHistBrier_eq p q hp_sum hR⟩
    intro a
    unfold iidDrawWeight
    exact Finset.prod_nonneg (fun t _ => hp_nn (a t))
  · let fairCoin : Fin 2 → ℝ := ![(1 : ℝ) / 2, (1 : ℝ) / 2]
    have hnn : ∀ c : Fin 2, 0 ≤ fairCoin c := by
      intro c
      fin_cases c <;> norm_num [fairCoin]
    have hsum : (∑ c : Fin 2, fairCoin c) = 1 := by
      rw [Fin.sum_univ_two]
      norm_num [fairCoin]
    have hl2 : l2DiffSq fairCoin fairCoin = 0 := by
      unfold l2DiffSq
      simp
    have hsq : (∑ c : Fin 2, (fairCoin c) ^ 2) = (1 : ℝ) / 2 := by
      rw [Fin.sum_univ_two]
      norm_num [fairCoin]
    have hb1 : expectedHistBrier 1 fairCoin fairCoin = (1 : ℝ) / 2 := by
      rw [w6ExpectedHistBrier_eq fairCoin fairCoin hsum (by decide), hl2, hsq]
      norm_num
    have hb3 : expectedHistBrier 3 fairCoin fairCoin = (1 : ℝ) / 6 := by
      rw [w6ExpectedHistBrier_eq fairCoin fairCoin hsum (by decide), hl2, hsq]
      norm_num
    have hb8 : expectedHistBrier 8 fairCoin fairCoin = (1 : ℝ) / 16 := by
      rw [w6ExpectedHistBrier_eq fairCoin fairCoin hsum (by decide), hl2, hsq]
      norm_num
    exact ⟨hnn, hsum, hl2, hb1, hb3, hb8⟩
  · intro R k p q _hp_nn hp_sum hR2
    have hR1 : 1 ≤ R := le_trans (by decide : 1 ≤ 2) hR2
    have hR2_real : (2 : ℝ) ≤ (R : ℝ) := Nat.ofNat_le_cast.mpr hR2
    have hR_ne : (R : ℝ) ≠ 0 := by linarith
    have hRm1_ne : (R : ℝ) - 1 ≠ 0 := by linarith
    have hdenom_ne : (R : ℝ) * ((R : ℝ) - 1) ≠ 0 := mul_ne_zero hR_ne hRm1_ne
    have hcoll :
        (∑ a : Fin R → Fin k, iidDrawWeight p a * offDiagCollisionEst a) =
          ∑ c : Fin k, (p c) ^ 2 := by
      unfold offDiagCollisionEst
      have hpull :
          (∑ a : Fin R → Fin k,
            iidDrawWeight p a *
              ((∑ t : Fin R, ∑ s ∈ Finset.univ.erase t,
                if a t = a s then (1 : ℝ) else 0) /
                ((R : ℝ) * ((R : ℝ) - 1)))) =
          (∑ t : Fin R, ∑ s ∈ Finset.univ.erase t, ∑ a : Fin R → Fin k,
            iidDrawWeight p a * (if a t = a s then (1 : ℝ) else 0)) /
            ((R : ℝ) * ((R : ℝ) - 1)) := by
        have h1 : ∀ a : Fin R → Fin k,
            iidDrawWeight p a *
              ((∑ t : Fin R, ∑ s ∈ Finset.univ.erase t,
                if a t = a s then (1 : ℝ) else 0) /
                ((R : ℝ) * ((R : ℝ) - 1))) =
            (iidDrawWeight p a *
              (∑ t : Fin R, ∑ s ∈ Finset.univ.erase t,
                if a t = a s then (1 : ℝ) else 0)) /
              ((R : ℝ) * ((R : ℝ) - 1)) := fun _ => by ring
        simp_rw [h1]
        rw [← Finset.sum_div]
        congr 1
        simp_rw [Finset.mul_sum]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl (fun t _ => ?_)
        exact Finset.sum_comm
      rw [hpull]
      have hpair : ∀ (t : Fin R), ∀ s ∈ (Finset.univ : Finset (Fin R)).erase t,
          (∑ a : Fin R → Fin k, iidDrawWeight p a * (if a t = a s then (1 : ℝ) else 0)) =
            ∑ c : Fin k, (p c) ^ 2 := by
        intro t s hs
        have hts : t ≠ s := Ne.symm (Finset.ne_of_mem_erase hs)
        rw [w6Iid_expect_two p hp_sum hts (fun c₁ c₂ => if c₁ = c₂ then (1 : ℝ) else 0)]
        refine Finset.sum_congr rfl (fun c₁ _ => ?_)
        simp only [mul_ite, mul_one, mul_zero, Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]
        ring
      have hrow : ∀ t : Fin R,
          (∑ s ∈ (Finset.univ : Finset (Fin R)).erase t, ∑ a : Fin R → Fin k,
            iidDrawWeight p a * (if a t = a s then (1 : ℝ) else 0)) =
          ((R : ℝ) - 1) * ∑ c : Fin k, (p c) ^ 2 := by
        intro t
        rw [Finset.sum_congr rfl (hpair t), Finset.sum_const, nsmul_eq_mul]
        have hcard : ((Finset.univ : Finset (Fin R)).erase t).card = R - 1 := by
          rw [Finset.card_erase_of_mem (Finset.mem_univ t), Finset.card_univ, Fintype.card_fin]
        rw [hcard, Nat.cast_sub hR1, Nat.cast_one]
      simp_rw [hrow, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
        ← mul_assoc]
      exact mul_div_cancel_left₀ (∑ c : Fin k, (p c) ^ 2) hdenom_ne
    refine ⟨hcoll, ?_⟩
    unfold unbiasedExcessBrierEst
    have hsplit :
        (∑ a : Fin R → Fin k,
          iidDrawWeight p a *
            (l2DiffSq q (empHistFreq a) - (1 - offDiagCollisionEst a) / (R : ℝ))) =
        expectedHistBrier R p q -
          ((∑ a : Fin R → Fin k, iidDrawWeight p a) -
            (∑ a : Fin R → Fin k, iidDrawWeight p a * offDiagCollisionEst a)) / (R : ℝ) := by
      unfold expectedHistBrier
      have hterm : ∀ a : Fin R → Fin k,
          iidDrawWeight p a *
            (l2DiffSq q (empHistFreq a) - (1 - offDiagCollisionEst a) / (R : ℝ)) =
          iidDrawWeight p a * l2DiffSq q (empHistFreq a) -
            (iidDrawWeight p a - iidDrawWeight p a * offDiagCollisionEst a) / (R : ℝ) :=
        fun _ => by ring
      simp_rw [hterm]
      rw [Finset.sum_sub_distrib, ← Finset.sum_div, Finset.sum_sub_distrib]
    rw [hsplit, w6ExpectedHistBrier_eq p q hp_sum hR1,
      w6Sum_iidDrawWeight_eq_one p hp_sum, hcoll]
    ring
  · intro k p q1 q2 hp_sum
    have h_onehot_decomp : ∀ q : Fin k → ℝ,
        (∑ c : Fin k, p c * l2DiffSq q (classOneHot c)) =
          l2DiffSq q p + (1 - ∑ c : Fin k, (p c) ^ 2) := by
      intro q
      have h_oh : ∀ c : Fin k,
          l2DiffSq q (classOneHot c) = 1 - 2 * q c + ∑ j : Fin k, (q j) ^ 2 := by
        intro c
        unfold l2DiffSq classOneHot
        have hterm : ∀ j : Fin k,
            (q j - if j = c then (1 : ℝ) else 0) ^ 2 =
              (if j = c then 1 - 2 * q j else 0) + (q j) ^ 2 := by
          intro j
          by_cases hjc : j = c
          · subst hjc; simp; ring
          · simp [hjc]
        simp_rw [hterm]
        rw [Finset.sum_add_distrib, Finset.sum_ite_eq' Finset.univ c (fun j => 1 - 2 * q j)]
        simp
      simp_rw [h_oh]
      have hlhs :
          (∑ c : Fin k, p c * (1 - 2 * q c + ∑ j : Fin k, (q j) ^ 2)) =
            (∑ c : Fin k, p c) - 2 * (∑ c : Fin k, p c * q c) +
              (∑ c : Fin k, p c) * (∑ j : Fin k, (q j) ^ 2) := by
        have ht : ∀ c : Fin k,
            p c * (1 - 2 * q c + ∑ j : Fin k, (q j) ^ 2) =
              p c - 2 * (p c * q c) + p c * (∑ j : Fin k, (q j) ^ 2) :=
          fun _ => by ring
        simp_rw [ht]
        rw [Finset.sum_add_distrib, Finset.sum_sub_distrib,
          ← Finset.mul_sum, ← Finset.sum_mul]
      have hrhs :
          l2DiffSq q p + (1 - ∑ c : Fin k, (p c) ^ 2) =
            1 - 2 * (∑ c : Fin k, p c * q c) + ∑ c : Fin k, (q c) ^ 2 := by
        unfold l2DiffSq
        have ht : ∀ c : Fin k, (q c - p c) ^ 2 = (q c) ^ 2 - 2 * (p c * q c) + (p c) ^ 2 :=
          fun _ => by ring
        simp_rw [ht]
        rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
        ring
      rw [hlhs, hp_sum, hrhs]
      ring
    refine ⟨?_, ?_⟩
    · simp_rw [mul_sub]
      rw [Finset.sum_sub_distrib, h_onehot_decomp q1, h_onehot_decomp q2]
      ring
    · rw [w6ExpectedHistBrier_eq p q1 hp_sum (by decide),
        w6ExpectedHistBrier_eq p q2 hp_sum (by decide)]
      ring

private lemma w6DiagMat_transpose {r : ℕ} (s : Fin r → ℝ) :
    (diagMat s)ᵀ = diagMat s := by
  ext i j
  unfold diagMat
  by_cases h : i = j
  · subst h; simp
  · have h2 : j ≠ i := Ne.symm h
    simp [h, h2]

private lemma w6DiagMat_mul_diagMat {r : ℕ} (s t : Fin r → ℝ) :
    diagMat s * diagMat t = diagMat (fun l => s l * t l) := by
  ext i j
  unfold diagMat
  rw [Matrix.mul_apply, Finset.sum_eq_single i]
  · by_cases hij : i = j
    · subst hij; simp
    · simp [hij]
  · intro k _ hki
    have hik : i ≠ k := Ne.symm hki
    simp [hik]
  · intro hi
    exact False.elim (hi (Finset.mem_univ i))

private lemma w6PosDefQuadZero {r n : ℕ}
    (A : Matrix (Fin r) (Fin n) ℝ) (lam : ℝ) (hlam : 0 < lam)
    (v : Fin n → ℝ)
    (hz : (∑ i : Fin n, v i * ∑ j : Fin n,
      (Aᵀ * A + lam • (1 : Matrix (Fin n) (Fin n) ℝ)) i j * v j) = 0) :
    v = 0 := by
  have hquad :
      (∑ i : Fin n, v i * ∑ j : Fin n,
        (Aᵀ * A + lam • (1 : Matrix (Fin n) (Fin n) ℝ)) i j * v j) =
      (∑ k : Fin r, (∑ i : Fin n, A k i * v i) ^ 2) +
        lam * (∑ i : Fin n, (v i) ^ 2) := by
    have hsplit :
        (∑ i : Fin n, v i * ∑ j : Fin n,
          (Aᵀ * A + lam • (1 : Matrix (Fin n) (Fin n) ℝ)) i j * v j) =
        (∑ i : Fin n, ∑ j : Fin n, (Aᵀ * A) i j * (v i * v j)) +
          (∑ i : Fin n, v i * ∑ j : Fin n,
            (lam • (1 : Matrix (Fin n) (Fin n) ℝ)) i j * v j) := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      simp only [Matrix.add_apply, add_mul, Finset.sum_add_distrib, mul_add,
        Finset.mul_sum]
      congr 1
      refine Finset.sum_congr rfl (fun j _ => by ring)
    have h1 :
        (∑ i : Fin n, ∑ j : Fin n, (Aᵀ * A) i j * (v i * v j)) =
          ∑ k : Fin r, (∑ i : Fin n, A k i * v i) ^ 2 := by
      have hexp : ∀ i j : Fin n,
          (Aᵀ * A) i j * (v i * v j) =
            ∑ k : Fin r, (A k i * v i) * (A k j * v j) := by
        intro i j
        rw [Matrix.mul_apply, Finset.sum_mul]
        refine Finset.sum_congr rfl (fun k _ => ?_)
        simp only [Matrix.transpose_apply]
        ring
      simp_rw [hexp]
      have hcomm1 :
          (∑ i : Fin n, ∑ j : Fin n, ∑ k : Fin r, (A k i * v i) * (A k j * v j)) =
            ∑ i : Fin n, ∑ k : Fin r, ∑ j : Fin n, (A k i * v i) * (A k j * v j) :=
        Finset.sum_congr rfl (fun _ _ => Finset.sum_comm)
      rw [hcomm1, Finset.sum_comm]
      refine Finset.sum_congr rfl (fun k _ => ?_)
      rw [sq, Finset.sum_mul]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      rw [Finset.mul_sum]
    have h2 :
        (∑ i : Fin n, v i * ∑ j : Fin n,
          (lam • (1 : Matrix (Fin n) (Fin n) ℝ)) i j * v j) =
          lam * (∑ i : Fin n, (v i) ^ 2) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      rw [Finset.sum_eq_single i]
      · simp only [Matrix.smul_apply, Matrix.one_apply, ↓reduceIte, smul_eq_mul]
        ring
      · intro j _ hji
        have hij : i ≠ j := Ne.symm hji
        simp [Matrix.smul_apply, Matrix.one_apply, hij]
      · intro hi
        exact False.elim (hi (Finset.mem_univ i))
    rw [hsplit, h1, h2]
  rw [hquad] at hz
  have hA_nn : 0 ≤ ∑ k : Fin r, (∑ i : Fin n, A k i * v i) ^ 2 :=
    Finset.sum_nonneg (fun k _ => sq_nonneg _)
  have hv_nn : 0 ≤ ∑ i : Fin n, (v i) ^ 2 :=
    Finset.sum_nonneg (fun i _ => sq_nonneg _)
  have hv_zero : (∑ i : Fin n, (v i) ^ 2) = 0 := by
    by_contra hne
    have hv_pos : 0 < ∑ i : Fin n, (v i) ^ 2 := lt_of_le_of_ne hv_nn (Ne.symm hne)
    have hprod_pos : 0 < lam * (∑ i : Fin n, (v i) ^ 2) := mul_pos hlam hv_pos
    linarith
  funext i
  have hi0 := (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => sq_nonneg (v j))).mp
    hv_zero i (Finset.mem_univ i)
  exact sq_eq_zero_iff.mp hi0

private lemma w6GramPlusPosRidgeUniqueSolve {r n c : ℕ}
    (A : Matrix (Fin r) (Fin n) ℝ) (lam : ℝ) (hlam : 0 < lam)
    (Rhs : Matrix (Fin n) (Fin c) ℝ) :
    ∃! X : Matrix (Fin n) (Fin c) ℝ,
      (Aᵀ * A + lam • (1 : Matrix (Fin n) (Fin n) ℝ)) * X = Rhs := by
  set M : Matrix (Fin n) (Fin n) ℝ := Aᵀ * A + lam • (1 : Matrix (Fin n) (Fin n) ℝ)
  let L : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ) :=
    { toFun := fun v i => ∑ j : Fin n, M i j * v j
      map_add' := fun u v => by
        funext i
        simp only [Pi.add_apply, mul_add, Finset.sum_add_distrib]
      map_smul' := fun a v => by
        funext i
        simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply, Finset.mul_sum]
        refine Finset.sum_congr rfl (fun j _ => by ring) }
  have hsurj : ∀ b : Fin n → ℝ, ∃ x : Fin n → ℝ, L x = b := by
    intro b
    have hb_mem : b ∈ LinearMap.range L := by
      by_contra hb_not
      let W : Submodule ℝ (Fin n → ℝ) := LinearMap.range L
      let qStar : (Fin n → ℝ) ⧸ W := W.mkQ b
      have hq_ne : qStar ≠ 0 := by
        intro hq0
        have hmk : (Submodule.Quotient.mk b : (Fin n → ℝ) ⧸ W) = 0 := hq0
        exact hb_not ((Submodule.Quotient.mk_eq_zero W).mp hmk)
      let B := Basis.ofVectorSpace ℝ ((Fin n → ℝ) ⧸ W)
      have hrepr_ne : B.repr qStar ≠ 0 :=
        fun hr0 => hq_ne (B.repr.map_eq_zero_iff.mp hr0)
      have hex_idx : ∃ b₀, (B.repr qStar) b₀ ≠ 0 := by
        by_contra hall
        push_neg at hall
        apply hrepr_ne
        ext idx
        exact hall idx
      rcases hex_idx with ⟨b₀, hb₀⟩
      let ψ : ((Fin n → ℝ) ⧸ W) →ₗ[ℝ] ℝ :=
        (Finsupp.lapply b₀).comp B.repr.toLinearMap
      let φ : (Fin n → ℝ) →ₗ[ℝ] ℝ := ψ.comp W.mkQ
      let eBasis : Fin n → (Fin n → ℝ) := fun j k => if k = j then 1 else 0
      let δ : Fin n → ℝ := fun j => φ (eBasis j)
      have hφ_rep : ∀ v : Fin n → ℝ, (∑ j : Fin n, δ j * v j) = φ v := by
        intro v
        have hv : v = ∑ j : Fin n, v j • eBasis j := by
          funext k
          simp [eBasis, Finset.sum_apply]
        conv_rhs => rw [hv]
        rw [map_sum]
        refine Finset.sum_congr rfl (fun j _ => ?_)
        rw [map_smul, smul_eq_mul]
        dsimp [δ]
        ring
      have hLδ_mem : L δ ∈ W := ⟨δ, rfl⟩
      have hq_Lδ : W.mkQ (L δ) = 0 :=
        (Submodule.Quotient.mk_eq_zero W).mpr hLδ_mem
      have hφ_Lδ : φ (L δ) = 0 := by
        change ψ (W.mkQ (L δ)) = 0
        rw [hq_Lδ, map_zero]
      have hquad0 : (∑ i : Fin n, δ i * ∑ j : Fin n, M i j * δ j) = 0 := by
        have hrep := hφ_rep (L δ)
        dsimp [L] at hrep
        rw [hrep]
        exact hφ_Lδ
      have hδ0 : δ = 0 := w6PosDefQuadZero A lam hlam δ hquad0
      have hφ_b : φ b = 0 := by
        rw [← hφ_rep b, hδ0]
        simp
      exact hb₀ hφ_b
    rcases hb_mem with ⟨x, hx⟩
    exact ⟨x, hx⟩
  let Xsol : Matrix (Fin n) (Fin c) ℝ :=
    fun i l => Classical.choose (hsurj (fun k => Rhs k l)) i
  have hXsol : M * Xsol = Rhs := by
    ext i l
    have hl := Classical.choose_spec (hsurj (fun k => Rhs k l))
    have hli := congr_fun hl i
    simpa [L, Xsol, Matrix.mul_apply] using hli
  refine ⟨Xsol, hXsol, ?_⟩
  intro X' hX'
  ext i l
  let diff : Fin n → ℝ := fun k => X' k l - Xsol k l
  have hdiff_mul : ∀ k : Fin n, (∑ j : Fin n, M k j * diff j) = 0 := by
    intro k
    have hk1 := congr_fun (congr_fun hX' k) l
    have hk2 := congr_fun (congr_fun hXsol k) l
    simp only [Matrix.mul_apply] at hk1 hk2
    dsimp [diff]
    simp_rw [mul_sub]
    rw [Finset.sum_sub_distrib, hk1, hk2, sub_self]
  have hquad0 : (∑ k : Fin n, diff k * ∑ j : Fin n, M k j * diff j) = 0 := by
    simp_rw [hdiff_mul, mul_zero, Finset.sum_const_zero]
  have hdiff0 : diff = 0 := w6PosDefQuadZero A lam hlam diff hquad0
  have hi := congr_fun hdiff0 i
  dsimp [diff] at hi
  linarith

private lemma w6ReplicateRows_scaled_mul {n d1 d2 k : ℕ}
    (A : Matrix (Fin n) (Fin d1) ℝ)
    (B : Matrix (Fin n) (Fin d2) ℝ)
    (hk : 1 ≤ k) :
    ((1 : ℝ) / (Fintype.card (Fin k × Fin n) : ℝ)) •
      ((replicateRowsMat k A)ᵀ * replicateRowsMat k B) =
    ((1 : ℝ) / (Fintype.card (Fin n) : ℝ)) • (Aᵀ * B) := by
  have hk_pos : (0 : ℝ) < (k : ℝ) :=
    Nat.cast_pos.mpr (lt_of_lt_of_le Nat.zero_lt_one hk)
  have hk_ne : (k : ℝ) ≠ 0 := ne_of_gt hk_pos
  ext i j
  simp only [Matrix.smul_apply, smul_eq_mul, Matrix.mul_apply, Matrix.transpose_apply,
    replicateRowsMat, Fintype.card_prod, Fintype.card_fin, Nat.cast_mul]
  rw [Fintype.sum_prod_type]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  calc
    (1 / ((k : ℝ) * (n : ℝ))) * ((k : ℝ) * ∑ s : Fin n, A s i * B s j)
        = (((k : ℝ) * ∑ s : Fin n, A s i * B s j)) / ((k : ℝ) * (n : ℝ)) := by ring
    _ = (∑ s : Fin n, A s i * B s j) / (n : ℝ) :=
        mul_div_mul_left (∑ s : Fin n, A s i * B s j) (n : ℝ) hk_ne
    _ = 1 / (n : ℝ) * ∑ s : Fin n, A s i * B s j := by ring

private lemma w6SqMulDeltaLtIff {a b delta : ℝ}
    (ha : 0 < a) (hb : 0 < b) (hd : delta ≠ 0) :
    a ^ 2 * delta ^ 2 < b ^ 2 * delta ^ 2 ↔ a < b := by
  have hd2 : 0 < delta ^ 2 := sq_pos_of_ne_zero hd
  rw [mul_lt_mul_right hd2]
  constructor
  · intro hsq
    nlinarith
  · intro hlt
    nlinarith

theorem subdomain_weighted_dual_gram_woodbury_equivalence_and_imbalance_crowding :
    SubdomainWeightedDualGramWoodburyEquivalenceAndImbalanceCrowdingStmt := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro m d c H Y w lam hw hlam
    dsimp
    set W := diagMat w
    set Whalf := sqrtDiagMat w
    set P := Hᵀ * W * H + lam • (1 : Matrix (Fin d) (Fin d) ℝ)
    set D := Whalf * H * Hᵀ * Whalf + lam • (1 : Matrix (Fin m) (Fin m) ℝ)
    have hWhalf_sq : Whalf * Whalf = W := by
      dsimp [Whalf, W, sqrtDiagMat]
      rw [w6DiagMat_mul_diagMat]
      apply congr_arg diagMat
      funext i
      exact Real.mul_self_sqrt (le_of_lt (hw i))
    have hWhalf_tr : Whalfᵀ = Whalf := by
      dsimp [Whalf, sqrtDiagMat]
      exact w6DiagMat_transpose _
    have h_inter1 : (Hᵀ * Whalf) * D = P * (Hᵀ * Whalf) := by
      dsimp [D, P]
      rw [Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul, Matrix.smul_mul,
        Matrix.mul_one, Matrix.one_mul]
      congr 1
      calc
        (Hᵀ * Whalf) * (Whalf * H * Hᵀ * Whalf)
            = (Hᵀ * (Whalf * Whalf) * H) * (Hᵀ * Whalf) := by
              simp only [Matrix.mul_assoc]
        _ = (Hᵀ * W * H) * (Hᵀ * Whalf) := by rw [hWhalf_sq]
    have h_inter2 :
        (Hᵀ * W) * (H * Hᵀ * W + lam • (1 : Matrix (Fin m) (Fin m) ℝ)) =
          P * (Hᵀ * W) := by
      dsimp [P]
      rw [Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul, Matrix.smul_mul,
        Matrix.mul_one, Matrix.one_mul]
      congr 1
      simp only [Matrix.mul_assoc]
    have hP_gram :
        P = (Whalf * H)ᵀ * (Whalf * H) + lam • (1 : Matrix (Fin d) (Fin d) ℝ) := by
      dsimp [P]
      congr 1
      rw [Matrix.transpose_mul, hWhalf_tr]
      calc
        Hᵀ * W * H = Hᵀ * (Whalf * Whalf) * H := by rw [hWhalf_sq]
        _ = (Hᵀ * Whalf) * (Whalf * H) := by simp only [Matrix.mul_assoc]
    have hD_gram :
        D = (Hᵀ * Whalf)ᵀ * (Hᵀ * Whalf) + lam • (1 : Matrix (Fin m) (Fin m) ℝ) := by
      dsimp [D]
      congr 1
      rw [Matrix.transpose_mul, Matrix.transpose_transpose, hWhalf_tr]
      simp only [Matrix.mul_assoc]
    have hP_uniq : ∃! dW : Matrix (Fin d) (Fin c) ℝ, P * dW = Hᵀ * W * Y := by
      rw [hP_gram]
      exact w6GramPlusPosRidgeUniqueSolve (Whalf * H) lam hlam (Hᵀ * W * Y)
    have hD_uniq : ∃! alpha : Matrix (Fin m) (Fin c) ℝ, D * alpha = Whalf * Y := by
      rw [hD_gram]
      exact w6GramPlusPosRidgeUniqueSolve (Hᵀ * Whalf) lam hlam (Whalf * Y)
    refine ⟨hWhalf_sq, h_inter1, h_inter2, hP_uniq, hD_uniq, ?_⟩
    intro dW alpha hD_sol
    have hP_sol : P * ((Hᵀ * Whalf) * alpha) = Hᵀ * W * Y := by
      calc
        P * ((Hᵀ * Whalf) * alpha)
            = (P * (Hᵀ * Whalf)) * alpha := by simp only [Matrix.mul_assoc]
        _ = ((Hᵀ * Whalf) * D) * alpha := by rw [← h_inter1]
        _ = (Hᵀ * Whalf) * (D * alpha) := by simp only [Matrix.mul_assoc]
        _ = (Hᵀ * Whalf) * (Whalf * Y) := by rw [hD_sol]
        _ = Hᵀ * (Whalf * Whalf) * Y := by simp only [Matrix.mul_assoc]
        _ = Hᵀ * W * Y := by rw [hWhalf_sq]
    refine ⟨hP_sol, ?_⟩
    constructor
    · intro hdW
      rcases hP_uniq with ⟨x0, _hx0, huniq⟩
      have h1 : dW = x0 := huniq dW hdW
      have h2 : (Hᵀ * Whalf) * alpha = x0 := huniq ((Hᵀ * Whalf) * alpha) hP_sol
      rw [h1, h2]
    · intro heq
      rw [heq]
      exact hP_sol
  · intro nMaj nRare d c k Hmaj Ymaj Hrare Yrare dW lam _hnMaj _hnRare hk
    have hG :
        balancedTwoSubdomainGram (replicateRowsMat k Hmaj) Hrare =
          balancedTwoSubdomainGram Hmaj Hrare := by
      unfold balancedTwoSubdomainGram
      rw [w6ReplicateRows_scaled_mul Hmaj Hmaj hk]
    have hR :
        balancedTwoSubdomainRhs (replicateRowsMat k Hmaj) (replicateRowsMat k Ymaj)
            Hrare Yrare =
          balancedTwoSubdomainRhs Hmaj Ymaj Hrare Yrare := by
      unfold balancedTwoSubdomainRhs
      rw [w6ReplicateRows_scaled_mul Hmaj Ymaj hk]
    refine ⟨hG, hR, ?_⟩
    rw [hG, hR]
  · intro nMaj nRare k delta lam hnMaj hnRare hk2 hdelta hlam
    dsimp
    have hnMaj_pos : (0 : ℝ) < (nMaj : ℝ) :=
      Nat.cast_pos.mpr (lt_of_lt_of_le Nat.zero_lt_one hnMaj)
    have hnRare_pos : (0 : ℝ) < (nRare : ℝ) :=
      Nat.cast_pos.mpr (lt_of_lt_of_le Nat.zero_lt_one hnRare)
    have hk2_real : (2 : ℝ) ≤ (k : ℝ) := Nat.ofNat_le_cast.mpr hk2
    have hnMaj_ne : (nMaj : ℝ) ≠ 0 := ne_of_gt hnMaj_pos
    have hnRare_ne : (nRare : ℝ) ≠ 0 := ne_of_gt hnRare_pos
    have hDunw_pos : 0 < (nMaj : ℝ) + (nRare : ℝ) + lam := by linarith
    have hDunw_ne : (nMaj : ℝ) + (nRare : ℝ) + lam ≠ 0 := ne_of_gt hDunw_pos
    have hDbal_pos : 0 < 2 + lam := by linarith
    have hDbal_ne : 2 + lam ≠ 0 := ne_of_gt hDbal_pos
    have hkMaj_pos : 0 < ((k * nMaj : ℕ) : ℝ) := by
      rw [Nat.cast_mul]
      exact mul_pos (by linarith) hnMaj_pos
    have hDrep_pos : 0 < ((k * nMaj : ℕ) : ℝ) + (nRare : ℝ) + lam := by linarith
    have hDrep_ne : ((k * nMaj : ℕ) : ℝ) + (nRare : ℝ) + lam ≠ 0 := ne_of_gt hDrep_pos
    set thetaUnw := unweightedShared1DRidgeSol nMaj nRare 0 delta lam
    set thetaUnwRep := unweightedShared1DRidgeSol (k * nMaj) nRare 0 delta lam
    set thetaBal := balancedShared1DRidgeSol 0 delta lam
    have h_opt : ∀ theta : ℝ,
        twoSubdomain1DObj 1 1 nMaj nRare 0 delta lam thetaUnw ≤
          twoSubdomain1DObj 1 1 nMaj nRare 0 delta lam theta ∧
        twoSubdomain1DObj (1 / (nMaj : ℝ)) (1 / (nRare : ℝ)) nMaj nRare 0 delta lam
            thetaBal ≤
          twoSubdomain1DObj (1 / (nMaj : ℝ)) (1 / (nRare : ℝ)) nMaj nRare 0 delta lam
            theta := by
      intro theta
      constructor
      · have hdiff1 :
            twoSubdomain1DObj 1 1 nMaj nRare 0 delta lam theta -
              twoSubdomain1DObj 1 1 nMaj nRare 0 delta lam thetaUnw =
            ((nMaj : ℝ) + (nRare : ℝ) + lam) * (theta - thetaUnw) ^ 2 := by
          dsimp [thetaUnw]
          unfold twoSubdomain1DObj unweightedShared1DRidgeSol
          field_simp [hDunw_ne]
          ring
        have hnn1 : 0 ≤ ((nMaj : ℝ) + (nRare : ℝ) + lam) * (theta - thetaUnw) ^ 2 :=
          mul_nonneg (le_of_lt hDunw_pos) (sq_nonneg _)
        linarith
      · have hdiff2 :
            twoSubdomain1DObj (1 / (nMaj : ℝ)) (1 / (nRare : ℝ)) nMaj nRare 0 delta lam theta -
              twoSubdomain1DObj (1 / (nMaj : ℝ)) (1 / (nRare : ℝ)) nMaj nRare 0 delta lam
                thetaBal =
            (2 + lam) * (theta - thetaBal) ^ 2 := by
          dsimp [thetaBal]
          unfold twoSubdomain1DObj balancedShared1DRidgeSol
          field_simp [hnMaj_ne, hnRare_ne, hDbal_ne]
          ring
        have hnn2 : 0 ≤ (2 + lam) * (theta - thetaBal) ^ 2 :=
          mul_nonneg (le_of_lt hDbal_pos) (sq_nonneg _)
        linarith
    have h_err_bal : (thetaBal - delta) ^ 2 = ((1 + lam) / (2 + lam)) ^ 2 * delta ^ 2 := by
      dsimp [thetaBal]
      unfold balancedShared1DRidgeSol
      field_simp [hDbal_ne]
      ring
    have h_err_unw :
        (thetaUnw - delta) ^ 2 =
          (((nMaj : ℝ) + lam) / ((nMaj : ℝ) + (nRare : ℝ) + lam)) ^ 2 * delta ^ 2 := by
      dsimp [thetaUnw]
      unfold unweightedShared1DRidgeSol
      field_simp [hDunw_ne]
      ring
    have h_err_rep :
        (thetaUnwRep - delta) ^ 2 =
          ((((k * nMaj : ℕ) : ℝ) + lam) /
            (((k * nMaj : ℕ) : ℝ) + (nRare : ℝ) + lam)) ^ 2 * delta ^ 2 := by
      dsimp [thetaUnwRep]
      unfold unweightedShared1DRidgeSol
      field_simp [hDrep_ne]
      ring
    have hf_bal_pos : 0 < (1 + lam) / (2 + lam) := div_pos (by linarith) hDbal_pos
    have hf_unw_pos : 0 < ((nMaj : ℝ) + lam) / ((nMaj : ℝ) + (nRare : ℝ) + lam) :=
      div_pos (by linarith) hDunw_pos
    have hf_rep_pos :
        0 < (((k * nMaj : ℕ) : ℝ) + lam) /
          (((k * nMaj : ℕ) : ℝ) + (nRare : ℝ) + lam) :=
      div_pos (by linarith) hDrep_pos
    have h_rep_worse : (thetaUnw - delta) ^ 2 < (thetaUnwRep - delta) ^ 2 := by
      rw [h_err_unw, h_err_rep, w6SqMulDeltaLtIff hf_unw_pos hf_rep_pos hdelta,
        div_lt_div_iff₀ hDunw_pos hDrep_pos]
      rw [Nat.cast_mul]
      have hkm1 : 0 < ((k : ℝ) - 1) * ((nMaj : ℝ) * (nRare : ℝ)) :=
        mul_pos (by linarith) (mul_pos hnMaj_pos hnRare_pos)
      nlinarith
    have h_iff :
        ((thetaBal - delta) ^ 2 < (thetaUnw - delta) ^ 2) ↔
          (1 + lam) * (nRare : ℝ) < (nMaj : ℝ) + lam := by
      rw [h_err_bal, h_err_unw, w6SqMulDeltaLtIff hf_bal_pos hf_unw_pos hdelta,
        div_lt_div_iff₀ hDbal_pos hDunw_pos]
      have hpoly :
          ((nMaj : ℝ) + lam) * (2 + lam) -
            (1 + lam) * ((nMaj : ℝ) + (nRare : ℝ) + lam) =
          ((nMaj : ℝ) + lam) - (1 + lam) * (nRare : ℝ) := by
        ring
      constructor <;> intro h <;> linarith
    exact ⟨h_opt, h_err_bal, h_err_unw, h_rep_worse, h_iff⟩
  · unfold balancedShared1DRidgeSol unweightedShared1DRidgeSol
    norm_num

private lemma w6FiniteTV_self {α : Type} [Fintype α] (p : α → ℝ) :
    finiteTV p p = 0 := by
  simp [finiteTV]

private lemma w6FiniteTV_nonneg {α : Type} [Fintype α] (p q : α → ℝ) :
    0 ≤ finiteTV p q := by
  unfold finiteTV
  have hs : 0 ≤ ∑ x : α, |p x - q x| :=
    Finset.sum_nonneg (fun _ _ => abs_nonneg _)
  linarith

private lemma w6FiniteTV_symm {α : Type} [Fintype α] (p q : α → ℝ) :
    finiteTV p q = finiteTV q p := by
  unfold finiteTV
  congr 1
  refine Finset.sum_congr rfl (fun x _ => abs_sub_comm (p x) (q x))

private lemma w6FiniteTV_triangle {α : Type} [Fintype α] (p q r : α → ℝ) :
    finiteTV p r ≤ finiteTV p q + finiteTV q r := by
  unfold finiteTV
  have hs : (∑ x : α, |p x - r x|) ≤
      (∑ x : α, |p x - q x|) + (∑ x : α, |q x - r x|) := by
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_le_sum (fun x _ => abs_sub_le (p x) (q x) (r x))
  linarith

private lemma w6SubdomainMeanTV_triangle {N K : ℕ}
    (w : Fin N → ℝ) (S : Finset (Fin N)) (p q r : Fin N → Fin K → ℝ)
    (hw : ∀ i : Fin N, 0 ≤ w i) (hm : 0 < weightedMass w S) :
    subdomainMeanTV w S p r ≤ subdomainMeanTV w S p q + subdomainMeanTV w S q r := by
  unfold subdomainMeanTV
  rw [← add_div]
  refine div_le_div_of_nonneg_right ?_ (le_of_lt hm)
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_le_sum (fun i _ => ?_)
  rw [← mul_add]
  exact mul_le_mul_of_nonneg_left (w6FiniteTV_triangle (p i) (q i) (r i)) (hw i)

theorem upstream_surface_corruption_propagation_and_source_anchored_masking_gain :
    UpstreamSurfaceCorruptionPropagationAndSourceAnchoredMaskingGainStmt := by
  refine ⟨?_, ?_, ?_⟩
  · intro N K w Dprot pSrc pTilde q hw hw_sum hprot_pos
    dsimp
    set alphaProt := weightedMass w Dprot
    set alphaEdit := weightedMass w (Finset.univ \ Dprot)
    have h_edit_nn : 0 ≤ alphaEdit :=
      Finset.sum_nonneg (fun i _ => hw i)
    have h_prot_nn : 0 ≤ alphaProt := le_of_lt hprot_pos
    have h_part_sum : alphaEdit + alphaProt = 1 := by
      dsimp [alphaEdit, alphaProt, weightedMass]
      rw [Finset.sum_sdiff (Finset.subset_univ Dprot)]
      exact hw_sum
    have h_pt : ∀ i ∈ Dprot,
        finiteTV (pTilde i) (pSrc i) - finiteTV (q i) (pTilde i) ≤
          finiteTV (q i) (pSrc i) := by
      intro i _hi
      have htr := w6FiniteTV_triangle (pTilde i) (q i) (pSrc i)
      rw [w6FiniteTV_symm (pTilde i) (q i)] at htr
      linarith
    have h_mean_lo :
        subdomainMeanTV w Dprot pTilde pSrc - subdomainMeanTV w Dprot q pTilde ≤
          subdomainMeanTV w Dprot q pSrc := by
      have htr := w6SubdomainMeanTV_triangle w Dprot pTilde q pSrc hw hprot_pos
      have hsym : subdomainMeanTV w Dprot pTilde q = subdomainMeanTV w Dprot q pTilde := by
        unfold subdomainMeanTV
        congr 1
        refine Finset.sum_congr rfl (fun i _ => by rw [w6FiniteTV_symm])
      rw [hsym] at htr
      linarith
    have h_mean_hi :
        subdomainMeanTV w Dprot q pSrc ≤
          subdomainMeanTV w Dprot q pTilde + subdomainMeanTV w Dprot pTilde pSrc :=
      w6SubdomainMeanTV_triangle w Dprot q pTilde pSrc hw hprot_pos
    refine ⟨h_edit_nn, h_prot_nn, h_part_sum, h_pt, h_mean_lo, ?_⟩
    intro hzero
    linarith
  · intro N K w Dprot pSrc pStar pTilde hw _hw_sum hStarProt hprot_pos
    dsimp
    set alphaProt := weightedMass w Dprot
    set pAnc := sourceAnchoredSurface Dprot pSrc pTilde
    have hprot_ne : alphaProt ≠ 0 := ne_of_gt hprot_pos
    have h_anc_prot0 : subdomainMeanTV w Dprot pAnc pSrc = 0 := by
      unfold subdomainMeanTV
      have hs0 : (∑ i ∈ Dprot, w i * finiteTV (pAnc i) (pSrc i)) = 0 := by
        refine Finset.sum_eq_zero (fun i hi => ?_)
        have hp : pAnc i = pSrc i := if_pos hi
        rw [hp, w6FiniteTV_self, mul_zero]
      rw [hs0, zero_div]
    have h_dom_eq :
        domainWeightedTV w pAnc pStar =
          domainWeightedTV w pTilde pStar -
            alphaProt * subdomainMeanTV w Dprot pTilde pSrc := by
      unfold domainWeightedTV
      rw [← Finset.sum_sdiff (Finset.subset_univ Dprot),
        ← Finset.sum_sdiff (Finset.subset_univ Dprot)]
      have h_edit_eq :
          (∑ i ∈ Finset.univ \ Dprot, w i * finiteTV (pAnc i) (pStar i)) =
            ∑ i ∈ Finset.univ \ Dprot, w i * finiteTV (pTilde i) (pStar i) := by
        refine Finset.sum_congr rfl (fun i hi => ?_)
        have hnot : i ∉ Dprot := (Finset.mem_sdiff.mp hi).2
        have hp : pAnc i = pTilde i := if_neg hnot
        rw [hp]
      have h_prot_anc0 :
          (∑ i ∈ Dprot, w i * finiteTV (pAnc i) (pStar i)) = 0 := by
        refine Finset.sum_eq_zero (fun i hi => ?_)
        have hp1 : pAnc i = pSrc i := if_pos hi
        have hp2 : pStar i = pSrc i := hStarProt i hi
        rw [hp1, hp2, w6FiniteTV_self, mul_zero]
      have h_prot_tilde :
          (∑ i ∈ Dprot, w i * finiteTV (pTilde i) (pStar i)) =
            alphaProt * subdomainMeanTV w Dprot pTilde pSrc := by
        unfold subdomainMeanTV
        change (∑ i ∈ Dprot, w i * finiteTV (pTilde i) (pStar i)) =
          alphaProt * ((∑ i ∈ Dprot, w i * finiteTV (pTilde i) (pSrc i)) / alphaProt)
        rw [mul_div_cancel₀ _ hprot_ne]
        refine Finset.sum_congr rfl (fun i hi => ?_)
        rw [hStarProt i hi]
      rw [h_edit_eq, h_prot_anc0, h_prot_tilde]
      ring
    have h_mean_nn : 0 ≤ subdomainMeanTV w Dprot pTilde pSrc := by
      unfold subdomainMeanTV
      refine div_nonneg ?_ (le_of_lt hprot_pos)
      exact Finset.sum_nonneg (fun i _ => mul_nonneg (hw i) (w6FiniteTV_nonneg _ _))
    refine ⟨h_anc_prot0, h_dom_eq, ?_, ?_⟩
    · have hprod_nn : 0 ≤ alphaProt * subdomainMeanTV w Dprot pTilde pSrc :=
        mul_nonneg (le_of_lt hprot_pos) h_mean_nn
      linarith
    · intro hmean_pos
      have hprod_pos : 0 < alphaProt * subdomainMeanTV w Dprot pTilde pSrc :=
        mul_pos hprot_pos hmean_pos
      linarith
  · let wObs : Fin 2 → ℝ := ![(11 : ℝ) / 12, (1 : ℝ) / 12]
    let DprotObs : Finset (Fin 2) := {1}
    let pSrcObs : Fin 2 → Fin 2 → ℝ := fun _ => ![1, 0]
    let pStarObs : Fin 2 → Fin 2 → ℝ := ![![(1 : ℝ) / 2, (1 : ℝ) / 2], ![1, 0]]
    let pTildeObs : Fin 2 → Fin 2 → ℝ :=
      ![![(268 : ℝ) / 500, (232 : ℝ) / 500], ![(1509 : ℝ) / 2000, (491 : ℝ) / 2000]]
    let pAncObs := sourceAnchoredSurface DprotObs pSrcObs pTildeObs
    have hw_nn : ∀ i : Fin 2, 0 ≤ wObs i := by
      intro i; fin_cases i <;> norm_num [wObs]
    have hw_sum : (∑ i : Fin 2, wObs i) = 1 := by
      rw [Fin.sum_univ_two]; norm_num [wObs]
    have hmass : weightedMass wObs DprotObs = (1 : ℝ) / 12 := by
      unfold weightedMass
      simp [DprotObs, wObs]
    have hmass_pos : 0 < weightedMass wObs DprotObs := by
      rw [hmass]; norm_num
    have htilde_prob :
        ∀ i : Fin 2, (∀ c : Fin 2, 0 ≤ pTildeObs i c) ∧ (∑ c : Fin 2, pTildeObs i c) = 1 := by
      intro i
      fin_cases i
      · constructor
        · intro c; fin_cases c <;> norm_num [pTildeObs]
        · rw [Fin.sum_univ_two]; norm_num [pTildeObs]
      · constructor
        · intro c; fin_cases c <;> norm_num [pTildeObs]
        · rw [Fin.sum_univ_two]; norm_num [pTildeObs]
    have htv_prot : subdomainMeanTV wObs DprotObs pTildeObs pSrcObs = (491 : ℝ) / 2000 := by
      unfold subdomainMeanTV finiteTV
      rw [hmass]
      simp only [DprotObs, Finset.sum_singleton, Fin.sum_univ_two, wObs, pTildeObs, pSrcObs,
        Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons]
      norm_num
    have htv_anc0 : subdomainMeanTV wObs DprotObs pAncObs pSrcObs = 0 := by
      unfold subdomainMeanTV finiteTV
      rw [hmass]
      simp [DprotObs, pAncObs, sourceAnchoredSurface, pSrcObs, Fin.sum_univ_two]
    have hdom_gain :
        domainWeightedTV wObs pTildeObs pStarObs -
          domainWeightedTV wObs pAncObs pStarObs = (491 : ℝ) / 24000 := by
      unfold domainWeightedTV finiteTV
      simp_rw [Fin.sum_univ_two]
      have h0 : (0 : Fin 2) ∉ DprotObs := by decide
      have h1 : (1 : Fin 2) ∈ DprotObs := by decide
      have hp0 : pAncObs 0 = pTildeObs 0 := if_neg h0
      have hp1 : pAncObs 1 = pSrcObs 1 := if_pos h1
      rw [hp0, hp1]
      simp only [wObs, pTildeObs, pStarObs, pSrcObs,
        Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons]
      norm_num
      repeat rw [abs_of_nonneg (by norm_num)]
      norm_num
    refine ⟨hw_nn, hw_sum, hmass, htilde_prob, htv_prot, htv_anc0, hdom_gain, ?_⟩
    intro qObs hq_le
    have htr := w6SubdomainMeanTV_triangle wObs DprotObs pTildeObs qObs pSrcObs hw_nn hmass_pos
    have hsym :
        subdomainMeanTV wObs DprotObs pTildeObs qObs =
          subdomainMeanTV wObs DprotObs qObs pTildeObs := by
      unfold subdomainMeanTV
      congr 1
      refine Finset.sum_congr rfl (fun i _ => by rw [w6FiniteTV_symm])
    rw [hsym, htv_prot] at htr
    dsimp [wObs, DprotObs, pTildeObs, pSrcObs] at htr
    linarith

private lemma w6RealVecDot_comm {d : ℕ} (u v : Fin d → ℝ) :
    realVecDot u v = realVecDot v u := by
  unfold realVecDot
  refine Finset.sum_congr rfl (fun k _ => mul_comm _ _)

private lemma w6RealVecNormSq_eq_dot {d : ℕ} (u : Fin d → ℝ) :
    realVecNormSq u = realVecDot u u := by
  unfold realVecNormSq realVecDot
  refine Finset.sum_congr rfl (fun k _ => sq (u k))

private lemma w6RealVecNormSq_sub {d : ℕ} (x y : Fin d → ℝ) :
    realVecNormSq (fun k => x k - y k) =
      realVecNormSq x - 2 * realVecDot x y + realVecNormSq y := by
  unfold realVecNormSq realVecDot
  have h1 :
      (∑ k : Fin d, (x k - y k) ^ 2) =
        ∑ k : Fin d, ((x k) ^ 2 - 2 * (x k * y k) + (y k) ^ 2) :=
    Finset.sum_congr rfl (fun _ _ => by ring)
  rw [h1, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]

private lemma w6RealVecDot_wStar {d : ℕ} (u v z : Fin d → ℝ) (delta : ℝ) :
    realVecDot z (alphaEditTwoVecMinNorm u v delta) =
      (delta / (1 - (realVecDot u v) ^ 2)) *
        (realVecDot z u - realVecDot u v * realVecDot z v) := by
  unfold alphaEditTwoVecMinNorm
  dsimp
  set c := realVecDot u v
  unfold realVecDot
  calc
    (∑ k : Fin d, z k * ((delta / (1 - c ^ 2)) * (u k - c * v k)))
        = ∑ k : Fin d,
            ((delta / (1 - c ^ 2)) * (z k * u k) -
              ((delta / (1 - c ^ 2)) * c) * (z k * v k)) :=
          Finset.sum_congr rfl (fun _ _ => by ring)
    _ = (delta / (1 - c ^ 2)) * (∑ k : Fin d, z k * u k) -
          ((delta / (1 - c ^ 2)) * c) * (∑ k : Fin d, z k * v k) := by
          rw [Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
    _ = (delta / (1 - c ^ 2)) *
          ((∑ k : Fin d, z k * u k) - c * (∑ k : Fin d, z k * v k)) := by ring

private lemma w6AlphaEditMinNormProps {d : ℕ} (u v : Fin d → ℝ) (delta : ℝ)
    (hu : realVecNormSq u = 1) (hv : realVecNormSq v = 1)
    (hc : |realVecDot u v| < 1) :
    let c := realVecDot u v
    let wStar := alphaEditTwoVecMinNorm u v delta
    0 < 1 - c ^ 2 ∧
    realVecDot wStar v = 0 ∧
    realVecDot wStar u = delta ∧
    realVecNormSq wStar = delta ^ 2 / (1 - c ^ 2) := by
  dsimp
  set c := realVecDot u v
  set wStar := alphaEditTwoVecMinNorm u v delta
  rcases abs_lt.mp hc with ⟨hc_lo, hc_hi⟩
  have hden_pos : 0 < 1 - c ^ 2 := by nlinarith
  have hden_ne : 1 - c ^ 2 ≠ 0 := ne_of_gt hden_pos
  have huu : realVecDot u u = 1 := by rw [← w6RealVecNormSq_eq_dot, hu]
  have hvv : realVecDot v v = 1 := by rw [← w6RealVecNormSq_eq_dot, hv]
  have hwv : realVecDot wStar v = 0 := by
    rw [w6RealVecDot_comm, w6RealVecDot_wStar, hvv, w6RealVecDot_comm v u]
    change (delta / (1 - c ^ 2)) * (c - c * 1) = 0
    ring
  have hwu : realVecDot wStar u = delta := by
    rw [w6RealVecDot_comm, w6RealVecDot_wStar, huu]
    change (delta / (1 - c ^ 2)) * (1 - c * c) = delta
    have hcc : 1 - c * c = 1 - c ^ 2 := by ring
    rw [hcc]
    exact div_mul_cancel₀ delta hden_ne
  have hwnorm : realVecNormSq wStar = delta ^ 2 / (1 - c ^ 2) := by
    rw [w6RealVecNormSq_eq_dot]
    dsimp [wStar]
    rw [w6RealVecDot_wStar]
    change (delta / (1 - c ^ 2)) * (realVecDot wStar u - c * realVecDot wStar v) =
      delta ^ 2 / (1 - c ^ 2)
    rw [hwu, hwv]
    ring
  exact ⟨hden_pos, hwv, hwu, hwnorm⟩

theorem pre_edit_mri_subspace_cosine_min_norm_blowup_bound :
    PreEditMRISubspaceCosineMinNormBlowupBoundStmt := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro d u v w delta hu hv hc hwv hwu
    set c := realVecDot u v
    set wStar := alphaEditTwoVecMinNorm u v delta
    obtain ⟨_hden_pos, _hws_v, _hws_u, hws_norm⟩ := w6AlphaEditMinNormProps u v delta hu hv hc
    have hdot_wws : realVecDot w wStar = delta ^ 2 / (1 - c ^ 2) := by
      dsimp [wStar]
      rw [w6RealVecDot_wStar, hwu, hwv]
      change (delta / (1 - c ^ 2)) * (delta - c * 0) = delta ^ 2 / (1 - c ^ 2)
      ring
    have hpyth :
        realVecNormSq (fun k => w k - wStar k) =
          realVecNormSq w - delta ^ 2 / (1 - c ^ 2) := by
      rw [w6RealVecNormSq_sub, hdot_wws, hws_norm]
      ring
    have hnn : 0 ≤ realVecNormSq (fun k => w k - wStar k) :=
      Finset.sum_nonneg (fun _ _ => sq_nonneg _)
    linarith
  · intro d u v delta hu hv hc
    dsimp
    set c := realVecDot u v
    set wStar := alphaEditTwoVecMinNorm u v delta
    obtain ⟨hden_pos, hws_v, hws_u, hws_norm⟩ := w6AlphaEditMinNormProps u v delta hu hv hc
    refine ⟨hden_pos, hws_v, hws_u, hws_norm, ?_⟩
    intro w
    constructor
    · rintro ⟨hwv, hwu, hwnorm⟩
      have hdot_wws : realVecDot w wStar = delta ^ 2 / (1 - c ^ 2) := by
        dsimp [wStar]
        rw [w6RealVecDot_wStar, hwu, hwv]
        change (delta / (1 - c ^ 2)) * (delta - c * 0) = delta ^ 2 / (1 - c ^ 2)
        ring
      have hdiff0 : realVecNormSq (fun k => w k - wStar k) = 0 := by
        rw [w6RealVecNormSq_sub, hwnorm, hdot_wws, hws_norm]
        ring
      funext k
      have hk0 := (Finset.sum_eq_zero_iff_of_nonneg
        (fun j _ => sq_nonneg (w j - wStar j))).mp hdiff0 k (Finset.mem_univ k)
      linarith [sq_eq_zero_iff.mp hk0]
    · rintro rfl
      exact ⟨hws_v, hws_u, hws_norm⟩
  · intro c delta hc
    dsimp
    let u2 : Fin 2 → ℝ := ![1, 0]
    let v2 : Fin 2 → ℝ := ![c, Real.sqrt (1 - c ^ 2)]
    rcases abs_lt.mp hc with ⟨hc_lo, hc_hi⟩
    have h1mc_nn : 0 ≤ 1 - c ^ 2 := by nlinarith
    have hu2 : realVecNormSq u2 = 1 := by
      unfold realVecNormSq
      rw [Fin.sum_univ_two]
      norm_num [u2]
    have hv2 : realVecNormSq v2 = 1 := by
      unfold realVecNormSq
      rw [Fin.sum_univ_two]
      simp only [v2, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons,
        Real.sq_sqrt h1mc_nn]
      ring
    have hdot2 : realVecDot u2 v2 = c := by
      unfold realVecDot
      rw [Fin.sum_univ_two]
      simp [u2, v2]
    have hc2 : |realVecDot u2 v2| < 1 := by
      rw [hdot2]; exact hc
    obtain ⟨_, _, _, hws_norm⟩ := w6AlphaEditMinNormProps u2 v2 delta hu2 hv2 hc2
    rw [hdot2] at hws_norm
    exact ⟨hu2, hv2, hdot2, hws_norm⟩
  · intro M delta hM hdelta
    have hd2_pos : 0 < delta ^ 2 := sq_pos_of_ne_zero hdelta
    let s : ℝ := min ((1 : ℝ) / 2) (delta ^ 2 / (2 * M))
    have hs_pos : 0 < s := lt_min (by norm_num) (div_pos hd2_pos (by linarith))
    have hs_le_half : s ≤ (1 : ℝ) / 2 := min_le_left _ _
    have hs_le_bound : s ≤ delta ^ 2 / (2 * M) := min_le_right _ _
    have h1ms_pos : 0 < 1 - s := by linarith
    let u : Fin 2 → ℝ := ![1, 0]
    let v : Fin 2 → ℝ := ![Real.sqrt (1 - s), Real.sqrt s]
    have hu : realVecNormSq u = 1 := by
      unfold realVecNormSq
      rw [Fin.sum_univ_two]
      norm_num [u]
    have hv : realVecNormSq v = 1 := by
      unfold realVecNormSq
      rw [Fin.sum_univ_two]
      simp only [v, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons,
        Real.sq_sqrt (le_of_lt h1ms_pos), Real.sq_sqrt (le_of_lt hs_pos)]
      ring
    have hdot : realVecDot u v = Real.sqrt (1 - s) := by
      unfold realVecDot
      rw [Fin.sum_univ_two]
      simp [u, v]
    have hsqrt_lt1 : Real.sqrt (1 - s) < 1 := by
      by_contra hnot
      have hge1 : 1 ≤ Real.sqrt (1 - s) := le_of_not_lt hnot
      have hsq_ge1 : 1 ≤ (Real.sqrt (1 - s)) ^ 2 := by nlinarith
      rw [Real.sq_sqrt (le_of_lt h1ms_pos)] at hsq_ge1
      linarith
    have habs_lt1 : |realVecDot u v| < 1 := by
      rw [hdot, abs_of_nonneg (Real.sqrt_nonneg _)]
      exact hsqrt_lt1
    refine ⟨u, v, hu, hv, habs_lt1, ?_⟩
    intro w hwv hwu
    obtain ⟨_hden_pos, _hws_v, _hws_u, hws_norm⟩ :=
      w6AlphaEditMinNormProps u v delta hu hv habs_lt1
    set wStar := alphaEditTwoVecMinNorm u v delta
    have hden_eq : 1 - (realVecDot u v) ^ 2 = s := by
      rw [hdot, Real.sq_sqrt (le_of_lt h1ms_pos)]
      ring
    have hdot_wws : realVecDot w wStar = delta ^ 2 / s := by
      dsimp [wStar]
      rw [w6RealVecDot_wStar, hden_eq, hwu, hwv]
      ring
    have hws_norm_s : realVecNormSq wStar = delta ^ 2 / s := by
      rw [hden_eq] at hws_norm
      exact hws_norm
    have hlb : delta ^ 2 / s ≤ realVecNormSq w := by
      have hpyth : realVecNormSq (fun k => w k - wStar k) = realVecNormSq w - delta ^ 2 / s := by
        rw [w6RealVecNormSq_sub, hdot_wws, hws_norm_s]
        ring
      have hnn : 0 ≤ realVecNormSq (fun k => w k - wStar k) :=
        Finset.sum_nonneg (fun _ _ => sq_nonneg _)
      linarith
    have hM_lt : M < delta ^ 2 / s := by
      rw [lt_div_iff₀ hs_pos]
      have h2M_pos : 0 < 2 * M := by linarith
      have h1 : s * (2 * M) ≤ delta ^ 2 := (le_div_iff₀ h2M_pos).mp hs_le_bound
      nlinarith
    exact lt_of_lt_of_le hM_lt hlb
  · intro d u v delta hu hv habs1 hdelta w hwv hwu
    set c := realVecDot u v
    have hc_sq : c ^ 2 = 1 := by
      rw [← sq_abs, habs1, one_pow]
    have hdiff0 : realVecNormSq (fun k => u k - c * v k) = 0 := by
      unfold realVecNormSq
      have ht :
          (∑ k : Fin d, (u k - c * v k) ^ 2) =
            (∑ k : Fin d, (u k) ^ 2) - 2 * c * (∑ k : Fin d, u k * v k) +
              c ^ 2 * (∑ k : Fin d, (v k) ^ 2) := by
        have h1 : ∀ k : Fin d,
            (u k - c * v k) ^ 2 = (u k) ^ 2 - (2 * c) * (u k * v k) + c ^ 2 * (v k) ^ 2 :=
          fun _ => by ring
        simp_rw [h1]
        rw [Finset.sum_add_distrib, Finset.sum_sub_distrib,
          ← Finset.mul_sum, ← Finset.mul_sum]
      rw [ht]
      change realVecNormSq u - 2 * c * c + c ^ 2 * realVecNormSq v = 0
      rw [hu, hv]
      nlinarith
    have hu_eq : ∀ k : Fin d, u k = c * v k := by
      intro k
      have hk0 := (Finset.sum_eq_zero_iff_of_nonneg
        (fun j _ => sq_nonneg (u j - c * v j))).mp hdiff0 k (Finset.mem_univ k)
      linarith [sq_eq_zero_iff.mp hk0]
    have hwu0 : realVecDot w u = 0 := by
      unfold realVecDot
      simp_rw [hu_eq]
      have ht : (∑ k : Fin d, w k * (c * v k)) = c * ∑ k : Fin d, w k * v k := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl (fun _ _ => by ring)
      rw [ht]
      unfold realVecDot at hwv
      rw [hwv, mul_zero]
    rw [hwu0] at hwu
    exact hdelta hwu.symm

theorem two_layer_blockwise_linearized_feature_span_expansion :
    TwoLayerBlockwiseLinearizedFeatureSpanExpansionStmt := by
  constructor
  · intro m dff d c Y0 Z W1 dW1 W2 dW2
    dsimp
    set H := Z * W1
    have h_mat_exp :
        (W1 + dW1) * (W2 + dW2) - W1 * W2 =
          W1 * dW2 + dW1 * W2 + dW1 * dW2 := by
      simp only [Matrix.add_mul, Matrix.mul_add]
      abel
    have h_out_exp :
        twoLayerBlockOut Y0 Z (W1 + dW1) (W2 + dW2) -
          twoLayerBlockOut Y0 Z W1 W2 =
        twoLayerLinearizedShift Z W1 dW1 W2 dW2 + (Z * dW1) * dW2 := by
      unfold twoLayerBlockOut twoLayerLinearizedShift
      simp only [Matrix.mul_add, Matrix.add_mul, Matrix.mul_assoc]
      abel
    have h_span_le : matrixRowSpan (H * dW2)ᵀ ≤ matrixRowSpan Hᵀ := by
      unfold matrixRowSpan
      rw [Submodule.span_le]
      rintro y ⟨j, rfl⟩
      have hy_decomp :
          (fun t : Fin m => (H * dW2)ᵀ j t) =
            ∑ k : Fin d, dW2 k j • (fun t : Fin m => Hᵀ k t) := by
        funext t
        simp [Matrix.transpose_apply, Matrix.mul_apply, Finset.sum_apply, mul_comm]
      dsimp only
      rw [hy_decomp]
      refine Submodule.sum_mem _ (fun k _ => ?_)
      exact Submodule.smul_mem _ (dW2 k j) (Submodule.subset_span ⟨k, rfl⟩)
    have h_rank_le : Module.finrank ℝ (matrixRowSpan (H * dW2)ᵀ) ≤ d := by
      let L : (Fin d → ℝ) →ₗ[ℝ] (Fin m → ℝ) :=
        { toFun := fun v t => ∑ k : Fin d, v k * Hᵀ k t
          map_add' := fun u v => by
            funext t
            simp only [Pi.add_apply, add_mul, Finset.sum_add_distrib]
          map_smul' := fun a v => by
            funext t
            simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply, Finset.mul_sum,
              mul_assoc] }
      have hH_sub : matrixRowSpan Hᵀ ≤ LinearMap.range L := by
        unfold matrixRowSpan
        rw [Submodule.span_le]
        rintro y ⟨k, rfl⟩
        refine ⟨fun l => if l = k then 1 else 0, ?_⟩
        funext t
        simp [L]
      have h1 : Module.finrank ℝ (matrixRowSpan (H * dW2)ᵀ) ≤
          Module.finrank ℝ (LinearMap.range L) :=
        Submodule.finrank_mono (le_trans h_span_le hH_sub)
      have h2 : Module.finrank ℝ (LinearMap.range L) ≤
          Module.finrank ℝ (Fin d → ℝ) :=
        LinearMap.finrank_range_le L
      rw [Module.finrank_pi (R := ℝ), Fintype.card_fin] at h2
      exact le_trans h1 h2
    exact ⟨h_mat_exp, h_out_exp, rfl, h_span_le, h_rank_le⟩
  · let Z4 : Matrix (Fin 4) (Fin 4) ℝ := 1
    let W1Base : Matrix (Fin 4) (Fin 2) ℝ :=
      ![![1, 0], ![0, 1], ![0, 0], ![0, 0]]
    let W2Base : Matrix (Fin 2) (Fin 2) ℝ :=
      ![![1, 0], ![0, 0]]
    let H4 := Z4 * W1Base
    let dYStar : Matrix (Fin 4) (Fin 2) ℝ :=
      ![![0, 0], ![0, 1], ![1, 0], ![0, 1]]
    let dW1Joint : Matrix (Fin 4) (Fin 2) ℝ :=
      ![![0, 0], ![0, 0], ![1, 0], ![0, 1]]
    let dW2Joint : Matrix (Fin 2) (Fin 2) ℝ :=
      ![![0, 0], ![0, 1]]
    have hH4_eq : H4 = W1Base := Matrix.one_mul W1Base
    have h_rank_H4 : Module.finrank ℝ (matrixRowSpan H4ᵀ) = 2 := by
      rw [hH4_eq]
      let Smap : (Fin 2 → ℝ) →ₗ[ℝ] (Fin 4 → ℝ) :=
        { toFun := fun c t => ∑ k : Fin 2, c k * W1Baseᵀ k t
          map_add' := fun u v => by
            funext t
            simp only [Pi.add_apply, add_mul, Finset.sum_add_distrib]
          map_smul' := fun a v => by
            funext t
            simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply, Finset.mul_sum,
              mul_assoc] }
      have hrange_eq : matrixRowSpan W1Baseᵀ = LinearMap.range Smap := by
        apply le_antisymm
        · unfold matrixRowSpan
          rw [Submodule.span_le]
          rintro y ⟨k, rfl⟩
          refine ⟨fun l => if l = k then 1 else 0, ?_⟩
          funext t
          fin_cases k <;> simp [Smap]
        · rintro y ⟨c, rfl⟩
          have hy : Smap c = ∑ k : Fin 2, c k • (fun t : Fin 4 => W1Baseᵀ k t) := by
            funext t
            simp [Smap, Finset.sum_apply]
          rw [hy]
          refine Submodule.sum_mem _ (fun k _ => ?_)
          exact Submodule.smul_mem _ (c k) (Submodule.subset_span ⟨k, rfl⟩)
      have hker_bot : LinearMap.ker Smap = ⊥ := by
        rw [Submodule.eq_bot_iff]
        intro c hc
        rw [LinearMap.mem_ker] at hc
        have h0 := congr_fun hc 0
        have h1 := congr_fun hc 1
        simp [Smap, W1Base, Fin.sum_univ_two] at h0 h1
        funext k
        fin_cases k
        · exact h0
        · exact h1
      rw [hrange_eq]
      have hrn := LinearMap.finrank_range_add_finrank_ker Smap
      rw [hker_bot, finrank_bot, add_zero, Module.finrank_pi (R := ℝ),
        Fintype.card_fin] at hrn
      exact hrn
    have h_head_lb : ∀ dW2 : Matrix (Fin 2) (Fin 2) ℝ,
        2 ≤ frobInner (H4 * dW2 - dYStar) (H4 * dW2 - dYStar) := by
      intro dW2
      rw [hH4_eq]
      set R := W1Base * dW2 - dYStar
      have hr20 : R 2 0 = -1 := by
        simp [R, W1Base, dYStar, Matrix.mul_apply, Fin.sum_univ_two]
      have hr31 : R 3 1 = -1 := by
        simp [R, W1Base, dYStar, Matrix.mul_apply, Fin.sum_univ_two]
      unfold frobInner
      rw [Fin.sum_univ_four]
      simp only [Fin.sum_univ_two]
      have h00 := mul_self_nonneg (R 0 0)
      have h01 := mul_self_nonneg (R 0 1)
      have h10 := mul_self_nonneg (R 1 0)
      have h11 := mul_self_nonneg (R 1 1)
      have h21 := mul_self_nonneg (R 2 1)
      have h30 := mul_self_nonneg (R 3 0)
      change 2 ≤
        (R 0 0 * R 0 0 + R 0 1 * R 0 1) +
        (R 1 0 * R 1 0 + R 1 1 * R 1 1) +
        (R 2 0 * R 2 0 + R 2 1 * R 2 1) +
        (R 3 0 * R 3 0 + R 3 1 * R 3 1)
      rw [hr20, hr31]
      linarith
    have h_head_att :
        frobInner (H4 * dW2Joint - dYStar) (H4 * dW2Joint - dYStar) = 2 := by
      rw [hH4_eq]
      unfold frobInner
      rw [Fin.sum_univ_four]
      simp [Fin.sum_univ_two, W1Base, dW2Joint, dYStar, Matrix.mul_apply]
      norm_num
    have h_int_lb : ∀ dW1 : Matrix (Fin 4) (Fin 2) ℝ,
        2 ≤ frobInner ((Z4 * dW1) * W2Base - dYStar) ((Z4 * dW1) * W2Base - dYStar) := by
      intro dW1
      have hZ : Z4 * dW1 = dW1 := Matrix.one_mul dW1
      rw [hZ]
      set R := dW1 * W2Base - dYStar
      have hr11 : R 1 1 = -1 := by
        simp [R, W2Base, dYStar, Matrix.mul_apply, Fin.sum_univ_two]
      have hr31 : R 3 1 = -1 := by
        simp [R, W2Base, dYStar, Matrix.mul_apply, Fin.sum_univ_two]
      unfold frobInner
      rw [Fin.sum_univ_four]
      simp only [Fin.sum_univ_two]
      have h00 := mul_self_nonneg (R 0 0)
      have h01 := mul_self_nonneg (R 0 1)
      have h10 := mul_self_nonneg (R 1 0)
      have h20 := mul_self_nonneg (R 2 0)
      have h21 := mul_self_nonneg (R 2 1)
      have h30 := mul_self_nonneg (R 3 0)
      change 2 ≤
        (R 0 0 * R 0 0 + R 0 1 * R 0 1) +
        (R 1 0 * R 1 0 + R 1 1 * R 1 1) +
        (R 2 0 * R 2 0 + R 2 1 * R 2 1) +
        (R 3 0 * R 3 0 + R 3 1 * R 3 1)
      rw [hr11, hr31]
      linarith
    have h_joint_exact :
        (Z4 * (W1Base + dW1Joint)) * (W2Base + dW2Joint) - (Z4 * W1Base) * W2Base =
          dYStar := by
      change (1 * (W1Base + dW1Joint)) * (W2Base + dW2Joint) - (1 * W1Base) * W2Base = dYStar
      rw [Matrix.one_mul, Matrix.one_mul]
      ext i j
      fin_cases i <;> fin_cases j <;>
        simp [W1Base, dW1Joint, W2Base, dW2Joint, dYStar, Matrix.mul_apply, Fin.sum_univ_two]
    have h_joint_frob0 :
        frobInner
          (((Z4 * (W1Base + dW1Joint)) * (W2Base + dW2Joint) - (Z4 * W1Base) * W2Base) -
            dYStar)
          (((Z4 * (W1Base + dW1Joint)) * (W2Base + dW2Joint) - (Z4 * W1Base) * W2Base) -
            dYStar) = 0 := by
      rw [h_joint_exact, sub_self]
      unfold frobInner
      simp
    exact ⟨h_rank_H4, h_head_lb, h_head_att, h_int_lb, h_joint_exact, h_joint_frob0⟩

end Muat.Extensions

end
