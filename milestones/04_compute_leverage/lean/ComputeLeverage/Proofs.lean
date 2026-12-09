import ComputeLeverage.Spec
import Mathlib.Data.Fin.Tuple.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import ProbeTomography.Proofs

namespace Muat.ComputeLeverage

open scoped BigOperators
open Muat.ProbeTomography

theorem subspace_edit_error_decomposition : SubspaceEditErrorDecompositionStmt := by
  intro N K k Behav _ RB θ₀ θStar U ψ cProj Δz fStar
  have h1 := dist_triangle
    (RB (fun i => θ₀ i + U (ψ Δz) i))
    (RB (fun i => θ₀ i + U cProj i))
    fStar
  have h2 := dist_triangle
    (RB (fun i => θ₀ i + U cProj i))
    (RB θStar)
    fStar
  linarith

theorem subspace_break_even_law : SubspaceBreakEvenLawStmt := by
  refine ⟨?_, ?_⟩
  · intro N K θ₀ U ψ h0
    funext i
    rw [h0, map_zero]
    simp
  · intro A b c Nruns hA hN
    constructor
    · intro hlt
      have hprod : 0 < Nruns * (b - c) := by linarith
      have hbc : 0 < b - c := by
        by_contra hle
        push_neg at hle
        have : Nruns * (b - c) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (le_of_lt hN) hle
        linarith
      refine ⟨hbc, ?_⟩
      rw [div_lt_iff₀ hbc]
      linarith
    · rintro ⟨hbc, hdiv⟩
      rw [div_lt_iff₀ hbc] at hdiv
      linarith

theorem subspace_noise_and_probe_metric : SubspaceNoiseAndProbeMetricStmt := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro k N hkN V σ hV
    have hrow : ∀ i : Fin k, (∑ n : Fin N, (V i n) ^ 2) = 1 := by
      intro i
      have hi := hV i i
      simp only [↓reduceIte, dotVec] at hi
      convert hi using 1
      refine Finset.sum_congr rfl fun n _ => ?_
      ring
    have hsum : (∑ i : Fin k, ∑ n : Fin N, (V i n) ^ 2 * σ ^ 2) = (k : ℝ) * σ ^ 2 := by
      calc
        (∑ i : Fin k, ∑ n : Fin N, (V i n) ^ 2 * σ ^ 2)
            = ∑ i : Fin k, (∑ n : Fin N, (V i n) ^ 2) * σ ^ 2 := by
              refine Finset.sum_congr rfl fun i _ => ?_
              rw [← Finset.sum_mul]
        _ = ∑ _i : Fin k, 1 * σ ^ 2 := by
              refine Finset.sum_congr rfl fun i _ => ?_
              rw [hrow i]
        _ = (k : ℝ) * σ ^ 2 := by
              simp
    refine ⟨hsum, ?_⟩
    have hcast : (k : ℝ) ≤ (N : ℝ) := Nat.cast_le.mpr hkN
    exact mul_le_mul_of_nonneg_right hcast (sq_nonneg σ)
  · intro M k wProbe J v hw
    dsimp [firstOrderProbeMetricSq]
    refine Finset.sum_nonneg fun m _ => ?_
    exact mul_nonneg (hw m) (sq_nonneg _)
  · refine ⟨?_, ?_⟩
    · norm_num [firstOrderProbeMetricSq, Fin.sum_univ_one, Fin.sum_univ_two]
    · intro h0
      have : (![0, 1] : Fin 2 → ℝ) 1 = 0 := congrFun h0 1
      norm_num at this
  · intro X M k D R z₀ v wProbe J firstOrderDom ρ γ H _hw hρ hγ _hH hmetric hobs hrem x hx
    have hsqrt : Real.sqrt (firstOrderProbeMetricSq wProbe J v) ≤ ρ := by
      calc
        Real.sqrt (firstOrderProbeMetricSq wProbe J v) ≤ Real.sqrt (ρ ^ 2) :=
          Real.sqrt_le_sqrt hmetric
        _ = ρ := Real.sqrt_sq hρ
    have hdom : firstOrderDom ≤ ρ / γ := by
      rw [le_div_iff₀ hγ]
      have : γ * firstOrderDom ≤ ρ := le_trans hobs hsqrt
      linarith
    have hx_rem := hrem x hx
    linarith
  · intro z₀ hz₀ hz1
    refine ⟨?_, ?_⟩
    · have hval : firstOrderProbeMetricSq ![1, 1] ![![1, 0], ![0, 1]] ![(1 : ℝ) / 4, 0] =
          ((1 : ℝ) / 4) ^ 2 := by
        norm_num [firstOrderProbeMetricSq, Fin.sum_univ_two]
      rw [hval, Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 1 / 4)]
    · intro x hx
      have hz' : (z₀.1 + (1 : ℝ) / 4, z₀.2) ∈ UnitSquare :=
        ⟨by linarith [hz₀.1], hz1, hz₀.2.2.1, hz₀.2.2.2⟩
      have hlip := (two_ray_exact_geometry (z₀.1 + (1 : ℝ) / 4, z₀.2) z₀ hz' hz₀).2.2.1 x hx
      have hmax : max |(z₀.1 + (1 : ℝ) / 4) - z₀.1| |z₀.2 - z₀.2| = (1 : ℝ) / 4 := by
        have h1 : (z₀.1 + (1 : ℝ) / 4) - z₀.1 = (1 : ℝ) / 4 := by ring
        rw [h1, sub_self, abs_zero, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 4),
          max_eq_left (by norm_num)]
      linarith

private lemma sum_sq_pos_of_ne_zero {N : ℕ} {u : Fin N → ℝ} (hu : u ≠ 0) :
    0 < ∑ i : Fin N, (u i) ^ 2 := by
  have hex : ∃ i : Fin N, u i ≠ 0 := by
    by_contra hall
    push_neg at hall
    apply hu
    funext i
    exact hall i
  obtain ⟨i₀, hi₀⟩ := hex
  have hpos : 0 < (u i₀) ^ 2 := sq_pos_of_ne_zero hi₀
  have hle : (u i₀) ^ 2 ≤ ∑ i : Fin N, (u i) ^ 2 :=
    Finset.single_le_sum (fun i _ => sq_nonneg (u i)) (Finset.mem_univ i₀)
  linarith

private lemma orthonormal_span_aux {N : ℕ} :
    ∀ (K' : ℕ) (f : Fin K' → (Fin N → ℝ)),
      ∃ (r : ℕ), r ≤ K' ∧
        ∃ (q : Fin r → (Fin N → ℝ)) (coeff : Fin K' → Fin r → ℝ),
          (∀ a b : Fin r, dotVec (q a) (q b) = if a = b then 1 else 0) ∧
          (∀ s : Fin K', ∀ i : Fin N, f s i = ∑ a : Fin r, coeff s a * q a i)
  | 0, _f =>
    ⟨0, le_rfl, Fin.elim0, Fin.elim0,
      fun a => Fin.elim0 a, fun s => Fin.elim0 s⟩
  | K' + 1, f => by
    obtain ⟨r, hrK, q, coeff₀, h_ortho, h_span⟩ :=
      orthonormal_span_aux K' (fun s : Fin K' => f s.castSucc)
    let x : Fin N → ℝ := f (Fin.last K')
    let α : Fin r → ℝ := fun a => dotVec x (q a)
    let u : Fin N → ℝ := fun i => x i - ∑ a : Fin r, α a * q a i
    by_cases hu : u = 0
    · refine ⟨r, Nat.le_succ_of_le hrK, q, Fin.lastCases α coeff₀, h_ortho, ?_⟩
      intro s i
      refine Fin.lastCases ?_ ?_ s
      · simp only [Fin.lastCases_last]
        have hui : u i = 0 := congrFun hu i
        dsimp [u] at hui
        linarith
      · intro s₀
        simp only [Fin.lastCases_castSucc]
        exact h_span s₀ i
    · have hS : 0 < ∑ i : Fin N, (u i) ^ 2 := sum_sq_pos_of_ne_zero hu
      set σ := Real.sqrt (∑ i : Fin N, (u i) ^ 2)
      have hσ_pos : 0 < σ := Real.sqrt_pos.mpr hS
      have hσ_ne : σ ≠ 0 := ne_of_gt hσ_pos
      have hσ_sq : σ ^ 2 = ∑ i : Fin N, (u i) ^ 2 := Real.sq_sqrt (le_of_lt hS)
      let qLast : Fin N → ℝ := fun i => u i / σ
      have hu_orth : ∀ b : Fin r, dotVec u (q b) = 0 := by
        intro b
        dsimp [dotVec, u]
        have h1 : (∑ i : Fin N, (x i - ∑ a : Fin r, α a * q a i) * q b i) =
            (∑ i : Fin N, x i * q b i) - ∑ i : Fin N, (∑ a : Fin r, α a * q a i) * q b i := by
          rw [← Finset.sum_sub_distrib]
          refine Finset.sum_congr rfl fun i _ => ?_
          ring
        rw [h1]
        have h2 : (∑ i : Fin N, (∑ a : Fin r, α a * q a i) * q b i) =
            ∑ a : Fin r, α a * dotVec (q a) (q b) := by
          simp_rw [Finset.sum_mul]
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun a _ => ?_
          dsimp [dotVec]
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun i _ => ?_
          ring
        rw [h2]
        simp only [h_ortho, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ,
          ↓reduceIte]
        dsimp [α, dotVec]
        ring
      have hqLast_norm : dotVec qLast qLast = 1 := by
        dsimp [dotVec, qLast]
        have : (∑ i : Fin N, (u i / σ) * (u i / σ)) = (∑ i : Fin N, (u i) ^ 2) / σ ^ 2 := by
          rw [Finset.sum_div]
          refine Finset.sum_congr rfl fun i _ => ?_
          ring
        rw [this, hσ_sq, div_self (ne_of_gt hS)]
      let q' : Fin (r + 1) → (Fin N → ℝ) := Fin.snoc q qLast
      let coeff' : Fin (K' + 1) → Fin (r + 1) → ℝ :=
        Fin.lastCases (Fin.snoc α σ) (fun s₀ => Fin.snoc (coeff₀ s₀) 0)
      refine ⟨r + 1, Nat.succ_le_succ hrK, q', coeff', ?_, ?_⟩
      · intro a b
        refine Fin.lastCases ?_ ?_ a
        · refine Fin.lastCases ?_ ?_ b
          · simp [q', hqLast_norm]
          · intro b₀
            have hne : Fin.last r ≠ b₀.castSucc := (Fin.castSucc_lt_last b₀).ne'
            simp only [hne, ↓reduceIte, q', Fin.snoc_last, Fin.snoc_castSucc]
            dsimp [dotVec, qLast]
            have : (∑ i : Fin N, (u i / σ) * q b₀ i) = dotVec u (q b₀) / σ := by
              dsimp [dotVec]
              rw [Finset.sum_div]
              refine Finset.sum_congr rfl fun i _ => ?_
              ring
            rw [this, hu_orth b₀, zero_div]
        · intro a₀
          refine Fin.lastCases ?_ ?_ b
          · have hne : a₀.castSucc ≠ Fin.last r := (Fin.castSucc_lt_last a₀).ne
            simp only [hne, ↓reduceIte, q', Fin.snoc_last, Fin.snoc_castSucc]
            dsimp [dotVec, qLast]
            have : (∑ i : Fin N, q a₀ i * (u i / σ)) = dotVec u (q a₀) / σ := by
              dsimp [dotVec]
              rw [Finset.sum_div]
              refine Finset.sum_congr rfl fun i _ => ?_
              ring
            rw [this, hu_orth a₀, zero_div]
          · intro b₀
            have heq : (a₀.castSucc = b₀.castSucc) ↔ (a₀ = b₀) :=
              Fin.castSucc_inj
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

theorem subspace_approximation_floor : SubspaceApproximationFloorStmt := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro K' N hKN U
    let basisK : Fin K' → (Fin K' → ℝ) := fun r s => if s = r then 1 else 0
    let UT : (Fin N → ℝ) →ₗ[ℝ] (Fin K' → ℝ) :=
      { toFun := fun x r => dotVec x (U (basisK r))
        map_add' := fun x y => by
          funext r; dsimp [dotVec]; rw [← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl fun i _ => by ring
        map_smul' := fun a x => by
          funext r; dsimp [dotVec]; simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply,
            Finset.mul_sum]
          refine Finset.sum_congr rfl fun i _ => by ring }
    obtain ⟨x₁, x₂, hne, heq⟩ := probe_lower_bound_collision hKN UT
    let u : Fin N → ℝ := x₁ - x₂
    have hu_ne : u ≠ 0 := sub_ne_zero.mpr hne
    have hUTu : UT u = 0 := by rw [map_sub, heq, sub_self]
    have hS : 0 < ∑ i : Fin N, (u i) ^ 2 := sum_sq_pos_of_ne_zero hu_ne
    set σ := Real.sqrt (∑ i : Fin N, (u i) ^ 2)
    have hσ_pos : 0 < σ := Real.sqrt_pos.mpr hS
    have hσ_sq : σ ^ 2 = ∑ i : Fin N, (u i) ^ 2 := Real.sq_sqrt (le_of_lt hS)
    let v : Fin N → ℝ := fun i => u i / σ
    have hv_norm : (∑ i : Fin N, (v i) ^ 2) = 1 := by
      dsimp [v]
      have : (∑ i : Fin N, (u i / σ) ^ 2) = (∑ i : Fin N, (u i) ^ 2) / σ ^ 2 := by
        rw [Finset.sum_div]
        refine Finset.sum_congr rfl fun i _ => by ring
      rw [this, hσ_sq, div_self (ne_of_gt hS)]
    refine ⟨v, hv_norm, ?_⟩
    intro c
    have hc_decomp : c = ∑ r : Fin K', c r • basisK r := by
      funext s
      simp [basisK, Finset.sum_apply]
    have hdot_u : dotVec u (U c) = 0 := by
      rw [hc_decomp, map_sum]
      simp_rw [map_smul]
      dsimp [dotVec]
      have : (∑ i : Fin N, u i * (∑ r : Fin K', (c r • U (basisK r))) i) =
          ∑ r : Fin K', c r * (UT u r) := by
        simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
        simp_rw [Finset.mul_sum]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun r _ => ?_
        dsimp [UT, dotVec]
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => by ring
      rw [this, hUTu]
      simp
    have hdot_v : dotVec v (U c) = 0 := by
      dsimp [dotVec, v]
      have : (∑ i : Fin N, (u i / σ) * U c i) = dotVec u (U c) / σ := by
        dsimp [dotVec]
        rw [Finset.sum_div]
        refine Finset.sum_congr rfl fun i _ => by ring
      rw [this, hdot_u, zero_div]
    have hsq_ge : 1 ≤ l2DistSq v (U c) := by
      dsimp [l2DistSq]
      have hpyth : (∑ i : Fin N, (v i - U c i) ^ 2) =
          (∑ i : Fin N, (v i) ^ 2) - 2 * dotVec v (U c) + ∑ i : Fin N, (U c i) ^ 2 := by
        dsimp [dotVec]
        have : (∑ i : Fin N, (v i - U c i) ^ 2) =
            ∑ i : Fin N, ((v i) ^ 2 - 2 * (v i * U c i) + (U c i) ^ 2) := by
          refine Finset.sum_congr rfl fun i _ => by ring
        rw [this, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
      rw [hpyth, hv_norm, hdot_v]
      have h_uc_nonneg : 0 ≤ ∑ i : Fin N, (U c i) ^ 2 :=
        Finset.sum_nonneg fun i _ => sq_nonneg _
      linarith
    dsimp [l2Dist]
    calc
      (1 : ℝ) = Real.sqrt 1 := by norm_num
      _ ≤ Real.sqrt (l2DistSq v (U c)) := Real.sqrt_le_sqrt hsq_ge
  · intro N hN2 j
    have hN_ne : (N : ℝ) ≠ 0 := by
      have : 0 < N := by omega
      exact Nat.cast_ne_zero.mpr (by omega)
    let w : Fin N → ℝ := fun i => stdBasisVec j i - 1 / (N : ℝ)
    refine ⟨w, ?_, ?_⟩
    · dsimp [w]
      have hj1 : (∑ i : Fin N, stdBasisVec j i) = 1 := by
        rw [Finset.sum_eq_single j]
        · simp [stdBasisVec]
        · intro i _ hij; simp [stdBasisVec, hij]
        · intro hj; exact absurd (Finset.mem_univ j) hj
      rw [Finset.sum_sub_distrib, hj1]
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      field_simp [hN_ne]
      try ring
    · dsimp [l2DistSq, w]
      have hdiff : ∀ i : Fin N, (stdBasisVec j i - (stdBasisVec j i - 1 / (N : ℝ))) ^ 2 =
          1 / (N : ℝ) ^ 2 := fun _ => by ring
      simp_rw [hdiff]
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      field_simp [hN_ne]
      try ring
  · intro K' N hN_pos _hKN U
    have hN_real_pos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr hN_pos
    have hN_ne : (N : ℝ) ≠ 0 := ne_of_gt hN_real_pos
    let basisK : Fin K' → (Fin K' → ℝ) := fun r s => if s = r then 1 else 0
    obtain ⟨r, hrK, q, coeff, h_ortho, h_span⟩ :=
      orthonormal_span_aux K' (fun s : Fin K' => U (basisK s))
    have hsum_j :
        (N : ℝ) - (K' : ℝ) ≤ ∑ j : Fin N, (1 - ∑ a : Fin r, (q a j) ^ 2) := by
      have hcalc : (∑ j : Fin N, (1 - ∑ a : Fin r, (q a j) ^ 2)) = (N : ℝ) - (r : ℝ) := by
        rw [Finset.sum_sub_distrib]
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
        rw [Finset.sum_comm]
        have ha_one : ∀ a : Fin r, (∑ j : Fin N, (q a j) ^ 2) = 1 := by
          intro a
          have := h_ortho a a
          simp only [↓reduceIte, dotVec] at this
          convert this using 1
          refine Finset.sum_congr rfl fun j _ => by ring
        simp [ha_one]
      rw [hcalc]
      have : (r : ℝ) ≤ (K' : ℝ) := Nat.cast_le.mpr hrK
      linarith
    have hex_j : ∃ j : Fin N, 1 - (K' : ℝ) / (N : ℝ) ≤ 1 - ∑ a : Fin r, (q a j) ^ 2 := by
      by_contra hall
      push_neg at hall
      let j₀ : Fin N := ⟨0, hN_pos⟩
      have hlt_sum : (∑ j : Fin N, (1 - ∑ a : Fin r, (q a j) ^ 2)) <
          ∑ _j : Fin N, (1 - (K' : ℝ) / (N : ℝ)) :=
        Finset.sum_lt_sum_of_nonempty ⟨j₀, Finset.mem_univ j₀⟩ (fun j _ => hall j)
      have hrhs : (∑ _j : Fin N, (1 - (K' : ℝ) / (N : ℝ))) = (N : ℝ) - (K' : ℝ) := by
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        field_simp [hN_ne]
      linarith
    obtain ⟨j, hj⟩ := hex_j
    refine ⟨j, ?_⟩
    intro c
    let β : Fin r → ℝ := fun a => ∑ s : Fin K', c s * coeff s a
    have hUc : ∀ i : Fin N, U c i = ∑ a : Fin r, β a * q a i := by
      intro i
      have hc_decomp : c = ∑ s : Fin K', c s • basisK s := by
        funext t; simp [basisK, Finset.sum_apply]
      have h1 : U c i = ∑ s : Fin K', c s * U (basisK s) i := by
        conv_lhs => rw [hc_decomp, map_sum]
        simp [Finset.sum_apply]
      rw [h1]
      simp_rw [h_span, Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun a _ => ?_
      dsimp [β]
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun s _ => by ring
    have hdist_eq :
        l2DistSq (stdBasisVec j) (U c) =
          (1 - ∑ a : Fin r, (q a j) ^ 2) + ∑ a : Fin r, (β a - q a j) ^ 2 := by
      dsimp [l2DistSq]
      simp_rw [hUc]
      have hexp : (∑ i : Fin N, (stdBasisVec j i - ∑ a : Fin r, β a * q a i) ^ 2) =
          (∑ i : Fin N, (stdBasisVec j i) ^ 2) -
          2 * (∑ i : Fin N, stdBasisVec j i * (∑ a : Fin r, β a * q a i)) +
          (∑ i : Fin N, (∑ a : Fin r, β a * q a i) ^ 2) := by
        have : (∑ i : Fin N, (stdBasisVec j i - ∑ a : Fin r, β a * q a i) ^ 2) =
            ∑ i : Fin N, ((stdBasisVec j i) ^ 2 -
              2 * (stdBasisVec j i * (∑ a : Fin r, β a * q a i)) +
              (∑ a : Fin r, β a * q a i) ^ 2) := by
          refine Finset.sum_congr rfl fun i _ => by ring
        rw [this, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
      have hterm1 : (∑ i : Fin N, (stdBasisVec j i) ^ 2) = 1 := by
        rw [Finset.sum_eq_single j]
        · simp [stdBasisVec]
        · intro i _ hij; simp [stdBasisVec, hij]
        · intro hj; exact absurd (Finset.mem_univ j) hj
      have hterm2 : (∑ i : Fin N, stdBasisVec j i * (∑ a : Fin r, β a * q a i)) =
          ∑ a : Fin r, β a * q a j := by
        rw [Finset.sum_eq_single j]
        · simp [stdBasisVec]
        · intro i _ hij; simp [stdBasisVec, hij]
        · intro hj; exact absurd (Finset.mem_univ j) hj
      have hterm3 : (∑ i : Fin N, (∑ a : Fin r, β a * q a i) ^ 2) =
          ∑ a : Fin r, (β a) ^ 2 := by
        have hsq_sum : ∀ i : Fin N, (∑ a : Fin r, β a * q a i) ^ 2 =
            ∑ a : Fin r, ∑ b : Fin r, β a * β b * (q a i * q b i) := by
          intro i
          rw [sq, Finset.sum_mul]
          refine Finset.sum_congr rfl fun a _ => ?_
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun b _ => by ring
        simp_rw [hsq_sum]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun a _ => ?_
        rw [Finset.sum_comm]
        have h_inner : (∑ b : Fin r, ∑ i : Fin N, β a * β b * (q a i * q b i)) =
            ∑ b : Fin r, β a * β b * dotVec (q a) (q b) := by
          refine Finset.sum_congr rfl fun b _ => ?_
          dsimp [dotVec]
          rw [← Finset.mul_sum]
        rw [h_inner]
        simp only [h_ortho, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq, Finset.mem_univ,
          ↓reduceIte, sq]
      have hcomp :
          (1 - ∑ a : Fin r, (q a j) ^ 2) + (∑ a : Fin r, (β a - q a j) ^ 2) =
          1 - 2 * (∑ a : Fin r, β a * q a j) + ∑ a : Fin r, (β a) ^ 2 := by
        have : (∑ a : Fin r, (β a - q a j) ^ 2) =
            (∑ a : Fin r, (β a) ^ 2) - 2 * (∑ a : Fin r, β a * q a j) +
              (∑ a : Fin r, (q a j) ^ 2) := by
          have h1 : (∑ a : Fin r, (β a - q a j) ^ 2) =
              ∑ a : Fin r, ((β a) ^ 2 - 2 * (β a * q a j) + (q a j) ^ 2) := by
            refine Finset.sum_congr rfl fun a _ => by ring
          rw [h1, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
        linarith
      linarith [hexp, hterm1, hterm2, hterm3, hcomp]
    have hrem_nonneg : 0 ≤ ∑ a : Fin r, (β a - q a j) ^ 2 :=
      Finset.sum_nonneg fun a _ => sq_nonneg _
    linarith
  · intro N Behav _ RB θ₀ Vset Wadm B α _hW hB hα ⟨v, hv, hfloor⟩ hsens
    refine ⟨v, hv, ?_⟩
    intro w hw
    have h1 : α * B ≤ α * l2Dist v w := mul_le_mul_of_nonneg_left (hfloor w hw) hα
    exact le_trans h1 (hsens v hv w hw)

end Muat.ComputeLeverage
