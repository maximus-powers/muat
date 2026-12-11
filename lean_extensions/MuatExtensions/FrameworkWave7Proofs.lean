import Mathlib.Tactic
import MuatExtensions.AddonProofs
import MuatExtensions.FrameworkWave2Proofs
import MuatExtensions.FrameworkWave3Proofs
import MuatExtensions.FrameworkWave4Proofs
import MuatExtensions.FrameworkWave5Proofs
import MuatExtensions.FrameworkWave6Proofs
import MuatExtensions.FrameworkWave7Spec

noncomputable section

namespace Muat.Extensions

open scoped BigOperators Matrix

private lemma w7UniformQuant_eq_of_bounds (Δ w : ℝ) (k : ℤ)
    (hlo : (k : ℝ) ≤ w / Δ + 1 / 2) (hhi : w / Δ + 1 / 2 < (k : ℝ) + 1) :
    uniformQuant Δ w = Δ * (k : ℝ) := by
  unfold uniformQuant
  have hfl : Int.floor (w / Δ + 1 / 2) = k := Int.floor_eq_iff.mpr ⟨hlo, hhi⟩
  rw [hfl]

private lemma w7UniformQuant_cell (Δ w : ℝ) (k : ℤ)
    (hΔ : 0 < Δ) (hw : |w - (k : ℝ) * Δ| < Δ / 2) :
    uniformQuant Δ w = (k : ℝ) * Δ := by
  have hΔ_ne : Δ ≠ 0 := ne_of_gt hΔ
  rcases abs_lt.mp hw with ⟨hw_lo, hw_hi⟩
  have hexp : (w / Δ + 1 / 2) * Δ = w + Δ / 2 := by
    rw [add_mul, div_mul_cancel₀ w hΔ_ne]
    ring
  have h1 : (k : ℝ) * Δ ≤ (w / Δ + 1 / 2) * Δ := by
    rw [hexp]
    linarith
  have h2 : (w / Δ + 1 / 2) * Δ < ((k : ℝ) + 1) * Δ := by
    rw [hexp]
    linarith
  have hk_le : (k : ℝ) ≤ w / Δ + 1 / 2 := by
    by_contra hnot
    push_neg at hnot
    nlinarith
  have hk_lt : w / Δ + 1 / 2 < (k : ℝ) + 1 := by
    by_contra hnot
    push_neg at hnot
    nlinarith
  rw [w7UniformQuant_eq_of_bounds Δ w k hk_le hk_lt]
  ring

private lemma w7Abs_add_le (x y : ℝ) : |x + y| ≤ |x| + |y| := by
  rcases le_total 0 x with hx | hx <;>
    rcases le_total 0 y with hy | hy <;>
    rcases le_total 0 (x + y) with hxy | hxy
  · rw [abs_of_nonneg hxy, abs_of_nonneg hx, abs_of_nonneg hy]
  · rw [abs_of_nonpos hxy, abs_of_nonneg hx, abs_of_nonneg hy]; linarith
  · rw [abs_of_nonneg hxy, abs_of_nonneg hx, abs_of_nonpos hy]; linarith
  · rw [abs_of_nonpos hxy, abs_of_nonneg hx, abs_of_nonpos hy]; linarith
  · rw [abs_of_nonneg hxy, abs_of_nonpos hx, abs_of_nonneg hy]; linarith
  · rw [abs_of_nonpos hxy, abs_of_nonpos hx, abs_of_nonneg hy]; linarith
  · rw [abs_of_nonneg hxy, abs_of_nonpos hx, abs_of_nonpos hy]; linarith
  · rw [abs_of_nonpos hxy, abs_of_nonpos hx, abs_of_nonpos hy]; linarith

private lemma w7RealVecNormSq_nonneg {d : ℕ} (u : Fin d → ℝ) :
    0 ≤ realVecNormSq u := by
  unfold realVecNormSq
  exact Finset.sum_nonneg (fun i _ => sq_nonneg (u i))

private lemma w7RealVecDot_sq_le {d : ℕ} (u v : Fin d → ℝ) :
    (realVecDot u v) ^ 2 ≤ realVecNormSq u * realVecNormSq v := by
  have hlag :
      2 * (realVecNormSq u * realVecNormSq v - (realVecDot u v) ^ 2) =
        ∑ i : Fin d, ∑ j : Fin d, (u i * v j - u j * v i) ^ 2 := by
    unfold realVecNormSq realVecDot
    have hrhs :
        (∑ i : Fin d, ∑ j : Fin d, (u i * v j - u j * v i) ^ 2) =
          (∑ i : Fin d, ∑ j : Fin d, (u i) ^ 2 * (v j) ^ 2) +
          (∑ i : Fin d, ∑ j : Fin d, (u j) ^ 2 * (v i) ^ 2) -
          2 * (∑ i : Fin d, ∑ j : Fin d, (u i * v i) * (u j * v j)) := by
      have h_inner : ∀ i : Fin d,
          (∑ j : Fin d, (u i * v j - u j * v i) ^ 2) =
            (∑ j : Fin d, (u i) ^ 2 * (v j) ^ 2) +
            (∑ j : Fin d, (u j) ^ 2 * (v i) ^ 2) -
            2 * (∑ j : Fin d, (u i * v i) * (u j * v j)) := by
        intro i
        rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl (fun j _ => by ring)
      rw [Finset.sum_congr rfl (fun i _ => h_inner i), Finset.sum_sub_distrib,
        Finset.sum_add_distrib, ← Finset.mul_sum]
    have hp1 :
        (∑ i : Fin d, ∑ j : Fin d, (u i) ^ 2 * (v j) ^ 2) =
          (∑ i : Fin d, (u i) ^ 2) * (∑ j : Fin d, (v j) ^ 2) := by
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl (fun i _ => (Finset.mul_sum _ _ _).symm)
    have hp2 :
        (∑ i : Fin d, ∑ j : Fin d, (u j) ^ 2 * (v i) ^ 2) =
          (∑ i : Fin d, (u i) ^ 2) * (∑ j : Fin d, (v j) ^ 2) := by
      rw [Finset.sum_comm, Finset.sum_mul]
      refine Finset.sum_congr rfl (fun j _ => (Finset.mul_sum _ _ _).symm)
    have hp3 :
        (∑ i : Fin d, ∑ j : Fin d, (u i * v i) * (u j * v j)) =
          (∑ i : Fin d, u i * v i) ^ 2 := by
      rw [sq, Finset.sum_mul]
      refine Finset.sum_congr rfl (fun i _ => (Finset.mul_sum _ _ _).symm)
    rw [hrhs, hp1, hp2, hp3]
    ring
  have hsum_nn :
      0 ≤ ∑ i : Fin d, ∑ j : Fin d, (u i * v j - u j * v i) ^ 2 :=
    Finset.sum_nonneg (fun i _ => Finset.sum_nonneg (fun j _ => sq_nonneg _))
  linarith

private lemma w7Abs_realVecDot_le_norm_mul {d : ℕ} (u v : Fin d → ℝ) :
    |realVecDot u v| ≤ realVecNorm u * realVecNorm v := by
  have hcs := w7RealVecDot_sq_le u v
  have hb_nn : 0 ≤ realVecNorm u * realVecNorm v :=
    mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
  have hb_sq : (realVecNorm u * realVecNorm v) ^ 2 =
      realVecNormSq u * realVecNormSq v := by
    unfold realVecNorm
    calc
      (Real.sqrt (realVecNormSq u) * Real.sqrt (realVecNormSq v)) ^ 2
          = (Real.sqrt (realVecNormSq u)) ^ 2 *
              (Real.sqrt (realVecNormSq v)) ^ 2 := by ring
      _ = realVecNormSq u * realVecNormSq v := by
            rw [Real.sq_sqrt (w7RealVecNormSq_nonneg u),
              Real.sq_sqrt (w7RealVecNormSq_nonneg v)]
  rw [← hb_sq] at hcs
  rcases le_total 0 (realVecDot u v) with h | h
  · rw [abs_of_nonneg h]; nlinarith [hb_nn, hcs]
  · rw [abs_of_nonpos h]; nlinarith [hb_nn, hcs]

private lemma w7FrobInner_nonneg {dout din : ℕ}
    (X : Matrix (Fin dout) (Fin din) ℝ) :
    0 ≤ frobInner X X := by
  unfold frobInner
  exact Finset.sum_nonneg (fun i _ => Finset.sum_nonneg (fun j _ => mul_self_nonneg (X i j)))

private lemma w7FrobInner_eq_sum_sq {dout din : ℕ}
    (X : Matrix (Fin dout) (Fin din) ℝ) :
    (∑ i : Fin dout, ∑ j : Fin din, (X i j) ^ 2) = frobInner X X := by
  unfold frobInner
  refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ => sq (X i j)))

private lemma w7FrobInner_trace_eq {dout din : ℕ}
    (X Y : Matrix (Fin dout) (Fin din) ℝ) :
    frobInner X Y = Matrix.trace (Xᵀ * Y) := by
  unfold frobInner Matrix.trace
  simp only [Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply]
  exact Finset.sum_comm

private lemma w7FrobInner_transpose {dout din : ℕ}
    (X : Matrix (Fin dout) (Fin din) ℝ) :
    frobInner Xᵀ Xᵀ = frobInner X X := by
  unfold frobInner
  simp only [Matrix.transpose_apply]
  exact Finset.sum_comm

private lemma w7FrobInner_add_sq {dout din : ℕ}
    (X Y : Matrix (Fin dout) (Fin din) ℝ) :
    frobInner (X + Y) (X + Y) =
      frobInner X X + frobInner Y Y + 2 * frobInner X Y := by
  unfold frobInner
  have hrow : ∀ i : Fin dout,
      (∑ j : Fin din, (X i j + Y i j) * (X i j + Y i j)) =
        (∑ j : Fin din, X i j * X i j) +
        (∑ j : Fin din, Y i j * Y i j) +
        2 * (∑ j : Fin din, X i j * Y i j) := by
    intro i
    rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl (fun j _ => by ring)
  simp only [Matrix.add_apply]
  rw [Finset.sum_congr rfl (fun i _ => hrow i), Finset.sum_add_distrib,
    Finset.sum_add_distrib, ← Finset.mul_sum]

private lemma w7Trace_one (n : ℕ) :
    Matrix.trace (1 : Matrix (Fin n) (Fin n) ℝ) = (n : ℝ) := by
  unfold Matrix.trace
  simp only [Matrix.diag_apply, Matrix.one_apply, ↓reduceIte, Finset.sum_const,
    Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]

private lemma w7OrthProjPerp {m p q : ℕ}
    (P : Matrix (Fin m) (Fin p) ℝ)
    (Q : Matrix (Fin m) (Fin q) ℝ)
    (hP : Pᵀ * P = 1) :
    (Q - P * (Pᵀ * Q))ᵀ * P = 0 := by
  rw [Matrix.transpose_sub, Matrix.transpose_mul, Matrix.sub_mul,
    Matrix.mul_assoc, hP, Matrix.mul_one, Matrix.transpose_mul,
    Matrix.transpose_transpose, sub_self]

private lemma w7OrthProjFrobEq {m p q : ℕ}
    (P : Matrix (Fin m) (Fin p) ℝ)
    (Q : Matrix (Fin m) (Fin q) ℝ)
    (hP : Pᵀ * P = 1) :
    frobInner (Q - P * (Pᵀ * Q)) (Q - P * (Pᵀ * Q)) =
      frobInner Q Q - frobInner (Pᵀ * Q) (Pᵀ * Q) := by
  set M := Pᵀ * Q
  have hPerp : (Q - P * M)ᵀ * P = 0 := w7OrthProjPerp P Q hP
  have hOrth : frobInner (Q - P * M) (P * M) = 0 := by
    rw [w7FrobInner_trace_eq, ← Matrix.mul_assoc, hPerp, Matrix.zero_mul,
      Matrix.trace_zero]
  have hPM_norm : frobInner (P * M) (P * M) = frobInner M M := by
    rw [w7FrobInner_trace_eq, Matrix.transpose_mul]
    have h1 : (Mᵀ * Pᵀ) * (P * M) = Mᵀ * (Pᵀ * P) * M := by
      simp only [Matrix.mul_assoc]
    rw [h1, hP, Matrix.mul_one, ← w7FrobInner_trace_eq]
  have hDecomp : Q = (Q - P * M) + P * M := (sub_add_cancel Q (P * M)).symm
  have hQ_norm : frobInner Q Q =
      frobInner (Q - P * M) (Q - P * M) + frobInner (P * M) (P * M) := by
    conv_lhs => rw [hDecomp]
    rw [w7FrobInner_add_sq, hOrth]
    ring
  rw [hPM_norm] at hQ_norm
  linarith

private lemma w7MatVecMul_sub {m d : ℕ}
    (M : Matrix (Fin m) (Fin d) ℝ) (u v : Fin d → ℝ) :
    matVecMul M (u - v) = matVecMul M u - matVecMul M v := by
  funext i
  unfold matVecMul
  simp only [Pi.sub_apply, mul_sub, Finset.sum_sub_distrib]

private lemma w7MatVecMul_add_left {m d : ℕ}
    (M₁ M₂ : Matrix (Fin m) (Fin d) ℝ) (u : Fin d → ℝ) :
    matVecMul (M₁ + M₂) u = matVecMul M₁ u + matVecMul M₂ u := by
  funext i
  unfold matVecMul
  simp only [Pi.add_apply, Matrix.add_apply, add_mul, Finset.sum_add_distrib]

theorem quantization_cell_margin_weight_collapse_vs_h_norm :
    QuantizationCellMarginWeightCollapseVsHNormStmt := by
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩⟩
  · intro o d Δ K W₁ W₂ hΔ hW_ne hW₁ hW₂
    have hq_eq : uniformQuantMat Δ W₁ = uniformQuantMat Δ W₂ := by
      ext i j
      unfold uniformQuantMat
      rw [w7UniformQuant_cell Δ (W₁ i j) (K i j) hΔ (hW₁ i j),
        w7UniformQuant_cell Δ (W₂ i j) (K i j) hΔ (hW₂ i j)]
    have hex_diff : ∃ (i₀ : Fin o) (j₀ : Fin d), W₁ i₀ j₀ ≠ W₂ i₀ j₀ := by
      by_contra hall
      push_neg at hall
      apply hW_ne
      ext i j
      exact hall i j
    refine ⟨hq_eq, by intro _p f; rw [hq_eq], hex_diff, ?_⟩
    intro i₀ j₀ M hij_ne hM
    set δ := W₁ i₀ j₀ - W₂ i₀ j₀
    have hδ_ne : δ ≠ 0 := sub_ne_zero.mpr hij_ne
    let h : Fin d → ℝ := fun j => if j = j₀ then (M + 1) / δ else 0
    refine ⟨h, ?_, ?_⟩
    · intro j hj
      dsimp [h]
      exact if_neg hj
    · have hsum_single : ∀ (W : Matrix (Fin o) (Fin d) ℝ) (i : Fin o),
          (∑ j : Fin d, W i j * h j) = W i j₀ * ((M + 1) / δ) := by
        intro W i
        rw [Finset.sum_eq_single j₀]
        · dsimp [h]; rw [if_pos rfl]
        · intro j _ hjj₀
          dsimp [h]; rw [if_neg hjj₀, mul_zero]
        · intro hj₀
          exact False.elim (hj₀ (Finset.mem_univ j₀))
      have hi₀_val :
          ((∑ j : Fin d, W₁ i₀ j * h j) - (∑ j : Fin d, W₂ i₀ j * h j)) ^ 2 =
            (M + 1) ^ 2 := by
        rw [hsum_single W₁ i₀, hsum_single W₂ i₀, ← sub_mul]
        change (δ * ((M + 1) / δ)) ^ 2 = (M + 1) ^ 2
        rw [mul_div_cancel₀ (M + 1) hδ_ne]
      have hle_sum :
          ((∑ j : Fin d, W₁ i₀ j * h j) - (∑ j : Fin d, W₂ i₀ j * h j)) ^ 2 ≤
            ∑ i : Fin o,
              ((∑ j : Fin d, W₁ i j * h j) - (∑ j : Fin d, W₂ i j * h j)) ^ 2 :=
        Finset.single_le_sum
          (f := fun i : Fin o =>
            ((∑ j : Fin d, W₁ i j * h j) - (∑ j : Fin d, W₂ i j * h j)) ^ 2)
          (fun i _ => sq_nonneg _) (Finset.mem_univ i₀)
      rw [hi₀_val] at hle_sum
      have hM_lt : M < (M + 1) ^ 2 := by nlinarith
      exact lt_of_lt_of_le hM_lt hle_sum
  · intro o d Δ K ho hd hΔ
    let i₀ : Fin o := ⟨0, lt_of_lt_of_le Nat.zero_lt_one ho⟩
    let j₀ : Fin d := ⟨0, lt_of_lt_of_le Nat.zero_lt_one hd⟩
    let W₁ : Matrix (Fin o) (Fin d) ℝ := fun i j => (K i j : ℝ) * Δ
    let W₂ : Matrix (Fin o) (Fin d) ℝ := fun i j => (K i j : ℝ) * Δ + Δ / 4
    refine ⟨W₁, W₂, ?_, ?_, ?_⟩
    · intro heq
      have h00 := congr_fun (congr_fun heq i₀) j₀
      dsimp [W₁, W₂] at h00
      linarith
    · intro i j
      dsimp [W₁]
      rw [sub_self, abs_zero]
      linarith
    · intro i j
      dsimp [W₂]
      have hsub : (K i j : ℝ) * Δ + Δ / 4 - (K i j : ℝ) * Δ = Δ / 4 := by ring
      rw [hsub, abs_of_pos (by linarith)]
      linarith
  · intro m o d Δ W H
    dsimp
    set ΔWq : Matrix (Fin o) (Fin d) ℝ := fun i j => uniformQuant Δ (W i j) - W i j
    have hdiff : ∀ (r : Fin m) (i : Fin o),
        (∑ j : Fin d, uniformQuant Δ (W i j) * H r j) - (∑ j : Fin d, W i j * H r j) =
          ∑ j : Fin d, ΔWq i j * H r j := by
      intro r i
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl (fun j _ => ?_)
      dsimp [ΔWq]
      ring
    refine ⟨?_, ?_⟩
    · simp_rw [hdiff]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      have hexp : ∀ r : Fin m,
          (∑ j : Fin d, ΔWq i j * H r j) ^ 2 =
            ∑ j : Fin d, ∑ k : Fin d, (ΔWq i j * H r j) * (ΔWq i k * H r k) := by
        intro r
        rw [sq, Finset.sum_mul]
        refine Finset.sum_congr rfl (fun j _ => Finset.mul_sum _ _ _)
      simp_rw [hexp]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl (fun j _ => ?_)
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl (fun k _ => ?_)
      rw [Finset.mul_sum, Finset.sum_mul]
      refine Finset.sum_congr rfl (fun r _ => by ring)
    · intro hker
      refine Finset.sum_eq_zero (fun r _ => Finset.sum_eq_zero (fun i _ => ?_))
      rw [hdiff r i]
      have hri : (∑ j : Fin d, ΔWq i j * H r j) = 0 := hker r i
      rw [hri]
      norm_num
  · dsimp
    let Wker : Matrix (Fin 1) (Fin 2) ℝ := ![![(1 : ℝ) / 4, -((1 : ℝ) / 4)]]
    let Hker : Matrix (Fin 1) (Fin 2) ℝ := ![![1, 1]]
    let ΔWqKer : Matrix (Fin 1) (Fin 2) ℝ :=
      fun i j => uniformQuant 1 (Wker i j) - Wker i j
    have hq_pos : uniformQuant 1 ((1 : ℝ) / 4) = 0 := by
      rw [w7UniformQuant_eq_of_bounds 1 ((1 : ℝ) / 4) 0 (by norm_num) (by norm_num)]
      norm_num
    have hq_neg : uniformQuant 1 (-((1 : ℝ) / 4)) = 0 := by
      rw [w7UniformQuant_eq_of_bounds 1 (-((1 : ℝ) / 4)) 0 (by norm_num) (by norm_num)]
      norm_num
    have hΔ_ne : ΔWqKer ≠ 0 := by
      intro hz
      have h00 := congr_fun (congr_fun hz 0) 0
      change uniformQuant 1 (Wker 0 0) - Wker 0 0 = 0 at h00
      dsimp [Wker] at h00
      rw [hq_pos] at h00
      norm_num at h00
    have hH_ne : Hker ≠ 0 := by
      intro hz
      have h00 := congr_fun (congr_fun hz 0) 0
      dsimp [Hker] at h00
      norm_num at h00
    have hker0 : ∀ (r : Fin 1) (i : Fin 1), ∑ j : Fin 2, ΔWqKer i j * Hker r j = 0 := by
      intro r i
      fin_cases r; fin_cases i
      rw [Fin.sum_univ_two]
      dsimp [ΔWqKer, Wker, Hker]
      rw [hq_pos, hq_neg]
      norm_num
    have hdrift0 :
        (∑ r : Fin 1, ∑ i : Fin 1,
          ((∑ j : Fin 2, uniformQuant 1 (Wker i j) * Hker r j) -
            (∑ j : Fin 2, Wker i j * Hker r j)) ^ 2) = 0 := by
      rw [Fin.sum_univ_one, Fin.sum_univ_one, Fin.sum_univ_two, Fin.sum_univ_two]
      dsimp [Wker, Hker]
      rw [hq_pos, hq_neg]
      norm_num
    exact ⟨hΔ_ne, hH_ne, hker0, hdrift0⟩

theorem post_edit_requantization_annihilation_vs_frozen_base_delta :
    PostEditRequantizationAnnihilationVsFrozenBaseDeltaStmt := by
  refine ⟨?_, ⟨?_, ?_⟩⟩
  · intro m o d Δ μ K W δ H hΔ _hμ_nn hμ_lt hW hδ
    have hq_eq : uniformQuantMat Δ (W + δ) = uniformQuantMat Δ W := by
      ext i j
      unfold uniformQuantMat
      rcases abs_le.mp (hW i j) with ⟨hW_lo, hW_hi⟩
      rcases abs_lt.mp (hδ i j) with ⟨hδ_lo, hδ_hi⟩
      have hW_cell : |W i j - (K i j : ℝ) * Δ| < Δ / 2 :=
        abs_lt.mpr ⟨by linarith, by linarith⟩
      have hWd_cell : |(W + δ) i j - (K i j : ℝ) * Δ| < Δ / 2 := by
        simp only [Matrix.add_apply]
        exact abs_lt.mpr ⟨by linarith, by linarith⟩
      rw [w7UniformQuant_cell Δ ((W + δ) i j) (K i j) hΔ hWd_cell,
        w7UniformQuant_cell Δ (W i j) (K i j) hΔ hW_cell]
    refine ⟨hq_eq, ?_⟩
    rw [hq_eq, sub_self]
  · intro m o d Δ W δ Hq H32
    have h1 :
        (uniformQuantMat Δ W * Hqᵀ + δ * Hqᵀ) - uniformQuantMat Δ W * Hqᵀ = δ * Hqᵀ :=
      add_sub_cancel_left _ _
    have h2 : (W + δ) * H32ᵀ - W * H32ᵀ = δ * H32ᵀ := by
      rw [Matrix.add_mul, add_sub_cancel_left]
    have h3 : δ * Hqᵀ - δ * H32ᵀ = δ * (Hq - H32)ᵀ := by
      rw [Matrix.transpose_sub, Matrix.mul_sub]
    have h4 :
        frobInner (δ * (Hq - H32)ᵀ) (δ * (Hq - H32)ᵀ) ≤
          frobInner δ δ * frobInner (Hq - H32) (Hq - H32) := by
      set D := Hq - H32
      have h_entry : ∀ (i : Fin o) (r : Fin m),
          ((δ * Dᵀ) i r) * ((δ * Dᵀ) i r) ≤
            realVecNormSq (δ i) * realVecNormSq (D r) := by
        intro i r
        have hdot : (δ * Dᵀ) i r = realVecDot (δ i) (D r) := by
          unfold realVecDot
          simp only [Matrix.mul_apply, Matrix.transpose_apply]
        rw [hdot, ← sq]
        exact w7RealVecDot_sq_le (δ i) (D r)
      have h_frob_norm : ∀ {p q : ℕ} (X : Matrix (Fin p) (Fin q) ℝ),
          frobInner X X = ∑ a : Fin p, realVecNormSq (X a) := by
        intro p q X
        unfold frobInner realVecNormSq
        refine Finset.sum_congr rfl (fun a _ =>
          Finset.sum_congr rfl (fun b _ => (sq (X a b)).symm))
      calc
        frobInner (δ * Dᵀ) (δ * Dᵀ)
            = ∑ i : Fin o, ∑ r : Fin m, ((δ * Dᵀ) i r) * ((δ * Dᵀ) i r) := rfl
        _ ≤ ∑ i : Fin o, ∑ r : Fin m, realVecNormSq (δ i) * realVecNormSq (D r) :=
              Finset.sum_le_sum (fun i _ => Finset.sum_le_sum (fun r _ => h_entry i r))
        _ = (∑ i : Fin o, realVecNormSq (δ i)) * (∑ r : Fin m, realVecNormSq (D r)) := by
              rw [Finset.sum_mul]
              refine Finset.sum_congr rfl (fun i _ => (Finset.mul_sum _ _ _).symm)
        _ = frobInner δ δ * frobInner D D := by
              rw [h_frob_norm δ, h_frob_norm D]
    exact ⟨h1, h2, h3, h4⟩
  · dsimp
    let Wbase : Matrix (Fin 1) (Fin 1) ℝ := ![![(1 : ℝ) / 5]]
    let δedit : Matrix (Fin 1) (Fin 1) ℝ := ![![(1 : ℝ) / 5]]
    let H1 : Matrix (Fin 1) (Fin 1) ℝ := ![![1]]
    have hq1 : uniformQuant 1 ((1 : ℝ) / 5) = 0 := by
      rw [w7UniformQuant_eq_of_bounds 1 ((1 : ℝ) / 5) 0 (by norm_num) (by norm_num)]
      norm_num
    have hq2 : uniformQuant 1 ((2 : ℝ) / 5) = 0 := by
      rw [w7UniformQuant_eq_of_bounds 1 ((2 : ℝ) / 5) 0 (by norm_num) (by norm_num)]
      norm_num
    have hδ_ne : δedit ≠ 0 := by
      intro hz
      have h00 := congr_fun (congr_fun hz 0) 0
      dsimp [δedit] at h00
      norm_num at h00
    have hq_mat : uniformQuantMat 1 (Wbase + δedit) = uniformQuantMat 1 Wbase := by
      ext i j
      fin_cases i; fin_cases j
      unfold uniformQuantMat
      dsimp [Wbase, δedit]
      have h25 : (1 : ℝ) / 5 + (1 : ℝ) / 5 = (2 : ℝ) / 5 := by norm_num
      rw [h25, hq2, hq1]
    have hq_diff0 :
        uniformQuantMat 1 (Wbase + δedit) * H1ᵀ - uniformQuantMat 1 Wbase * H1ᵀ = 0 := by
      rw [hq_mat, sub_self]
    have hfp32_ne : (Wbase + δedit) * H1ᵀ - Wbase * H1ᵀ ≠ 0 := by
      intro hz
      have h00 := congr_fun (congr_fun hz 0) 0
      simp only [Matrix.sub_apply, Matrix.mul_apply, Matrix.add_apply,
        Matrix.transpose_apply, Fin.sum_univ_one] at h00
      dsimp [Wbase, δedit, H1] at h00
      norm_num at h00
    have hfreeze_eq :
        (uniformQuantMat 1 Wbase * H1ᵀ + δedit * H1ᵀ) - uniformQuantMat 1 Wbase * H1ᵀ =
          (Wbase + δedit) * H1ᵀ - Wbase * H1ᵀ := by
      rw [add_sub_cancel_left, Matrix.add_mul, add_sub_cancel_left]
    exact ⟨hδ_ne, hq_mat, hq_diff0, hfp32_ne, hfreeze_eq⟩

theorem quantized_subject_encoder_training_transfer_to_fp32_bound :
    QuantizedSubjectEncoderTrainingTransferToFp32BoundStmt := by
  refine ⟨⟨?_, ?_⟩, ?_⟩
  · intro d A ΔA w32 wq b b' δ_meta s_test lam hw32 hwq
    have hpert : matVecMul (A + ΔA) (wq - w32) = (b' - b) - matVecMul ΔA w32 := by
      rw [w7MatVecMul_sub, hwq, w7MatVecMul_add_left, hw32]
      funext i
      simp only [Pi.sub_apply, Pi.add_apply]
      ring
    have hdot_split :
        realVecDot (wq + δ_meta) s_test - realVecDot w32 s_test =
          realVecDot (wq - w32) s_test + realVecDot δ_meta s_test := by
      unfold realVecDot
      rw [← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl (fun k _ => ?_)
      simp only [Pi.add_apply, Pi.sub_apply]
      ring
    have hpred_bound :
        |realVecDot (wq + δ_meta) s_test - realVecDot w32 s_test| ≤
          (realVecNorm (wq - w32) + realVecNorm δ_meta) * realVecNorm s_test := by
      rw [hdot_split]
      have h1 := w7Abs_add_le (realVecDot (wq - w32) s_test) (realVecDot δ_meta s_test)
      have h2 := w7Abs_realVecDot_le_norm_mul (wq - w32) s_test
      have h3 := w7Abs_realVecDot_le_norm_mul δ_meta s_test
      linarith
    refine ⟨hpert, hpred_bound, ?_⟩
    intro hlam hcoerc
    set e := wq - w32
    set r := (b' - b) - matVecMul ΔA w32
    have he_norm : realVecNorm e ≤ (1 / lam) * realVecNorm r := by
      have hc := hcoerc e
      rw [hpert] at hc
      have hdot_le : realVecDot e r ≤ realVecNorm e * realVecNorm r :=
        le_trans (le_abs_self _) (w7Abs_realVecDot_le_norm_mul e r)
      have he_sq : realVecNormSq e = (realVecNorm e) ^ 2 := by
        unfold realVecNorm
        exact (Real.sq_sqrt (w7RealVecNormSq_nonneg e)).symm
      rw [he_sq] at hc
      have h_ineq : lam * (realVecNorm e) ^ 2 ≤ realVecNorm e * realVecNorm r :=
        le_trans hc hdot_le
      have he_nn : 0 ≤ realVecNorm e := Real.sqrt_nonneg _
      have hr_nn : 0 ≤ realVecNorm r := Real.sqrt_nonneg _
      by_cases he0 : realVecNorm e = 0
      · rw [he0]
        exact mul_nonneg (by positivity) hr_nn
      · have he_pos : 0 < realVecNorm e := lt_of_le_of_ne he_nn (Ne.symm he0)
        have hlam_e : lam * realVecNorm e ≤ realVecNorm r := by
          by_contra hnot
          push_neg at hnot
          nlinarith [he_pos, h_ineq]
        have hlam_ne : lam ≠ 0 := ne_of_gt hlam
        calc
          realVecNorm e = (1 / lam) * (lam * realVecNorm e) := by
            field_simp [hlam_ne]
          _ ≤ (1 / lam) * realVecNorm r :=
            mul_le_mul_of_nonneg_left hlam_e (by positivity)
    refine ⟨he_norm, ?_⟩
    have hs_nn : 0 ≤ realVecNorm s_test := Real.sqrt_nonneg _
    have h_step :
        (realVecNorm e + realVecNorm δ_meta) * realVecNorm s_test ≤
          ((1 / lam) * realVecNorm r + realVecNorm δ_meta) * realVecNorm s_test :=
      mul_le_mul_of_nonneg_right (by linarith) hs_nn
    exact le_trans hpred_bound h_step
  · intro n d S E_S lam v
    dsimp
    set M := S + E_S
    have hquad :
        realVecDot v (matVecMul (ridgeNormalMat M lam) v) =
          (∑ i : Fin n, (∑ j : Fin d, M i j * v j) ^ 2) + lam * realVecNormSq v := by
      unfold realVecDot matVecMul ridgeNormalMat realVecNormSq
      have hsplit :
          (∑ j : Fin d, v j * ∑ k : Fin d,
            (Mᵀ * M + lam • (1 : Matrix (Fin d) (Fin d) ℝ)) j k * v k) =
          (∑ j : Fin d, ∑ k : Fin d, (Mᵀ * M) j k * (v j * v k)) +
            (∑ j : Fin d, v j * ∑ k : Fin d,
              (lam • (1 : Matrix (Fin d) (Fin d) ℝ)) j k * v k) := by
        rw [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl (fun j _ => ?_)
        simp only [Matrix.add_apply, add_mul, Finset.sum_add_distrib, mul_add,
          Finset.mul_sum]
        congr 1
        refine Finset.sum_congr rfl (fun k _ => by ring)
      have h1 :
          (∑ j : Fin d, ∑ k : Fin d, (Mᵀ * M) j k * (v j * v k)) =
            ∑ i : Fin n, (∑ j : Fin d, M i j * v j) ^ 2 := by
        have hexp : ∀ j k : Fin d,
            (Mᵀ * M) j k * (v j * v k) =
              ∑ i : Fin n, (M i j * v j) * (M i k * v k) := by
          intro j k
          rw [Matrix.mul_apply, Finset.sum_mul]
          refine Finset.sum_congr rfl (fun i _ => ?_)
          simp only [Matrix.transpose_apply]
          ring
        simp_rw [hexp]
        have hcomm1 :
            (∑ j : Fin d, ∑ k : Fin d, ∑ i : Fin n, (M i j * v j) * (M i k * v k)) =
              ∑ j : Fin d, ∑ i : Fin n, ∑ k : Fin d, (M i j * v j) * (M i k * v k) :=
          Finset.sum_congr rfl (fun _ _ => Finset.sum_comm)
        rw [hcomm1, Finset.sum_comm]
        refine Finset.sum_congr rfl (fun i _ => ?_)
        rw [sq, Finset.sum_mul]
        refine Finset.sum_congr rfl (fun j _ => (Finset.mul_sum _ _ _).symm)
      have h2 :
          (∑ j : Fin d, v j * ∑ k : Fin d,
            (lam • (1 : Matrix (Fin d) (Fin d) ℝ)) j k * v k) =
            lam * (∑ j : Fin d, (v j) ^ 2) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl (fun j _ => ?_)
        rw [Finset.sum_eq_single j]
        · simp only [Matrix.smul_apply, Matrix.one_apply, ↓reduceIte, smul_eq_mul]
          ring
        · intro k _ hkj
          have hjk : j ≠ k := Ne.symm hkj
          simp [Matrix.smul_apply, Matrix.one_apply, hjk]
        · intro hj
          exact False.elim (hj (Finset.mem_univ j))
      rw [hsplit, h1, h2]
    rw [hquad]
    have hnn : 0 ≤ ∑ i : Fin n, (∑ j : Fin d, M i j * v j) ^ 2 :=
      Finset.sum_nonneg (fun _ _ => sq_nonneg _)
    linarith [hnn]
  · dsimp
    let Wtrain : Matrix (Fin 2) (Fin 2) ℝ :=
      ![![2, (1 : ℝ) / 3], ![-1, (2 : ℝ) / 3]]
    let hProbe : Fin 2 → ℝ := ![1, 0]
    let WtrainQ : Matrix (Fin 2) (Fin 2) ℝ := uniformQuantMat 1 Wtrain
    let yTrain : Fin 2 → ℝ := fun r => realVecDot (Wtrain r) hProbe
    let Strain32 : Matrix (Fin 2) (Fin 1) ℝ :=
      fun r _ => realVecDot (Wtrain r) hProbe
    let StrainQ : Matrix (Fin 2) (Fin 1) ℝ :=
      fun r _ => realVecDot (WtrainQ r) hProbe
    let wTestSilent : Fin 2 → ℝ := ![0, 1]
    have hq_2 : uniformQuant 1 2 = 2 := by
      rw [w7UniformQuant_eq_of_bounds 1 2 2 (by norm_num) (by norm_num)]; norm_num
    have hq_1_3 : uniformQuant 1 ((1 : ℝ) / 3) = 0 := by
      rw [w7UniformQuant_eq_of_bounds 1 ((1 : ℝ) / 3) 0 (by norm_num) (by norm_num)]; norm_num
    have hq_m1 : uniformQuant 1 (-1) = -1 := by
      rw [w7UniformQuant_eq_of_bounds 1 (-1) (-1) (by norm_num) (by norm_num)]; norm_num
    have hq_2_3 : uniformQuant 1 ((2 : ℝ) / 3) = 1 := by
      rw [w7UniformQuant_eq_of_bounds 1 ((2 : ℝ) / 3) 1 (by norm_num) (by norm_num)]; norm_num
    have hWq_eq : WtrainQ = ![![2, 0], ![-1, 1]] := by
      ext i j
      fin_cases i <;> fin_cases j
      · change uniformQuant 1 2 = 2; exact hq_2
      · change uniformQuant 1 ((1 : ℝ) / 3) = 0; exact hq_1_3
      · change uniformQuant 1 (-1) = -1; exact hq_m1
      · change uniformQuant 1 ((2 : ℝ) / 3) = 1; exact hq_2_3
    have hy_eq : yTrain = ![2, -1] := by
      funext r
      fin_cases r <;>
        · dsimp [yTrain, Wtrain, hProbe]
          unfold realVecDot
          rw [Fin.sum_univ_two]
          norm_num
    have hS32_eq : Strain32 = ![![2], ![-1]] := by
      ext r c
      fin_cases r <;> fin_cases c <;>
        · dsimp [Strain32, Wtrain, hProbe]
          unfold realVecDot
          rw [Fin.sum_univ_two]
          norm_num
    have hSQ_eq : StrainQ = ![![2], ![-1]] := by
      ext r c
      fin_cases r <;> fin_cases c <;>
        · change realVecDot (WtrainQ _) hProbe = _
          rw [hWq_eq]
          unfold realVecDot
          rw [Fin.sum_univ_two]
          dsimp [hProbe]
          norm_num
    have hWq_ne : WtrainQ ≠ Wtrain := by
      intro heq
      have h01 := congr_fun (congr_fun heq 0) 1
      rw [hWq_eq] at h01
      dsimp [Wtrain] at h01
      norm_num at h01
    have hSQ_S32 : StrainQ = Strain32 := by
      rw [hSQ_eq, hS32_eq]
    have hSilent_probe : realVecDot wTestSilent hProbe = 0 := by
      unfold realVecDot
      rw [Fin.sum_univ_two]
      dsimp [wTestSilent, hProbe]
      norm_num
    have h_ols_iff : ∀ θ : Fin 1 → ℝ,
        matVecMul (StrainQᵀ * StrainQ) θ = ridgeNormalRhs StrainQ yTrain ↔
          θ = ![1] := by
      intro θ
      constructor
      · intro hsol
        have h0 := congr_fun hsol 0
        rw [hSQ_eq, hy_eq] at h0
        unfold ridgeNormalRhs matVecMul at h0
        simp only [Fin.sum_univ_one, Fin.sum_univ_two, Matrix.mul_apply,
          Matrix.transpose_apply] at h0
        norm_num at h0
        funext i
        fin_cases i
        simp [h0]
      · rintro rfl
        funext i
        fin_cases i
        rw [hSQ_eq, hy_eq]
        unfold ridgeNormalRhs matVecMul
        simp only [Fin.sum_univ_one, Fin.sum_univ_two, Matrix.mul_apply,
          Matrix.transpose_apply]
        norm_num
    refine ⟨hWq_ne, hSQ_S32, ?_, ?_, ?_⟩
    · intro lam hlam
      have h5lam_pos : 0 < 5 + lam := by linarith
      have h5lam_ne : 5 + lam ≠ 0 := ne_of_gt h5lam_pos
      have h59lam_pos : 0 < (5 : ℝ) / 9 + lam := by linarith
      have hdet_pos : 0 < 4 + 6 * lam + lam ^ 2 := by nlinarith
      have hdet_ne : 4 + 6 * lam + lam ^ 2 ≠ 0 := ne_of_gt hdet_pos
      have h01_ne : (0 : Fin 2) ≠ (1 : Fin 2) := by decide
      have h10_ne : (1 : Fin 2) ≠ (0 : Fin 2) := by decide
      let w32Sol : Fin 2 → ℝ := ![5 / (5 + lam), 0]
      let detQ : ℝ := 4 + 6 * lam + lam ^ 2
      let wqSol : Fin 2 → ℝ := ![(4 + 5 * lam) / detQ, (-lam) / detQ]
      let θBehSol : Fin 1 → ℝ := ![5 / (5 + lam)]
      have hw32_iff : ∀ w : Fin 2 → ℝ,
          matVecMul (ridgeNormalMat Wtrain lam) w = ridgeNormalRhs Wtrain yTrain ↔
            w = w32Sol := by
        intro w
        constructor
        · intro hsol
          have h0 := congr_fun hsol 0
          have h1 := congr_fun hsol 1
          rw [hy_eq] at h0 h1
          unfold ridgeNormalRhs ridgeNormalMat matVecMul at h0 h1
          dsimp [Wtrain] at h0 h1
          simp only [Fin.sum_univ_two, Matrix.add_apply, Matrix.mul_apply,
            Matrix.transpose_apply, Matrix.smul_apply, Matrix.one_apply,
            smul_eq_mul, h01_ne, h10_ne, ↓reduceIte,
            Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons] at h0 h1
          have heq0 : (5 + lam) * w 0 = 5 := by linear_combination h0
          have heq1 : ((5 : ℝ) / 9 + lam) * w 1 = 0 := by linear_combination h1
          have hw0 : w 0 = 5 / (5 + lam) := by
            rw [eq_div_iff h5lam_ne, mul_comm]
            exact heq0
          have hw1 : w 1 = 0 :=
            (mul_eq_zero.mp heq1).resolve_left (ne_of_gt h59lam_pos)
          funext i
          fin_cases i
          · simpa [w32Sol] using hw0
          · simpa [w32Sol] using hw1
        · rintro rfl
          funext i
          fin_cases i
          · rw [hy_eq]
            unfold ridgeNormalRhs ridgeNormalMat matVecMul
            dsimp [Wtrain, w32Sol]
            simp only [Fin.sum_univ_two, Matrix.add_apply, Matrix.mul_apply,
              Matrix.transpose_apply, Matrix.smul_apply, Matrix.one_apply,
              smul_eq_mul, h01_ne, h10_ne, ↓reduceIte,
              Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons]
            field_simp [h5lam_ne]
            ring
          · change matVecMul (ridgeNormalMat Wtrain lam) w32Sol 1 =
              ridgeNormalRhs Wtrain yTrain 1
            rw [hy_eq]
            unfold ridgeNormalRhs ridgeNormalMat matVecMul
            dsimp [Wtrain, w32Sol]
            simp only [Fin.sum_univ_two, Matrix.add_apply, Matrix.mul_apply,
              Matrix.transpose_apply, Matrix.smul_apply, Matrix.one_apply,
              smul_eq_mul, h01_ne, h10_ne, ↓reduceIte,
              Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons]
            ring
      have hwq_iff : ∀ w : Fin 2 → ℝ,
          matVecMul (ridgeNormalMat WtrainQ lam) w = ridgeNormalRhs WtrainQ yTrain ↔
            w = wqSol := by
        intro w
        constructor
        · intro hsol
          have h0 := congr_fun hsol 0
          have h1 := congr_fun hsol 1
          rw [hWq_eq, hy_eq] at h0 h1
          unfold ridgeNormalRhs ridgeNormalMat matVecMul at h0 h1
          simp only [Fin.sum_univ_two, Matrix.add_apply, Matrix.mul_apply,
            Matrix.transpose_apply, Matrix.smul_apply, Matrix.one_apply,
            smul_eq_mul, h01_ne, h10_ne, ↓reduceIte,
            Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons] at h0 h1
          have heq0 : (5 + lam) * w 0 - w 1 = 5 := by linear_combination h0
          have heq1 : -w 0 + (1 + lam) * w 1 = -1 := by linear_combination h1
          have hdet_w0 : detQ * w 0 = 4 + 5 * lam := by
            dsimp [detQ]
            linear_combination (1 + lam) * heq0 + heq1
          have hdet_w1 : detQ * w 1 = -lam := by
            dsimp [detQ]
            linear_combination heq0 + (5 + lam) * heq1
          have hw0 : w 0 = (4 + 5 * lam) / detQ := by
            rw [eq_div_iff hdet_ne, mul_comm]
            exact hdet_w0
          have hw1 : w 1 = (-lam) / detQ := by
            rw [eq_div_iff hdet_ne, mul_comm]
            exact hdet_w1
          funext i
          fin_cases i
          · simpa [wqSol] using hw0
          · simpa [wqSol] using hw1
        · rintro rfl
          funext i
          rw [hWq_eq, hy_eq]
          unfold ridgeNormalRhs ridgeNormalMat matVecMul
          dsimp [wqSol, detQ]
          fin_cases i <;>
            · simp only [Fin.sum_univ_two, Matrix.add_apply, Matrix.mul_apply,
                Matrix.transpose_apply, Matrix.smul_apply, Matrix.one_apply,
                smul_eq_mul, h01_ne, h10_ne, ↓reduceIte,
                Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons]
              field_simp [hdet_ne]
              ring
      have hθ_iff : ∀ θ : Fin 1 → ℝ,
          matVecMul (ridgeNormalMat StrainQ lam) θ = ridgeNormalRhs StrainQ yTrain ↔
            θ = θBehSol := by
        intro θ
        constructor
        · intro hsol
          have h0 := congr_fun hsol 0
          rw [hSQ_eq, hy_eq] at h0
          unfold ridgeNormalRhs ridgeNormalMat matVecMul at h0
          simp only [Fin.sum_univ_one, Fin.sum_univ_two, Matrix.add_apply,
            Matrix.mul_apply, Matrix.transpose_apply, Matrix.smul_apply,
            Matrix.one_apply, smul_eq_mul, ↓reduceIte,
            Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons] at h0
          have heq0 : (5 + lam) * θ 0 = 5 := by linear_combination h0
          have hθ0 : θ 0 = 5 / (5 + lam) := by
            rw [eq_div_iff h5lam_ne, mul_comm]
            exact heq0
          funext i
          fin_cases i
          simpa [θBehSol] using hθ0
        · rintro rfl
          funext i
          fin_cases i
          rw [hSQ_eq, hy_eq]
          unfold ridgeNormalRhs ridgeNormalMat matVecMul
          dsimp [θBehSol]
          simp only [Fin.sum_univ_one, Fin.sum_univ_two, Matrix.add_apply,
            Matrix.mul_apply, Matrix.transpose_apply, Matrix.smul_apply,
            Matrix.one_apply, smul_eq_mul, ↓reduceIte,
            Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons]
          field_simp [h5lam_ne]
          ring
      refine ⟨⟨w32Sol, (hw32_iff w32Sol).mpr rfl, fun w hw => (hw32_iff w).mp hw⟩,
        ⟨wqSol, (hwq_iff wqSol).mpr rfl, fun w hw => (hwq_iff w).mp hw⟩,
        ?_,
        ⟨θBehSol, (hθ_iff θBehSol).mpr rfl, fun θ hθ => (hθ_iff θ).mp hθ⟩,
        ?_⟩
      · intro w32 wq hw32 hwq
        rw [(hw32_iff w32).mp hw32, (hwq_iff wq).mp hwq, hSilent_probe]
        have hdot32 : realVecDot w32Sol wTestSilent = 0 := by
          unfold realVecDot
          rw [Fin.sum_univ_two]
          dsimp [w32Sol, wTestSilent]
          ring
        have hdotQ : realVecDot wqSol wTestSilent = (-lam) / detQ := by
          unfold realVecDot
          rw [Fin.sum_univ_two]
          dsimp [wqSol, wTestSilent]
          ring
        have hq_ne : (-lam) / detQ ≠ 0 :=
          div_ne_zero (neg_ne_zero.mpr (ne_of_gt hlam)) hdet_ne
        dsimp [wTestSilent] at hdot32 hdotQ
        simp only [hdot32, hdotQ, sub_zero]
        exact ⟨by norm_num, sq_pos_of_ne_zero hq_ne, sq_pos_of_ne_zero hq_ne⟩
      · intro θBeh32 θBehQ hθ32 hθQ
        change matVecMul (ridgeNormalMat Strain32 lam) θBeh32 =
          ridgeNormalRhs Strain32 yTrain at hθ32
        change matVecMul (ridgeNormalMat StrainQ lam) θBehQ =
          ridgeNormalRhs StrainQ yTrain at hθQ
        rw [← hSQ_S32] at hθ32
        have h1 : θBeh32 = θBehSol := (hθ_iff θBeh32).mp hθ32
        have h2 : θBehQ = θBehSol := (hθ_iff θBehQ).mp hθQ
        have h_eq : θBehQ = θBeh32 := by rw [h1, h2]
        refine ⟨h_eq, fun _ => by rw [h_eq, sub_self]; norm_num, ?_⟩
        rw [hSilent_probe]
        unfold realVecDot
        rw [Fin.sum_univ_one]
        simp
    · exact ⟨![1], (h_ols_iff ![1]).mpr rfl, fun θ hθ => (h_ols_iff θ).mp hθ⟩
    · intro θBehOls hθ wTest
      rw [(h_ols_iff θBehOls).mp hθ]
      unfold realVecDot
      rw [Fin.sum_univ_one]
      simp

theorem sparse_to_dense_multi_behavior_superposition_and_rank_knee :
    SparseToDenseMultiBehaviorSuperpositionAndRankKneeStmt := by
  refine ⟨?_, ⟨?_, ?_, ?_⟩⟩
  · intro m K o d E D Δs ΔW α η hE hD
    dsimp
    set Δs_dense : Fin m → ℝ := (∑ k : Fin K, α k • Δs k) + η
    have hα_single : (∑ k : Fin K, α k • (Pi.single k (1 : ℝ) : Fin K → ℝ)) = α := by
      funext j
      rw [Finset.sum_apply, Finset.sum_eq_single j]
      · simp [Pi.single_apply]
      · intro k _ hkj
        have hjk : j ≠ k := Ne.symm hkj
        simp [Pi.single_apply, hjk]
      · intro hj
        exact False.elim (hj (Finset.mem_univ j))
    have hE_dense : E Δs_dense = α + E η := by
      dsimp [Δs_dense]
      rw [map_add, map_sum]
      simp_rw [map_smul, hE]
      rw [hα_single]
    have hD_α : D α = ∑ k : Fin K, α k • ΔW k := by
      conv_lhs => rw [← hα_single]
      rw [map_sum]
      simp_rw [map_smul, hD]
    have hDE_dense : D (E Δs_dense) = (∑ k : Fin K, α k • ΔW k) + D (E η) := by
      rw [hE_dense, map_add, hD_α]
    refine ⟨by rw [hE_dense, add_sub_cancel_left],
      by rw [hDE_dense, add_sub_cancel_left], ?_⟩
    intro hη
    exact ⟨by rw [hE_dense, hη, map_zero, add_zero],
      by rw [hDE_dense, hη, map_zero, map_zero, add_zero]⟩
  · intro m B r U A C _hr hU hA
    have h_frob_eq :
        (∑ i : Fin m, ∑ b : Fin B, (U i b - (A * C) i b) ^ 2) =
          frobInner (U - A * C) (U - A * C) := by
      rw [← w7FrobInner_eq_sum_sq (U - A * C)]
      simp only [Matrix.sub_apply]
    rw [h_frob_eq]
    have hU_norm : frobInner U U = (B : ℝ) := by
      rw [w7FrobInner_trace_eq, hU, w7Trace_one]
    have hA_norm : frobInner A A = (r : ℝ) := by
      rw [w7FrobInner_trace_eq, hA, w7Trace_one]
    have hUA_le : frobInner (Aᵀ * U) (Aᵀ * U) ≤ (r : ℝ) := by
      have h1 := w7OrthProjFrobEq U A hU
      have hnn := w7FrobInner_nonneg (A - U * (Uᵀ * A))
      have htr : frobInner (Aᵀ * U) (Aᵀ * U) = frobInner (Uᵀ * A) (Uᵀ * A) := by
        have ht : (Uᵀ * A)ᵀ = Aᵀ * U := by
          rw [Matrix.transpose_mul, Matrix.transpose_transpose]
        rw [← ht, w7FrobInner_transpose]
      rw [hA_norm, ← htr] at h1
      linarith [h1, hnn]
    set R₁ := U - A * (Aᵀ * U)
    set R₂ := A * (Aᵀ * U - C)
    have hR₁_norm : frobInner R₁ R₁ = (B : ℝ) - frobInner (Aᵀ * U) (Aᵀ * U) := by
      dsimp [R₁]
      rw [w7OrthProjFrobEq A U hA, hU_norm]
    have hR_orth : frobInner R₁ R₂ = 0 := by
      dsimp [R₁, R₂]
      rw [w7FrobInner_trace_eq, ← Matrix.mul_assoc, w7OrthProjPerp A U hA,
        Matrix.zero_mul, Matrix.trace_zero]
    have hR_sum : U - A * C = R₁ + R₂ := by
      dsimp [R₁, R₂]
      rw [Matrix.mul_sub]
      abel
    have hR_pyth :
        frobInner (U - A * C) (U - A * C) = frobInner R₁ R₁ + frobInner R₂ R₂ := by
      rw [hR_sum, w7FrobInner_add_sq, hR_orth]
      ring
    have hR₂_nn : 0 ≤ frobInner R₂ R₂ := w7FrobInner_nonneg R₂
    linarith [hR₁_norm, hR_pyth, hR₂_nn, hUA_le]
  · intro m B r U hr hU
    let emb : Fin r → Fin B := fun k => ⟨k.1, lt_of_lt_of_le k.2 hr⟩
    have hemb_inj : ∀ k₁ k₂ : Fin r, emb k₁ = emb k₂ ↔ k₁ = k₂ := by
      intro k₁ k₂
      constructor
      · intro h
        exact Fin.ext (by simpa [emb] using congr_arg Fin.val h)
      · rintro rfl; rfl
    let A : Matrix (Fin m) (Fin r) ℝ := fun i k => U i (emb k)
    let C : Matrix (Fin r) (Fin B) ℝ := Aᵀ * U
    have hAU : ∀ (k : Fin r) (b : Fin B),
        (Aᵀ * U) k b = if emb k = b then (1 : ℝ) else 0 := by
      intro k b
      have hcol : (Aᵀ * U) k b = (Uᵀ * U) (emb k) b := by
        simp only [Matrix.mul_apply, Matrix.transpose_apply, A]
      rw [hcol, hU, Matrix.one_apply]
    have hA_orth : Aᵀ * A = 1 := by
      ext k₁ k₂
      have hcol : (Aᵀ * A) k₁ k₂ = (Aᵀ * U) k₁ (emb k₂) := by
        simp only [Matrix.mul_apply, Matrix.transpose_apply, A]
      rw [hcol, hAU, Matrix.one_apply]
      by_cases hk : k₁ = k₂
      · subst hk; simp
      · have he : emb k₁ ≠ emb k₂ := fun h => hk ((hemb_inj k₁ k₂).mp h)
        simp [hk, he]
    have hAU_norm : frobInner (Aᵀ * U) (Aᵀ * U) = (r : ℝ) := by
      unfold frobInner
      simp_rw [hAU]
      have hrow : ∀ k : Fin r,
          (∑ b : Fin B,
            (if emb k = b then (1 : ℝ) else 0) * (if emb k = b then (1 : ℝ) else 0)) = 1 := by
        intro k
        rw [Finset.sum_eq_single (emb k)]
        · simp
        · intro b _ hbk
          have hkb : emb k ≠ b := Ne.symm hbk
          simp [hkb]
        · intro hk
          exact False.elim (hk (Finset.mem_univ (emb k)))
      simp_rw [hrow, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        nsmul_eq_mul, mul_one]
    have hU_norm : frobInner U U = (B : ℝ) := by
      rw [w7FrobInner_trace_eq, hU, w7Trace_one]
    refine ⟨A, C, hA_orth, ?_⟩
    have h_frob_eq :
        (∑ i : Fin m, ∑ b : Fin B, (U i b - (A * C) i b) ^ 2) =
          frobInner (U - A * (Aᵀ * U)) (U - A * (Aᵀ * U)) := by
      dsimp [C]
      rw [← w7FrobInner_eq_sum_sq (U - A * (Aᵀ * U))]
      simp only [Matrix.sub_apply]
    rw [h_frob_eq, w7OrthProjFrobEq A U hA_orth, hU_norm, hAU_norm]
  · intro m B hBm
    let emb : Fin B → Fin m := fun b => ⟨b.1, lt_of_lt_of_le b.2 hBm⟩
    have hemb_inj : ∀ b₁ b₂ : Fin B, emb b₁ = emb b₂ ↔ b₁ = b₂ := by
      intro b₁ b₂
      constructor
      · intro h
        exact Fin.ext (by simpa [emb] using congr_arg Fin.val h)
      · rintro rfl; rfl
    let U : Matrix (Fin m) (Fin B) ℝ := fun i b => if i = emb b then 1 else 0
    refine ⟨U, ?_⟩
    ext b₁ b₂
    rw [Matrix.mul_apply, Finset.sum_eq_single (emb b₁)]
    · simp only [Matrix.transpose_apply, U, ↓reduceIte, one_mul, hemb_inj,
        Matrix.one_apply]
    · intro i _ hib₁
      simp [Matrix.transpose_apply, U, hib₁]
    · intro hb₁
      exact False.elim (hb₁ (Finset.mem_univ (emb b₁)))

theorem coarse_relabeling_collapse_and_known_quantizer_gallery_separation :
    CoarseRelabelingCollapseAndKnownQuantizerGallerySeparationStmt := by
  refine ⟨?_, ⟨?_, ?_⟩⟩
  · intro K G g i j τ hij hgij hτ0 hτ1
    let p : Fin K → ℝ := fun k => if k = i then 1 else 0
    let q : Fin K → ℝ := fun k =>
      (if k = i then 1 - τ else 0) + (if k = j then τ else 0)
    have hp_nn : ∀ k : Fin K, 0 ≤ p k := by
      intro k
      dsimp [p]
      by_cases h : k = i <;> simp [h]
    have hp_sum : (∑ k : Fin K, p k) = 1 := by
      dsimp [p]
      simp
    have hq_nn : ∀ k : Fin K, 0 ≤ q k := by
      intro k
      dsimp [q]
      refine add_nonneg ?_ ?_
      · by_cases h : k = i
        · rw [if_pos h]; linarith [hτ1]
        · rw [if_neg h]
      · by_cases h : k = j
        · rw [if_pos h]; exact hτ0
        · rw [if_neg h]
    have hq_sum : (∑ k : Fin K, q k) = 1 := by
      dsimp [q]
      rw [Finset.sum_add_distrib]
      simp only [Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
      ring
    have habs_diff : ∀ k : Fin K,
        |p k - q k| = (if k = i then τ else 0) + (if k = j then τ else 0) := by
      intro k
      dsimp [p, q]
      by_cases hki : k = i
      · simp only [hki, hij, ↓reduceIte]
        have h1 : 1 - (1 - τ + 0) = τ := by ring
        rw [h1, abs_of_nonneg hτ0, add_zero]
      · by_cases hkj : k = j
        · have hji : j ≠ i := Ne.symm hij
          simp only [hkj, hji, ↓reduceIte]
          have h1 : 0 - (0 + τ) = -τ := by ring
          rw [h1, abs_neg, abs_of_nonneg hτ0, zero_add]
        · simp only [hki, hkj, ↓reduceIte]
          norm_num
    have hsum_abs : (∑ k : Fin K, |p k - q k|) = 2 * τ := by
      simp_rw [habs_diff]
      rw [Finset.sum_add_distrib]
      simp only [Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
      ring
    have hhalf_tv : ((1 : ℝ) / 2) * (∑ k : Fin K, |p k - q k|) = τ := by
      rw [hsum_abs]
      ring
    have htv_fine : finiteTV p q = τ := by
      unfold finiteTV
      rw [hsum_abs]
      ring
    have hpush_eq : ∀ c : Fin G,
        (∑ k ∈ Finset.univ.filter (fun k : Fin K => g k = c), p k) =
          (∑ k ∈ Finset.univ.filter (fun k : Fin K => g k = c), q k) := by
      intro c
      set S := Finset.univ.filter (fun k : Fin K => g k = c)
      have hpS : (∑ k ∈ S, p k) = if i ∈ S then 1 else 0 := by
        dsimp [p]
        exact Finset.sum_ite_eq' S i (fun _ => (1 : ℝ))
      have hqS : (∑ k ∈ S, q k) =
          (if i ∈ S then 1 - τ else 0) + (if j ∈ S then τ else 0) := by
        dsimp [q]
        rw [Finset.sum_add_distrib,
          Finset.sum_ite_eq' S i (fun _ => 1 - τ),
          Finset.sum_ite_eq' S j (fun _ => τ)]
      have hmem_iff : i ∈ S ↔ j ∈ S := by
        simp only [S, Finset.mem_filter, Finset.mem_univ, true_and, hgij]
      rw [hpS, hqS]
      by_cases hiS : i ∈ S
      · have hjS : j ∈ S := hmem_iff.mp hiS
        simp only [hiS, hjS, ↓reduceIte]
        ring
      · have hjS : j ∉ S := fun hj => hiS (hmem_iff.mpr hj)
        simp only [hiS, hjS, ↓reduceIte, add_zero]
    have hcp_eq : coarsePushforward g p = coarsePushforward g q := by
      funext c
      exact hpush_eq c
    have htv_coarse : finiteTV (coarsePushforward g p) (coarsePushforward g q) = 0 := by
      rw [hcp_eq]
      unfold finiteTV
      simp
    exact ⟨p, q, hp_nn, hp_sum, hq_nn, hq_sum, hhalf_tv, htv_fine, hpush_eq, htv_coarse⟩
  · intro d Δ wStar wOther
    have hself0 :
        realVecNormSq (uniformQuantVec Δ wStar - uniformQuantVec Δ wStar) = 0 := by
      rw [sub_self]
      unfold realVecNormSq
      simp
    refine ⟨hself0, ?_⟩
    intro hne
    set diff := uniformQuantVec Δ wStar - uniformQuantVec Δ wOther
    have hnn : 0 ≤ realVecNormSq diff := w7RealVecNormSq_nonneg diff
    by_contra hnot
    have hz : realVecNormSq diff = 0 := le_antisymm (le_of_not_lt hnot) hnn
    apply hne
    funext k
    have hk0 := (Finset.sum_eq_zero_iff_of_nonneg
      (fun j _ => sq_nonneg (diff j))).mp hz k (Finset.mem_univ k)
    have hsub0 : diff k = 0 := sq_eq_zero_iff.mp hk0
    dsimp [diff] at hsub0
    linarith
  · let Δ : ℝ := 1
    let w₁ : Fin 2 → ℝ := ![(2 : ℝ) / 5, (3 : ℝ) / 5]
    let w₂ : Fin 2 → ℝ := ![1, 3]
    let x : Fin 2 → ℝ := ![2, -1]
    have hq_25 : uniformQuant 1 ((2 : ℝ) / 5) = 0 := by
      rw [w7UniformQuant_eq_of_bounds 1 ((2 : ℝ) / 5) 0 (by norm_num) (by norm_num)]
      norm_num
    have hq_35 : uniformQuant 1 ((3 : ℝ) / 5) = 1 := by
      rw [w7UniformQuant_eq_of_bounds 1 ((3 : ℝ) / 5) 1 (by norm_num) (by norm_num)]
      norm_num
    have hq_1 : uniformQuant 1 1 = 1 := by
      rw [w7UniformQuant_eq_of_bounds 1 1 1 (by norm_num) (by norm_num)]
      norm_num
    have hq_3 : uniformQuant 1 3 = 3 := by
      rw [w7UniformQuant_eq_of_bounds 1 3 3 (by norm_num) (by norm_num)]
      norm_num
    have hqw₁ : uniformQuantVec Δ w₁ = ![0, 1] := by
      funext j
      fin_cases j
      · change uniformQuant 1 ((2 : ℝ) / 5) = 0; exact hq_25
      · change uniformQuant 1 ((3 : ℝ) / 5) = 1; exact hq_35
    have hqw₂ : uniformQuantVec Δ w₂ = ![1, 3] := by
      funext j
      fin_cases j
      · change uniformQuant 1 1 = 1; exact hq_1
      · change uniformQuant 1 3 = 3; exact hq_3
    refine ⟨Δ, w₁, w₂, x, by norm_num [Δ], ?_, ?_, ?_, ?_, ?_, ?_⟩
    · unfold realVecDot
      rw [Fin.sum_univ_two]
      norm_num [w₁, x]
    · unfold realVecDot
      rw [Fin.sum_univ_two]
      norm_num [w₂, x]
    · rw [hqw₁]
      unfold realVecDot
      rw [Fin.sum_univ_two]
      norm_num [x]
    · rw [hqw₁]
      unfold realVecDot
      rw [Fin.sum_univ_two, Fin.sum_univ_two]
      norm_num [w₂, x]
    · rw [sub_self]
      unfold realVecNormSq
      simp
    · rw [hqw₁, hqw₂]
      unfold realVecNormSq
      rw [Fin.sum_univ_two]
      norm_num

end Muat.Extensions

end
