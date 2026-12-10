import Mathlib.LinearAlgebra.Basis.VectorSpace
import Mathlib.LinearAlgebra.Dimension.LinearMap
import Mathlib.Tactic
import MuatExtensions.AddonProofs
import MuatExtensions.FrameworkWave2Proofs
import MuatExtensions.FrameworkWave3Proofs
import MuatExtensions.FrameworkWave4Proofs
import MuatExtensions.FrameworkWave5Spec

noncomputable section

namespace Muat.Extensions

open scoped BigOperators Matrix

private lemma frobInner_nonneg {dout din : ℕ}
    (X : Matrix (Fin dout) (Fin din) ℝ) :
    0 ≤ frobInner X X := by
  unfold frobInner
  refine Finset.sum_nonneg (fun i _ => Finset.sum_nonneg (fun j _ => ?_))
  exact mul_self_nonneg (X i j)

private lemma frobInner_add_sq {dout din : ℕ}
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
    refine Finset.sum_congr rfl (fun j _ => ?_)
    ring
  simp only [Matrix.add_apply]
  rw [Finset.sum_congr rfl (fun i _ => hrow i), Finset.sum_add_distrib,
    Finset.sum_add_distrib, ← Finset.mul_sum]

private lemma frobInner_trace_eq {dout din : ℕ}
    (X Y : Matrix (Fin dout) (Fin din) ℝ) :
    frobInner X Y = Matrix.trace (Xᵀ * Y) := by
  unfold frobInner Matrix.trace
  simp only [Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply]
  exact Finset.sum_comm

private lemma diagMat_transpose {r : ℕ} (s : Fin r → ℝ) :
    (diagMat s)ᵀ = diagMat s := by
  ext i j
  unfold diagMat
  by_cases h : i = j
  · subst h; simp
  · have h2 : j ≠ i := Ne.symm h
    simp [h, h2]

private lemma diagMat_mul_diagMat {r : ℕ} (s t : Fin r → ℝ) :
    diagMat s * diagMat t = diagMat (fun l => s l * t l) := by
  ext i j
  unfold diagMat
  rw [Matrix.mul_apply]
  rw [Finset.sum_eq_single i]
  · by_cases hij : i = j
    · subst hij; simp
    · simp [hij]
  · intro k _ hki
    have hik : i ≠ k := Ne.symm hki
    simp [hik]
  · intro hi
    exact False.elim (hi (Finset.mem_univ i))

private lemma diagMat_ones {r : ℕ} :
    diagMat (fun _ : Fin r => (1 : ℝ)) = 1 := by
  ext i j
  unfold diagMat
  by_cases h : i = j
  · subst h; simp
  · simp [h, Matrix.one_apply]

theorem chunk_splitting_covariance_loss :
    ChunkSplittingCovarianceLossStmt := by
  constructor
  · intro N m d1 d2 dW1 dW2 X1 X2
    have hfull_nn : 0 ≤ fullChunkHNormSq dW1 dW2 X1 X2 :=
      frobInner_nonneg _
    have hdiag_nn : 0 ≤ diagChunkHNormSq dW1 dW2 X1 X2 :=
      add_nonneg (frobInner_nonneg _) (frobInner_nonneg _)
    have hdecomp :
        fullChunkHNormSq dW1 dW2 X1 X2 =
          diagChunkHNormSq dW1 dW2 X1 X2 + 2 * crossChunkCovPairing dW1 dW2 X1 X2 :=
      frobInner_add_sq _ _
    have hcross_tr :
        crossChunkCovPairing dW1 dW2 X1 X2 =
          Matrix.trace (dW1 * (X1ᵀ * X2) * dW2ᵀ) := by
      unfold crossChunkCovPairing chunkLinearOut
      rw [frobInner_trace_eq, Matrix.transpose_mul, Matrix.transpose_transpose]
      simp only [Matrix.mul_assoc]
    refine ⟨hfull_nn, hdiag_nn, hdecomp, ?_, ?_⟩
    · intro hX12
      have hc0 : crossChunkCovPairing dW1 dW2 X1 X2 = 0 := by
        rw [hcross_tr, hX12, Matrix.mul_zero, Matrix.zero_mul, Matrix.trace_zero]
      refine ⟨hc0, ?_⟩
      rw [hdecomp, hc0]
      ring
    · intro hX11 hX22 hX12
      have hc0 : crossChunkCovPairing dW1 dW2 X1 X2 = 0 := by
        rw [hcross_tr, hX12, Matrix.mul_zero, Matrix.zero_mul, Matrix.trace_zero]
      have hd1 : frobInner (chunkLinearOut dW1 X1) (chunkLinearOut dW1 X1) =
          frobInner dW1 dW1 := by
        unfold chunkLinearOut
        rw [frobInner_trace_eq, Matrix.transpose_mul, Matrix.transpose_transpose]
        have h1 : (dW1 * X1ᵀ) * (X1 * dW1ᵀ) = dW1 * (X1ᵀ * X1) * dW1ᵀ := by
          simp only [Matrix.mul_assoc]
        rw [h1, hX11, Matrix.mul_one, Matrix.trace_mul_comm, ← frobInner_trace_eq]
      have hd2 : frobInner (chunkLinearOut dW2 X2) (chunkLinearOut dW2 X2) =
          frobInner dW2 dW2 := by
        unfold chunkLinearOut
        rw [frobInner_trace_eq, Matrix.transpose_mul, Matrix.transpose_transpose]
        have h2 : (dW2 * X2ᵀ) * (X2 * dW2ᵀ) = dW2 * (X2ᵀ * X2) * dW2ᵀ := by
          simp only [Matrix.mul_assoc]
        rw [h2, hX22, Matrix.mul_one, Matrix.trace_mul_comm, ← frobInner_trace_eq]
      rw [hdecomp, hc0]
      unfold diagChunkHNormSq
      rw [hd1, hd2]
      ring
  · intro a ha
    dsimp
    have hpos : 0 < 2 * a ^ 2 := by
      have ha2 : 0 < a ^ 2 := sq_pos_of_ne_zero ha
      linarith
    unfold fullChunkHNormSq diagChunkHNormSq chunkLinearOut frobInner
    simp only [Fin.sum_univ_one, Matrix.add_apply, Matrix.mul_apply, Matrix.transpose_apply]
    refine ⟨by ring, by ring, by ring, by ring, hpos, by ring, by ring⟩

theorem probe_rank_eckart_young_and_anchor_bridge :
    ProbeRankEckartYoungAndAnchorBridgeStmt := by
  refine ⟨?_, ?_, ?_⟩
  · intro d r sigma S hr hScard hnn hmono
    dsimp
    set topR : Finset (Fin d) := Finset.univ.filter (fun i : Fin d => i.1 < r)
    have htop_card : topR.card = r := by
      let emb : Fin r ↪ Fin d :=
        ⟨fun k => ⟨k.1, lt_of_lt_of_le k.2 hr⟩,
         fun u v h => Fin.ext (by simpa using congr_arg Fin.val h)⟩
      have hmap : Finset.map emb Finset.univ = topR := by
        ext i
        simp only [Finset.mem_map, Finset.mem_univ, true_and, topR, Finset.mem_filter]
        constructor
        · rintro ⟨k, rfl⟩
          exact k.2
        · intro hi
          exact ⟨⟨i.1, hi⟩, Fin.ext rfl⟩
      rw [← hmap, Finset.card_map, Finset.card_univ, Fintype.card_fin]
    have hmain : (∑ i ∈ S, (sigma i) ^ 2) ≤ ∑ i ∈ topR, (sigma i) ^ 2 := by
      by_cases h_eq : r = d
      · have htop_univ : topR = Finset.univ := by
          ext i
          simp only [topR, Finset.mem_filter, Finset.mem_univ, true_and, h_eq]
          exact iff_true_intro i.2
        have hS_univ : S = Finset.univ := by
          apply Finset.eq_of_subset_of_card_le (Finset.subset_univ S)
          rw [Finset.card_univ, Fintype.card_fin, hScard, h_eq]
        rw [hS_univ, htop_univ]
      · have hlt : r < d := lt_of_le_of_ne hr h_eq
        let piv : Fin d := ⟨r, hlt⟩
        have hcard_sd : (S \ topR).card = (topR \ S).card := by
          have h1 := Finset.card_sdiff_add_card_inter S topR
          have h2 := Finset.card_sdiff_add_card_inter topR S
          rw [Finset.inter_comm topR S] at h2
          omega
        have hS_split :
            (∑ i ∈ S, (sigma i) ^ 2) =
              (∑ i ∈ S \ topR, (sigma i) ^ 2) + ∑ i ∈ S ∩ topR, (sigma i) ^ 2 := by
          rw [← Finset.sum_union (Finset.disjoint_sdiff_inter S topR),
            Finset.sdiff_union_inter]
        have hT_split :
            (∑ i ∈ topR, (sigma i) ^ 2) =
              (∑ i ∈ topR \ S, (sigma i) ^ 2) + ∑ i ∈ S ∩ topR, (sigma i) ^ 2 := by
          rw [Finset.inter_comm S topR,
            ← Finset.sum_union (Finset.disjoint_sdiff_inter topR S),
            Finset.sdiff_union_inter]
        have hle_left :
            (∑ j ∈ S \ topR, (sigma j) ^ 2) ≤
              ((S \ topR).card : ℝ) * (sigma piv) ^ 2 := by
          have hterm : ∀ j ∈ S \ topR, (sigma j) ^ 2 ≤ (sigma piv) ^ 2 := by
            intro j hj
            simp only [Finset.mem_sdiff, topR, Finset.mem_filter, Finset.mem_univ,
              true_and, not_lt] at hj
            have hpj : piv ≤ j := Fin.le_def.mpr hj.2
            have hsig := hmono piv j hpj
            have hnj := hnn j
            nlinarith
          calc
            (∑ j ∈ S \ topR, (sigma j) ^ 2)
                ≤ ∑ _j ∈ S \ topR, (sigma piv) ^ 2 := Finset.sum_le_sum hterm
            _ = ((S \ topR).card : ℝ) * (sigma piv) ^ 2 := by
                rw [Finset.sum_const, nsmul_eq_mul]
        have hle_right :
            ((topR \ S).card : ℝ) * (sigma piv) ^ 2 ≤
              ∑ i ∈ topR \ S, (sigma i) ^ 2 := by
          have hterm : ∀ i ∈ topR \ S, (sigma piv) ^ 2 ≤ (sigma i) ^ 2 := by
            intro i hi
            simp only [Finset.mem_sdiff, topR, Finset.mem_filter, Finset.mem_univ,
              true_and] at hi
            have hip : i ≤ piv := Fin.le_def.mpr (le_of_lt hi.1)
            have hsig := hmono i piv hip
            have hnp := hnn piv
            nlinarith
          calc
            ((topR \ S).card : ℝ) * (sigma piv) ^ 2
                = ∑ _i ∈ topR \ S, (sigma piv) ^ 2 := by
                  rw [Finset.sum_const, nsmul_eq_mul]
            _ ≤ ∑ i ∈ topR \ S, (sigma i) ^ 2 := Finset.sum_le_sum hterm
        rw [hS_split, hT_split]
        rw [hcard_sd] at hle_left
        linarith
    have hcomp :
        (∑ i ∈ Finset.univ \ topR, (sigma i) ^ 2) ≤
          ∑ i ∈ Finset.univ \ S, (sigma i) ^ 2 := by
      have h1 :
          (∑ i ∈ Finset.univ \ topR, (sigma i) ^ 2) + ∑ i ∈ topR, (sigma i) ^ 2 =
            ∑ i : Fin d, (sigma i) ^ 2 :=
        Finset.sum_sdiff (Finset.subset_univ topR)
      have h2 :
          (∑ i ∈ Finset.univ \ S, (sigma i) ^ 2) + ∑ i ∈ S, (sigma i) ^ 2 =
            ∑ i : Fin d, (sigma i) ^ 2 :=
        Finset.sum_sdiff (Finset.subset_univ S)
      linarith
    exact ⟨htop_card, hmain, hcomp⟩
  · let Qswap : Matrix (Fin 2) (Fin 2) ℝ := ![![0, 1], ![1, 0]]
    let W1 : Matrix (Fin 2) (Fin 2) ℝ := ![![1, 0], ![0, 2]]
    let W2 : Matrix (Fin 1) (Fin 2) ℝ := ![![1, 1]]
    let Uprobe : Matrix (Fin 2) (Fin 1) ℝ := ![![1], ![0]]
    change Qswapᵀ * Qswap = 1 ∧
      Qswap * Qswapᵀ = 1 ∧
      (∀ X : Matrix (Fin 2) (Fin 1) ℝ,
        (W2 * Qswapᵀ) * ((Qswap * W1) * X) = W2 * (W1 * X)) ∧
      (Qswap * W1) * Uprobe ≠ W1 * Uprobe
    have hQ1 : Qswapᵀ * Qswap = 1 := by
      ext i j
      fin_cases i <;> fin_cases j <;>
        simp [Qswap, Matrix.mul_apply, Fin.sum_univ_two]
    have hQ2 : Qswap * Qswapᵀ = 1 := by
      ext i j
      fin_cases i <;> fin_cases j <;>
        simp [Qswap, Matrix.mul_apply, Fin.sum_univ_two]
    refine ⟨hQ1, hQ2, ?_, ?_⟩
    · intro X
      calc
        (W2 * Qswapᵀ) * ((Qswap * W1) * X)
            = (W2 * (Qswapᵀ * Qswap)) * (W1 * X) := by
              simp only [Matrix.mul_assoc]
        _ = W2 * (W1 * X) := by rw [hQ1, Matrix.mul_one]
    · intro h_eq
      have h00 := congr_fun (congr_fun h_eq 0) 0
      simp [Qswap, W1, Uprobe, Matrix.mul_apply, Fin.sum_univ_two] at h00
  · intro m d dout W1 W2 Q Xanc Ranc hQtQ _hQQt hR
    dsimp
    have hB : ((Q * W1) * Xanc) * Ranc = Q := by
      calc
        ((Q * W1) * Xanc) * Ranc = Q * ((W1 * Xanc) * Ranc) := by
          simp only [Matrix.mul_assoc]
        _ = Q := by rw [hR, Matrix.mul_one]
    refine ⟨?_, hB, ?_, ?_⟩
    · intro X
      calc
        (W2 * Qᵀ) * ((Q * W1) * X) = W2 * (Qᵀ * Q) * (W1 * X) := by
          simp only [Matrix.mul_assoc]
        _ = W2 * (W1 * X) := by rw [hQtQ, Matrix.mul_one]
    · rw [hB, ← Matrix.mul_assoc, hQtQ, Matrix.one_mul]
    · rw [hB, Matrix.mul_assoc, hQtQ, Matrix.mul_one]

theorem alphaedit_nullspace_capacity_wall :
    AlphaEditNullspaceCapacityWallStmt := by
  refine ⟨⟨?_, ?_⟩, ?_, ?_⟩
  · intro m d p M P Hprot hP
    rw [Matrix.mul_assoc, hP, Matrix.mul_zero]
  · intro d p w hProt c hPerp hw
    have hdot :
        realVecDot w (fun k => (∑ j : Fin p, c j * hProt j k) + hPerp k) =
          realVecDot w hPerp := by
      unfold realVecDot
      have h1 :
          (∑ k : Fin d, w k * ((∑ j : Fin p, c j * hProt j k) + hPerp k)) =
            (∑ k : Fin d, ∑ j : Fin p, c j * (w k * hProt j k)) +
              ∑ k : Fin d, w k * hPerp k := by
        rw [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl (fun k _ => ?_)
        rw [mul_add, Finset.mul_sum]
        congr 1
        refine Finset.sum_congr rfl (fun j _ => by ring)
      rw [h1, Finset.sum_comm]
      have hz : (∑ j : Fin p, ∑ k : Fin d, c j * (w k * hProt j k)) = 0 := by
        refine Finset.sum_eq_zero (fun j _ => ?_)
        rw [← Finset.mul_sum]
        have hj := hw j
        unfold realVecDot at hj
        rw [hj, mul_zero]
      rw [hz, zero_add]
    have hcs : (realVecDot w hPerp) ^ 2 ≤ realVecNormSq w * realVecNormSq hPerp := by
      have hlag :
          2 * (realVecNormSq w * realVecNormSq hPerp - (realVecDot w hPerp) ^ 2) =
            ∑ i : Fin d, ∑ j : Fin d, (w i * hPerp j - w j * hPerp i) ^ 2 := by
        unfold realVecNormSq realVecDot
        have hrhs :
            (∑ i : Fin d, ∑ j : Fin d, (w i * hPerp j - w j * hPerp i) ^ 2) =
              (∑ i : Fin d, ∑ j : Fin d, (w i) ^ 2 * (hPerp j) ^ 2) +
              (∑ i : Fin d, ∑ j : Fin d, (w j) ^ 2 * (hPerp i) ^ 2) -
              2 * (∑ i : Fin d, ∑ j : Fin d, (w i * hPerp i) * (w j * hPerp j)) := by
          have h_inner : ∀ i : Fin d,
              (∑ j : Fin d, (w i * hPerp j - w j * hPerp i) ^ 2) =
                (∑ j : Fin d, (w i) ^ 2 * (hPerp j) ^ 2) +
                (∑ j : Fin d, (w j) ^ 2 * (hPerp i) ^ 2) -
                2 * (∑ j : Fin d, (w i * hPerp i) * (w j * hPerp j)) := by
            intro i
            rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
            refine Finset.sum_congr rfl (fun j _ => by ring)
          rw [Finset.sum_congr rfl (fun i _ => h_inner i), Finset.sum_sub_distrib,
            Finset.sum_add_distrib, ← Finset.mul_sum]
        have hp1 :
            (∑ i : Fin d, ∑ j : Fin d, (w i) ^ 2 * (hPerp j) ^ 2) =
              (∑ i : Fin d, (w i) ^ 2) * (∑ j : Fin d, (hPerp j) ^ 2) := by
          rw [Finset.sum_mul]
          refine Finset.sum_congr rfl (fun i _ => (Finset.mul_sum _ _ _).symm)
        have hp2 :
            (∑ i : Fin d, ∑ j : Fin d, (w j) ^ 2 * (hPerp i) ^ 2) =
              (∑ i : Fin d, (w i) ^ 2) * (∑ j : Fin d, (hPerp j) ^ 2) := by
          rw [Finset.sum_comm]
          have hcomm :
              (∑ j : Fin d, ∑ i : Fin d, (w j) ^ 2 * (hPerp i) ^ 2) =
                (∑ j : Fin d, (w j) ^ 2) * (∑ i : Fin d, (hPerp i) ^ 2) := by
            rw [Finset.sum_mul]
            refine Finset.sum_congr rfl (fun j _ => (Finset.mul_sum _ _ _).symm)
          exact hcomm
        have hp3 :
            (∑ i : Fin d, ∑ j : Fin d, (w i * hPerp i) * (w j * hPerp j)) =
              (∑ i : Fin d, w i * hPerp i) ^ 2 := by
          rw [sq, Finset.sum_mul]
          refine Finset.sum_congr rfl (fun i _ => (Finset.mul_sum _ _ _).symm)
        rw [hrhs, hp1, hp2, hp3]
        ring
      have hsum_nn :
          0 ≤ ∑ i : Fin d, ∑ j : Fin d, (w i * hPerp j - w j * hPerp i) ^ 2 :=
        Finset.sum_nonneg (fun i _ => Finset.sum_nonneg (fun j _ => sq_nonneg _))
      linarith
    exact ⟨hdot, hcs⟩
  · intro d p B hProt hTgt hLin
    have hcore :
        (∀ y : Fin B → ℝ,
          ∃ w : Fin d → ℝ,
            (∀ j : Fin p, realVecDot w (hProt j) = 0) ∧
            (∀ b : Fin B, realVecDot w (hTgt b) = y b)) →
        p + B ≤ d := by
      intro hSurj
      let Smap : (Fin p → ℝ) →ₗ[ℝ] (Fin d → ℝ) :=
        { toFun := fun c k => ∑ j : Fin p, c j * hProt j k
          map_add' := fun c1 c2 => by
            funext k
            simp only [Pi.add_apply, add_mul, Finset.sum_add_distrib]
          map_smul' := fun r c => by
            funext k
            simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply, Finset.mul_sum,
              mul_assoc] }
      let Tprot : (Fin d → ℝ) →ₗ[ℝ] (Fin p → ℝ) :=
        { toFun := fun w j => realVecDot w (hProt j)
          map_add' := fun w1 w2 => by
            funext j
            unfold realVecDot
            simp only [Pi.add_apply, add_mul, Finset.sum_add_distrib]
          map_smul' := fun r w => by
            funext j
            unfold realVecDot
            simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply, Finset.mul_sum,
              mul_assoc] }
      have hkerS : LinearMap.ker Smap = ⊥ := by
        rw [Submodule.eq_bot_iff]
        intro c hc
        rw [LinearMap.mem_ker] at hc
        have hlin_iff := Fintype.linearIndependent_iff.mp hLin c
        have hsum_zero : (∑ j : Fin p, c j • hProt j) = 0 := by
          funext k
          have hck := congr_fun hc k
          simpa [Smap] using hck
        funext j
        exact hlin_iff hsum_zero j
      have hrkS : Module.finrank ℝ (LinearMap.range Smap) = p := by
        have hrn := LinearMap.finrank_range_add_finrank_ker Smap
        rw [hkerS, finrank_bot, add_zero, Module.finrank_pi (R := ℝ),
          Fintype.card_fin] at hrn
        exact hrn
      have hinf_bot : LinearMap.range Smap ⊓ LinearMap.ker Tprot = ⊥ := by
        rw [Submodule.eq_bot_iff]
        rintro v ⟨⟨c, rfl⟩, hv_ker⟩
        simp only [SetLike.mem_coe, LinearMap.mem_ker] at hv_ker
        have hv_sq : (∑ k : Fin d, (Smap c k) ^ 2) = 0 := by
          have h1 :
              (∑ k : Fin d, (Smap c k) ^ 2) =
                ∑ j : Fin p, c j * realVecDot (Smap c) (hProt j) := by
            unfold realVecDot
            calc
              (∑ k : Fin d, (Smap c k) ^ 2)
                  = ∑ k : Fin d, Smap c k * (∑ j : Fin p, c j * hProt j k) := by
                    refine Finset.sum_congr rfl (fun k _ => ?_)
                    rw [sq]; rfl
              _ = ∑ k : Fin d, ∑ j : Fin p, c j * (Smap c k * hProt j k) := by
                    refine Finset.sum_congr rfl (fun k _ => ?_)
                    rw [Finset.mul_sum]
                    refine Finset.sum_congr rfl (fun j _ => by ring)
              _ = ∑ j : Fin p, ∑ k : Fin d, c j * (Smap c k * hProt j k) :=
                    Finset.sum_comm
              _ = ∑ j : Fin p, c j * ∑ k : Fin d, Smap c k * hProt j k := by
                    refine Finset.sum_congr rfl (fun j _ => (Finset.mul_sum _ _ _).symm)
          rw [h1]
          refine Finset.sum_eq_zero (fun j _ => ?_)
          have hj := congr_fun hv_ker j
          dsimp [Tprot] at hj
          rw [hj, mul_zero]
        funext k
        have hnn_all : ∀ i ∈ (Finset.univ : Finset (Fin d)), 0 ≤ (Smap c i) ^ 2 :=
          fun i _ => sq_nonneg _
        have hk0 := (Finset.sum_eq_zero_iff_of_nonneg hnn_all).mp hv_sq k
          (Finset.mem_univ k)
        exact sq_eq_zero_iff.mp hk0
      let Emap : LinearMap.ker Tprot →ₗ[ℝ] (Fin B → ℝ) :=
        { toFun := fun w b => realVecDot w.1 (hTgt b)
          map_add' := fun w1 w2 => by
            funext b
            unfold realVecDot
            simp only [Submodule.coe_add, Pi.add_apply, add_mul, Finset.sum_add_distrib]
          map_smul' := fun r w => by
            funext b
            unfold realVecDot
            simp only [SetLike.val_smul, Pi.smul_apply, smul_eq_mul, RingHom.id_apply,
              Finset.mul_sum, mul_assoc] }
      have hE_top : LinearMap.range Emap = ⊤ := by
        rw [LinearMap.range_eq_top]
        intro y
        rcases hSurj y with ⟨w, hw_prot, hw_tgt⟩
        have hw_ker : w ∈ LinearMap.ker Tprot := by
          rw [LinearMap.mem_ker]
          funext j
          exact hw_prot j
        refine ⟨⟨w, hw_ker⟩, ?_⟩
        funext b
        exact hw_tgt b
      have hrkB : B ≤ Module.finrank ℝ (LinearMap.ker Tprot) := by
        have hle := LinearMap.finrank_range_le Emap
        rw [hE_top, finrank_top, Module.finrank_pi (R := ℝ), Fintype.card_fin] at hle
        exact hle
      have hsup := Submodule.finrank_sup_add_finrank_inf_eq
        (LinearMap.range Smap) (LinearMap.ker Tprot)
      rw [hinf_bot, finrank_bot, add_zero, hrkS] at hsup
      have hsup_le := Submodule.finrank_le (LinearMap.range Smap ⊔ LinearMap.ker Tprot)
      rw [Module.finrank_pi (R := ℝ), Fintype.card_fin] at hsup_le
      omega
    refine ⟨hcore, ?_⟩
    intro hlt
    by_contra h_not
    push_neg at h_not
    have hle := hcore h_not
    omega
  · dsimp
    let hP1 : Fin 1 → Fin 2 → ℝ := ![![1, 0]]
    have hli : LinearIndependent ℝ hP1 := by
      rw [Fintype.linearIndependent_iff]
      intro c hc j
      fin_cases j
      have h0 := congr_fun hc 0
      simp [hP1, Fin.sum_univ_one] at h0
      exact h0
    refine ⟨hli, ?_, ?_⟩
    · intro w hw
      unfold realVecDot at hw ⊢
      rw [Fin.sum_univ_two] at hw
      simp [hP1] at hw
      rw [Fin.sum_univ_two, Fin.sum_univ_two]
      simp [hw]
    · intro lam hlam
      have hdiff :
          realVecDot (![1 / (2 + lam), 0] : Fin 2 → ℝ) (![1, 1] : Fin 2 → ℝ) -
            realVecDot (![1 / (2 + lam), 0] : Fin 2 → ℝ) (![0, 1] : Fin 2 → ℝ) =
          1 / (2 + lam) := by
        unfold realVecDot
        rw [Fin.sum_univ_two, Fin.sum_univ_two]
        simp
      refine ⟨hdiff, ?_⟩
      rw [hdiff]
      positivity

theorem width_invariant_spectral_damping :
    WidthInvariantSpectralDampingStmt := by
  refine ⟨?_, ?_, ?_⟩
  · intro m d c H alpha dY lam
    have hint :
        (Hᵀ * H + lam • (1 : Matrix (Fin d) (Fin d) ℝ)) * Hᵀ =
          Hᵀ * (H * Hᵀ + lam • (1 : Matrix (Fin m) (Fin m) ℝ)) := by
      rw [Matrix.add_mul, Matrix.mul_add, Matrix.mul_assoc, Matrix.smul_mul,
        Matrix.mul_smul, Matrix.one_mul, Matrix.mul_one]
    refine ⟨hint, ?_⟩
    intro hdual
    constructor
    · rw [← Matrix.mul_assoc, hint, Matrix.mul_assoc, hdual]
    · have h1 : (H * Hᵀ) * alpha + lam • alpha = dY := by
        simpa [Matrix.add_mul, Matrix.smul_mul, Matrix.one_mul] using hdual
      rw [← Matrix.mul_assoc]
      ext t j
      have htj := congr_fun (congr_fun h1 t) j
      simp only [Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply,
        smul_eq_mul] at htj ⊢
      linarith
  · intro m d k H w b lam0 lamB hk hlam0 _hlamB
    have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr (lt_of_lt_of_le Nat.zero_lt_one hk)
    have hk_ne : (k : ℝ) ≠ 0 := ne_of_gt hk_pos
    have hk_nn : (0 : ℝ) ≤ (k : ℝ) := le_of_lt hk_pos
    refine ⟨?_, ?_, ?_⟩
    · intro t
      congr 1
      unfold cloneFeatureMat scaleClonedWeightVec
      rw [Fintype.sum_prod_type]
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl (fun j _ => ?_)
      calc
        (k : ℝ) * (H t j * (w j / (k : ℝ)))
            = H t j * ((w j / (k : ℝ)) * (k : ℝ)) := by ring
        _ = H t j * w j := by rw [div_mul_cancel₀ _ hk_ne]
    · ext t s
      unfold dualBiasRidgeKernel cloneFeatureMat
      congr 1
      rw [Fintype.sum_prod_type]
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      exact mul_div_mul_left (∑ x : Fin d, H t x * H s x) lam0 hk_ne
    · ext t s
      unfold dualBiasRidgeKernel isoCloneFeatureMat
      congr 1
      congr 1
      rw [Fintype.sum_prod_type]
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      have hsq : Real.sqrt (k : ℝ) * Real.sqrt (k : ℝ) = (k : ℝ) :=
        Real.mul_self_sqrt hk_nn
      have hterm :
          ∀ j : Fin d,
            (H t j / Real.sqrt (k : ℝ)) * (H s j / Real.sqrt (k : ℝ)) =
              (H t j * H s j) / (k : ℝ) := by
        intro j
        rw [div_mul_div_comm, hsq]
      simp_rw [hterm, ← Finset.sum_div]
      field_simp [hk_ne]
  · intro k lam0 lamB delta hk hlam0 hlamB hdelta
    let H1 : Matrix (Fin 1) (Fin 1) ℝ := fun _ _ => 1
    have hgBase : dualBiasRidgeKernel H1 lam0 lamB 0 0 = 1 / lam0 + 1 / lamB := by
      unfold dualBiasRidgeKernel
      simp [H1, Fin.sum_univ_one]
    have hgUn :
        dualBiasRidgeKernel (cloneFeatureMat k H1) lam0 lamB 0 0 =
          (k : ℝ) / lam0 + 1 / lamB := by
      unfold dualBiasRidgeKernel cloneFeatureMat
      rw [Fintype.sum_prod_type]
      simp [H1, Fin.sum_univ_one]
    change dualBiasRidgeKernel H1 lam0 lamB 0 0 ≠
        dualBiasRidgeKernel (cloneFeatureMat k H1) lam0 lamB 0 0 ∧
      (dualBiasRidgeKernel (cloneFeatureMat k H1) lam0 lamB 0 0 /
        (dualBiasRidgeKernel (cloneFeatureMat k H1) lam0 lamB 0 0 + 1)) * delta ≠
      (dualBiasRidgeKernel H1 lam0 lamB 0 0 /
        (dualBiasRidgeKernel H1 lam0 lamB 0 0 + 1)) * delta
    rw [hgBase, hgUn]
    have hk2 : (2 : ℝ) ≤ (k : ℝ) := Nat.ofNat_le_cast.mpr hk
    set g1 : ℝ := 1 / lam0 + 1 / lamB
    set g2 : ℝ := (k : ℝ) / lam0 + 1 / lamB
    have hdiff : g2 - g1 = ((k : ℝ) - 1) / lam0 := by
      dsimp [g1, g2]
      ring
    have hpos_diff : 0 < ((k : ℝ) - 1) / lam0 :=
      div_pos (by linarith) hlam0
    have hg12 : g1 < g2 := by
      rw [← sub_pos, hdiff]
      exact hpos_diff
    have hne_g : g1 ≠ g2 := ne_of_lt hg12
    refine ⟨hne_g, ?_⟩
    have hg1_pos : 0 < g1 := add_pos (div_pos one_pos hlam0) (div_pos one_pos hlamB)
    have hg2_pos : 0 < g2 := lt_trans hg1_pos hg12
    intro h_eq
    have hfrac_eq : g2 / (g2 + 1) = g1 / (g1 + 1) :=
      mul_right_cancel₀ hdelta h_eq
    have h1n : g1 + 1 ≠ 0 := ne_of_gt (add_pos hg1_pos one_pos)
    have h2n : g2 + 1 ≠ 0 := ne_of_gt (add_pos hg2_pos one_pos)
    rw [div_eq_div_iff h2n h1n] at hfrac_eq
    have h_imp : g2 = g1 := by linear_combination hfrac_eq
    exact hne_g h_imp.symm

theorem residual_span_rank_and_balanced_lora_gauge :
    ResidualSpanRankAndBalancedLoRAGaugeStmt := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro m r d N B A H dYreq
    have hrk : Module.finrank ℝ (matrixRowSpan ((B * A) * H)) ≤ r := by
      let L : (Fin r → ℝ) →ₗ[ℝ] (Fin N → ℝ) :=
        { toFun := fun c t => ∑ l : Fin r, c l * (A * H) l t
          map_add' := fun c1 c2 => by
            funext t
            simp only [Pi.add_apply, add_mul, Finset.sum_add_distrib]
          map_smul' := fun a c => by
            funext t
            simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply, Finset.mul_sum,
              mul_assoc] }
      have hsub : matrixRowSpan ((B * A) * H) ≤ LinearMap.range L := by
        unfold matrixRowSpan
        rw [Submodule.span_le]
        rintro y ⟨i, rfl⟩
        refine ⟨fun l => B i l, ?_⟩
        funext t
        rw [Matrix.mul_assoc]
        simp [L, Matrix.mul_apply]
      have h1 : Module.finrank ℝ (matrixRowSpan ((B * A) * H)) ≤
          Module.finrank ℝ (LinearMap.range L) :=
        Submodule.finrank_mono hsub
      have h2 : Module.finrank ℝ (LinearMap.range L) ≤
          Module.finrank ℝ (Fin r → ℝ) :=
        LinearMap.finrank_range_le L
      rw [Module.finrank_pi (R := ℝ), Fintype.card_fin] at h2
      exact le_trans h1 h2
    refine ⟨hrk, ?_⟩
    intro hlt h_eq
    rw [h_eq] at hrk
    omega
  · intro m r d B A s hs
    dsimp
    have hinv_diag :
        diagMat s * diagMat (fun l => (s l)⁻¹) = 1 := by
      rw [diagMat_mul_diagMat]
      have h1 : (fun l : Fin r => s l * (s l)⁻¹) = fun _ => (1 : ℝ) := by
        funext l
        exact mul_inv_cancel₀ (ne_of_gt (hs l))
      rw [h1, diagMat_ones]
    have hprod : (B * diagMat s) * (diagMat (fun l => (s l)⁻¹) * A) = B * A := by
      calc
        (B * diagMat s) * (diagMat (fun l => (s l)⁻¹) * A)
            = B * (diagMat s * diagMat (fun l => (s l)⁻¹)) * A := by
              simp only [Matrix.mul_assoc]
        _ = B * A := by rw [hinv_diag, Matrix.mul_one]
    have havg :
        (((1 : ℝ) / 2) • (B + B * diagMat s)) *
          (((1 : ℝ) / 2) • (A + diagMat (fun l => (s l)⁻¹) * A)) =
        B * diagMat (fun l => 1 + (s l - 1) ^ 2 / (4 * s l)) * A := by
      have hB_fac : B + B * diagMat s = B * diagMat (fun l => 1 + s l) := by
        nth_rw 1 [← Matrix.mul_one B, ← diagMat_ones]
        rw [← Matrix.mul_add]
        congr 1
        ext i j
        unfold diagMat
        by_cases hij : i = j
        · subst hij; simp
        · simp [hij]
      have hA_fac :
          A + diagMat (fun l => (s l)⁻¹) * A =
            diagMat (fun l => 1 + (s l)⁻¹) * A := by
        nth_rw 1 [← Matrix.one_mul A, ← diagMat_ones]
        rw [← Matrix.add_mul]
        congr 1
        ext i j
        unfold diagMat
        by_cases hij : i = j
        · subst hij; simp
        · simp [hij]
      rw [hB_fac, hA_fac, Matrix.smul_mul, Matrix.mul_smul, smul_smul]
      calc
        (((1 : ℝ) / 2 * ((1 : ℝ) / 2)) •
            ((B * diagMat (fun l => 1 + s l)) *
              (diagMat (fun l => 1 + (s l)⁻¹) * A)))
            = B * (((1 : ℝ) / 4) •
                (diagMat (fun l => 1 + s l) * diagMat (fun l => 1 + (s l)⁻¹))) * A := by
              have hquarter : (1 : ℝ) / 2 * ((1 : ℝ) / 2) = (1 : ℝ) / 4 := by norm_num
              rw [hquarter]
              simp only [Matrix.mul_assoc, Matrix.mul_smul, Matrix.smul_mul]
        _ = B * diagMat (fun l => 1 + (s l - 1) ^ 2 / (4 * s l)) * A := by
              congr 2
              rw [diagMat_mul_diagMat]
              ext i j
              simp only [Matrix.smul_apply, smul_eq_mul, diagMat]
              by_cases hij : i = j
              · subst hij
                simp only [↓reduceIte]
                have hne : s i ≠ 0 := ne_of_gt (hs i)
                field_simp [hne]
                ring
              · simp [hij]
    refine ⟨hprod, havg, ?_⟩
    intro l hsl
    have hnum : 0 < (s l - 1) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hsl)
    have hden : 0 < 4 * s l := by linarith [hs l]
    have hquot : 0 < (s l - 1) ^ 2 / (4 * s l) := div_pos hnum hden
    linarith
  · intro m r d B A sigma s hsig hs hBB hAA
    dsimp
    have hlhs :
        (B * diagMat s)ᵀ * (B * diagMat s) =
          diagMat (fun l => s l * (sigma l * s l)) := by
      rw [Matrix.transpose_mul, diagMat_transpose]
      calc
        (diagMat s * Bᵀ) * (B * diagMat s)
            = diagMat s * (Bᵀ * B) * diagMat s := by simp only [Matrix.mul_assoc]
        _ = diagMat s * diagMat sigma * diagMat s := by rw [hBB]
        _ = diagMat (fun l => s l * (sigma l * s l)) := by
              rw [diagMat_mul_diagMat, diagMat_mul_diagMat]
              apply congr_arg diagMat; funext l; ring
    have hrhs :
        (diagMat (fun l => (s l)⁻¹) * A) * (diagMat (fun l => (s l)⁻¹) * A)ᵀ =
          diagMat (fun l => (s l)⁻¹ * (sigma l * (s l)⁻¹)) := by
      rw [Matrix.transpose_mul, diagMat_transpose]
      calc
        (diagMat (fun l => (s l)⁻¹) * A) * (Aᵀ * diagMat (fun l => (s l)⁻¹))
            = diagMat (fun l => (s l)⁻¹) * (A * Aᵀ) * diagMat (fun l => (s l)⁻¹) := by
              simp only [Matrix.mul_assoc]
        _ = diagMat (fun l => (s l)⁻¹) * diagMat sigma *
              diagMat (fun l => (s l)⁻¹) := by rw [hAA]
        _ = diagMat (fun l => (s l)⁻¹ * (sigma l * (s l)⁻¹)) := by
              rw [diagMat_mul_diagMat, diagMat_mul_diagMat]
              apply congr_arg diagMat; funext l; ring
    rw [hlhs, hrhs]
    constructor
    · intro h_eq l
      have hll := congr_fun (congr_fun h_eq l) l
      simp only [diagMat, ↓reduceIte] at hll
      have hs_ne : s l ≠ 0 := ne_of_gt (hs l)
      have hsig_pos := hsig l
      have hs_pos := hs l
      have h4 : (s l) ^ 4 * sigma l = sigma l := by
        field_simp [hs_ne] at hll
        nlinarith
      have h4_one : (s l) ^ 4 = 1 := by
        apply mul_right_cancel₀ (ne_of_gt hsig_pos)
        linarith
      have hfac : (s l - 1) * ((s l + 1) * ((s l) ^ 2 + 1)) = 0 := by
        nlinarith
      have hpos_r : 0 < (s l + 1) * ((s l) ^ 2 + 1) := by positivity
      have hsub0 : s l - 1 = 0 :=
        (mul_eq_zero.mp hfac).resolve_right (ne_of_gt hpos_r)
      linarith
    · intro hall
      apply congr_arg diagMat
      funext l
      rw [hall l]
      simp
  · intro sigma0 hsig0
    dsimp
    have hsq : Real.sqrt sigma0 * Real.sqrt sigma0 = sigma0 :=
      Real.mul_self_sqrt (le_of_lt hsig0)
    let B1 : Matrix (Fin 1) (Fin 1) ℝ := fun _ _ => Real.sqrt sigma0
    have hB1 : B1ᵀ * B1 = diagMat ![sigma0] := by
      ext i j
      fin_cases i; fin_cases j
      simp [B1, diagMat, Matrix.mul_apply, Fin.sum_univ_one, hsq]
    have hBn : (-B1)ᵀ * (-B1) = diagMat ![sigma0] := by
      rw [Matrix.transpose_neg, Matrix.neg_mul, Matrix.mul_neg, neg_neg, hB1]
    have hBn_mul : (-B1) * (-B1) = B1 * B1 := by
      rw [Matrix.neg_mul, Matrix.mul_neg, neg_neg]
    have hzero :
        (((1 : ℝ) / 2) • (B1 + -B1)) * (((1 : ℝ) / 2) • (B1 + -B1)) = 0 := by
      simp
    have hne : B1 * B1 ≠ 0 := by
      intro hz
      have h00 := congr_fun (congr_fun hz 0) 0
      simp [B1, Matrix.mul_apply, Fin.sum_univ_one, hsq] at h00
      linarith
    exact ⟨hB1, hB1, hBn, hBn, hBn_mul, hzero, hne⟩
  · intro m r d B A G Ginv hGG
    have hprod : (B * G) * (Ginv * A) = B * A := by
      calc
        (B * G) * (Ginv * A) = B * (G * Ginv) * A := by
          simp only [Matrix.mul_assoc]
        _ = B * A := by rw [hGG, Matrix.mul_one]
    rw [hprod]
    ext i j
    simp only [Matrix.smul_apply, Matrix.add_apply, smul_eq_mul]
    ring

end Muat.Extensions

end
