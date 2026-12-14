import ClassicalGeometry.DecoderTransfer
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.SpecialFunctions.ExpDeriv

namespace Muat.ClassicalGeometry

open Set

/-- The softmax weight for the first of two scores whose difference is s. -/
noncomputable def attentionGate (s : ℝ) := 1 / (1 + Real.exp (-s))

private theorem gate_exp_form (s : ℝ) :
    attentionGate s = Real.exp s / (1+Real.exp s) := by
  unfold attentionGate
  rw [Real.exp_neg]
  have h := Real.exp_pos s
  field_simp
  ring

private theorem gate_complement (s : ℝ) : attentionGate (-s) = 1-attentionGate s := by
  rw [gate_exp_form s]
  unfold attentionGate
  rw [neg_neg]
  field_simp

private theorem gate_nonneg (s : ℝ) : 0 ≤ attentionGate s := by unfold attentionGate; positivity

private theorem gate_lipschitz (s t : ℝ) :
    |attentionGate s - attentionGate t| ≤ (1/4 : ℝ)*|s-t| := by
  let d (z : ℝ) := Real.exp (-z)/(1+Real.exp (-z))^2
  have hd (z : ℝ) : HasDerivAt attentionGate (d z) z := by
    have h := (hasDerivAt_const z (1 : ℝ)).div
      ((hasDerivAt_const z (1 : ℝ)).add ((hasDerivAt_id z).neg.exp)) (by dsimp; positivity)
    convert h using 1
    dsimp [d]
    ring
  have hb (z : ℝ) (_ : z ∈ (Set.univ : Set ℝ)) : ‖d z‖ ≤ (1/4:ℝ) := by
    dsimp [d]
    rw [abs_of_nonneg (by positivity), div_le_iff₀ (by positivity)]
    nlinarith [sq_nonneg (1-Real.exp (-z))]
  exact (convex_univ : Convex ℝ (Set.univ : Set ℝ)).norm_image_sub_le_of_norm_hasDerivWithin_le
    (fun z _ => (hd z).hasDerivWithinAt) hb (mem_univ t) (mem_univ s)

/-- Weighted sum of the two token values at logit product α. -/
noncomputable def attentionMix (α : ℝ) (x : ℝ × ℝ) :=
  attentionGate (α*(x.1-x.2))*x.1 + attentionGate (α*(x.2-x.1))*x.2

noncomputable def softmaxAttention (q k v : ℝ) (x : ℝ × ℝ) := v * attentionMix (q*k) x

theorem softmax_attention_gauge (c q k v : ℝ) (hc : c ≠ 0) :
    softmaxAttention (c*q) (k/c) v = softmaxAttention q k v := by
  funext x
  unfold softmaxAttention
  rw [show c*q*(k/c) = q*k by field_simp; ring]

/-- Reduced parameters are the logit product and value scale. The corresponding
full receiver has weights (1, α, v). -/
noncomputable def attentionPanel (w : ScalarWeights) : ScalarWeights :=
  (softmaxAttention 1 w.1 w.2 (1,1), softmaxAttention 1 w.1 w.2 (1,0))

noncomputable def attentionInverse (y : ScalarWeights) : ScalarWeights :=
  (Real.log (y.2/(y.1-y.2)), y.1)

theorem softmax_attention_probe_evaluations (q k v : ℝ) :
    (softmaxAttention q k v (1,1), softmaxAttention q k v (1,0)) =
      (v, v*attentionGate (q*k)) := by
  simp [softmaxAttention, attentionMix, attentionGate]
  ring

private theorem panel_eq (w : ScalarWeights) : attentionPanel w = (w.2, w.2*attentionGate w.1) := by
  simpa only [attentionPanel,one_mul] using softmax_attention_probe_evaluations 1 w.1 w.2

private theorem attention_odds (w : ScalarWeights) (hv : w.2 ≠ 0) :
    (attentionPanel w).2 / ((attentionPanel w).1-(attentionPanel w).2) = Real.exp w.1 := by
  rw [panel_eq]
  dsimp
  rw [gate_exp_form]
  have hd : 0 < 1 + Real.exp w.1 := by positivity
  have hh : w.2 - w.2 * (Real.exp w.1 / (1 + Real.exp w.1)) = w.2 / (1+Real.exp w.1) := by
    field_simp; ring
  rw [hh]
  field_simp

theorem softmax_attention_two_probe_inverse {w : ScalarWeights} (hv : w.2 ≠ 0) :
    attentionInverse (attentionPanel w) = w := by
  unfold attentionInverse
  rw [attention_odds w hv,Real.log_exp,panel_eq]

theorem softmax_attention_section_continuous {w : ScalarWeights} (hv : w.2 ≠ 0) :
    ContinuousAt (fun y : ScalarWeights => ((1:ℝ), attentionInverse y)) (attentionPanel w) := by
  have h := attention_odds w hv
  have h0 : (attentionPanel w).1-(attentionPanel w).2 ≠ 0 := by
    intro he; rw [he,div_zero] at h
    exact (Real.exp_ne_zero _) h.symm
  have hlog := (continuousAt_snd.div (continuousAt_fst.sub continuousAt_snd) h0).log
    (h.trans_ne (Real.exp_ne_zero _))
  exact continuousAt_const.prod (hlog.prod continuousAt_fst)

private theorem mix_complement (α : ℝ) (x : ScalarWeights) :
    attentionGate (α*(x.2-x.1)) = 1-attentionGate (α*(x.1-x.2)) := by
  rw [← gate_complement, show α*(x.2-x.1) = -(α*(x.1-x.2)) by ring]

private theorem mix_abs (α : ℝ) (x : ScalarWeights) {M : ℝ}
    (hx : x ∈ weightBox M M) : |attentionMix α x| ≤ M := by
  let a := attentionGate (α*(x.1-x.2))
  let b := attentionGate (α*(x.2-x.1))
  have ha : 0 ≤ a := gate_nonneg _
  have hb : 0 ≤ b := gate_nonneg _
  have hab : a+b = 1 := by dsimp [a,b]; rw [mix_complement]; ring
  change |a*x.1+b*x.2| ≤ M
  calc
    _ ≤ |a*x.1| +|b*x.2| := abs_add_le ..
    _ ≤ a*M+b*M := by
      rw [abs_mul,abs_mul,abs_of_nonneg ha,abs_of_nonneg hb]
      exact add_le_add (mul_le_mul_of_nonneg_left hx.1 ha) (mul_le_mul_of_nonneg_left hx.2 hb)
    _ = M := by rw [← add_mul,hab,one_mul]

private theorem mix_difference (α β : ℝ) (x : ScalarWeights) {M : ℝ}
    (hx : x ∈ weightBox M M) : |attentionMix α x - attentionMix β x| ≤ M^2*|α-β| := by
  let d := x.1-x.2
  have hd : |d| ≤ 2*M := by
    exact (abs_sub _ _).trans (by linarith [hx.1,hx.2])
  have hM := (abs_nonneg _).trans hx.1
  have eq : attentionMix α x - attentionMix β x =
      (attentionGate (α*d)-attentionGate (β*d))*d := by
    unfold attentionMix
    rw [mix_complement, mix_complement]
    dsimp [d]
    ring
  have hgate := gate_lipschitz (α*d) (β*d)
  rw [← sub_mul,abs_mul] at hgate
  rw [eq,abs_mul]
  calc
    _ ≤ (1/4*(|α-β| *|d|))*|d| := mul_le_mul_of_nonneg_right hgate (abs_nonneg _)
    _ = (|α-β| /4)*(|d| *|d|) := by ring
    _ ≤ (|α-β| /4)*((2*M)*(2*M)) :=
      mul_le_mul_of_nonneg_left (mul_le_mul hd hd (abs_nonneg _) (by positivity)) (by positivity)
    _ = _ := by ring

theorem softmax_attention_box_lipschitz {w u x : ScalarWeights} {V M : ℝ}
    (hv : |u.2| ≤ V) (hx : x ∈ weightBox M M) :
    |softmaxAttention 1 w.1 w.2 x - softmaxAttention 1 u.1 u.2 x| ≤
      (M + V*M^2)*dist w u := by
  simp only [softmaxAttention, one_mul]
  have h₁ : |w.1-u.1| ≤ dist w u := by rw [Prod.dist_eq,← Real.dist_eq]; exact le_max_left ..
  have h₂ : |w.2-u.2| ≤ dist w u := by rw [Prod.dist_eq,← Real.dist_eq]; exact le_max_right ..
  have hV := (abs_nonneg _).trans hv
  calc
    _ = |(w.2-u.2)*attentionMix w.1 x + u.2*(attentionMix w.1 x-attentionMix u.1 x)| := by
      congr 1; ring
    _ ≤ _ := abs_add_le ..
    _ ≤ dist w u*M + V*(M^2*dist w u) := by
      rw [abs_mul, abs_mul]
      apply add_le_add (mul_le_mul h₂ (mix_abs _ _ hx) (abs_nonneg _) dist_nonneg)
      exact mul_le_mul hv ((mix_difference _ _ _ hx).trans
        (mul_le_mul_of_nonneg_left h₁ (sq_nonneg M))) (abs_nonneg _) hV
    _ = _ := by ring

/-- A single decoder for the reduced product and value weights, realized by fixing
the query weight at one. Only the observed subject needs a nonzero value scale. -/
theorem softmax_attention_two_probe_synthesis {Q : Type*} [TopologicalSpace Q] [CompactSpace Q]
    {P : Set ScalarWeights} [CompactSpace P] (nonzero : ∀ w ∈ P, w.2 ≠ 0)
    {F : P × Q → ScalarWeights} (hF : Continuous F) {M : ℝ} (hM : 0 ≤ M)
    {D : Set (ProbeRequests attentionPanel P Q → ScalarWeights)} (dense : UniformDecoderDense D)
    {ε : ℝ} (hε : 0 < ε) :
    ∃ H ∈ D, (⨆ jx : (P × Q) × weightBox M M,
      |softmaxAttention 1 (H (observeRequest attentionPanel jx.1)).1
          (H (observeRequest attentionPanel jx.1)).2 jx.2 -
        softmaxAttention 1 (F jx.1).1 (F jx.1).2 jx.2|) < ε := by
  have left : ∀ w ∈ P, attentionInverse (attentionPanel w) = w :=
    fun w hw => softmax_attention_two_probe_inverse (nonzero w hw)
  have reg : ∀ w ∈ P, ContinuousAt attentionInverse (attentionPanel w) :=
    fun w hw => (softmax_attention_section_continuous (nonzero w hw)).snd
  let sectionW (z : ProbeRequests attentionPanel P Q) := F (recoverWeights left z.1,z.2)
  have exactW (j : P × Q) : sectionW (observeRequest attentionPanel j) = F j := by
    have h : recoverWeights left (observeRequest attentionPanel j).1 = j.1 :=
      Subtype.ext (left _ j.1.property)
    change F (_, j.2) = F j
    rw [h]
  obtain ⟨C,hC,hb⟩ := (isCompact_range hF.snd).isBounded.exists_pos_norm_le
  let L := M+C*M^2
  have hL : 0 ≤ L := by dsimp [L]; positivity
  obtain ⟨H,hH,_,hh⟩ := decoder_pullback_synthesis dense (observeRequest attentionPanel) sectionW
    (recovered_section_continuous left reg F hF) (fun w (x : weightBox M M) => softmaxAttention 1 w.1 w.2 x)
    (fun j x => softmaxAttention 1 (F j).1 (F j).2 x) (fun j _ => by rw [exactW])
    (ε := ε) (hε := hε) (by
      intro e he
      refine ⟨e/(L+1), by positivity, ?_⟩
      intro z v hv x
      have hbound : |(sectionW z).2| ≤ C := hb _ (mem_range_self (recoverWeights left z.1,z.2))
      have h := softmax_attention_box_lipschitz (w := v) hbound x.property
      have hd := (lt_div_iff₀ (by linarith : 0 < L+1)).mp hv
      change _ ≤ L * dist v (sectionW z) at h
      linarith only [h,hd,dist_nonneg (x := v) (y := sectionW z),mul_comm L (dist v (sectionW z))])
  exact ⟨H,hH,hh⟩

end Muat.ClassicalGeometry
