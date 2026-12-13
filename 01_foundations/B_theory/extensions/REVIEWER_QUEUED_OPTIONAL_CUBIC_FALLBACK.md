# Queued Reviewer-Proposed Optional Extension: Mixed-Cubic Adaptive Interaction Stress Test

- **Source:** Proposed and kernel-checked in temporary Lean `v4.16.0` by `Astra Orchestrator` (`2026-12-10T08:10:15Z`), queued as an optional post-`M6-02A` extension without modifying the approved `9/9` `MuatExtensions` theorems at `f1815c9619e18102faa47db441ec4cee1b21fb8a`.
- **Mathematical Summary:**
  - Define $B(u, v) = (2 + u - v + uv)/4$ and $h(u, v) = uv(u + v - 1)/8$, comparing $B \pm h$ on $[0, 1]^2$:
    1. Both laws lie strictly in $[1/8, 7/8]$ across $[0, 1]^2$.
    2. Both laws are identical across all boundary axes ($u = 0$ or $v = 0$) **and** equal $9/16$ at the exact interior query $(1/2, 1/2)$, yet diverge to $7/8$ vs. $5/8$ at $(1, 1)$ — imposing a one-interior-point minimax floor $\ge 1/8$ regardless of repetitions at $(1/2, 1/2)$.
    3. Purchasing one additional interior location $(3/4, 1/2)$ separates the pair by $3/128$, and the three interior queries $\{(1/2, 1/2), (3/4, 1/2), (1/2, 3/4)\}$ uniquely identify all general mixed-cubic remainders $uv(a + bu + cv)$.
    4. **Sharp Conditioning Note:** At $(1, 1)$, linear reconstruction of $uv(a + bu + cv)$ from the three interior residuals at $\{(1/2, 1/2), (3/4, 1/2), (1/2, 3/4)\}$ has exact sharp worst-case $\ell_\infty \to |\cdot|$ noise amplification **$68 / 3 \approx 22.67\times$**, motivating either broader interior query placement (closer to the $(1, 1)$ corner) or uncertainty-gated abstention under sampling noise.

## Verified Lean `v4.16.0` Source (Queued for Optional Follow-On)

```lean
import Mathlib

namespace MuatReview
noncomputable def base (u v : ℝ) : ℝ := (2 + u - v + u*v)/4
noncomputable def bump (u v : ℝ) : ℝ := u*v*(u+v-1)/8
noncomputable def cubic (s : Bool) (u v : ℝ) : ℝ :=
  if s then base u v + bump u v else base u v - bump u v

theorem cubic_probability_range (s : Bool) (u v : ℝ)
    (hu : 0 ≤ u ∧ u ≤ 1) (hv : 0 ≤ v ∧ v ≤ 1) :
    1/8 ≤ cubic s u v ∧ cubic s u v ≤ 7/8 := by
  have h0 := mul_nonneg hu.1 hv.1
  have h1 : u*v ≤ 1 := by
    calc
      u*v ≤ 1*1 := mul_le_mul hu.2 hv.2 hv.1 (by norm_num)
      _ = 1 := by norm_num
  have h2 : (-1:ℝ) ≤ u+v-1 := by linarith [hu.1,hv.1]
  have h3 : u+v-1 ≤ (1:ℝ) := by linarith [hu.2,hv.2]
  have h4 := mul_le_mul_of_nonneg_left h2 h0
  have h5 := mul_le_mul_of_nonneg_left h3 h0
  have h6 := mul_nonneg (sub_nonneg.mpr hu.2) hv.1
  cases s <;> simp only [cubic, Bool.false_eq_true, if_false, if_true, base, bump] <;>
    constructor <;> nlinarith [hu.1,hu.2,hv.1,hv.2]

theorem indistinguishable_observations :
    (∀ u v : ℝ, u = 0 ∨ v = 0 → cubic true u v = cubic false u v) ∧
    cubic true (1/2) (1/2) = 9/16 ∧ cubic false (1/2) (1/2) = 9/16 := by
  refine ⟨?_, ?_, ?_⟩
  · intro u v h
    rcases h with h | h <;> simp [h, cubic, base, bump]
  · norm_num [cubic, base, bump]
  · norm_num [cubic, base, bump]

theorem one_point_minimax_floor (y : ℝ) :
    1/8 ≤ max |y - cubic true 1 1| |y - cubic false 1 1| := by
  have hp : cubic true 1 1 = 7/8 := by norm_num [cubic,base,bump]
  have hm : cubic false 1 1 = 5/8 := by norm_num [cubic,base,bump]
  rw [hp,hm]
  by_cases hy : y ≤ 3/4
  · apply le_trans _ (le_max_left _ _)
    linarith [neg_le_abs (y-7/8)]
  · apply le_trans _ (le_max_right _ _)
    linarith [le_abs_self (y-5/8)]

theorem second_joint_point_separates :
    cubic true (3/4) (1/2) - cubic false (3/4) (1/2) = 3/128 := by
  norm_num [cubic,base,bump]

noncomputable def mixed (a b c u v : ℝ) : ℝ := u*v*(a+b*u+c*v)
theorem three_point_cubic_identification (a b c a' b' c' : ℝ)
    (h0 : mixed a b c (1/2) (1/2) = mixed a' b' c' (1/2) (1/2))
    (h1 : mixed a b c (3/4) (1/2) = mixed a' b' c' (3/4) (1/2))
    (h2 : mixed a b c (1/2) (3/4) = mixed a' b' c' (1/2) (3/4)) :
    a = a' ∧ b = b' ∧ c = c' := by
  unfold mixed at h0 h1 h2
  refine ⟨?_, ?_, ?_⟩ <;> linarith

#print axioms cubic_probability_range
#print axioms indistinguishable_observations
#print axioms one_point_minimax_floor
#print axioms second_joint_point_separates
#print axioms three_point_cubic_identification
end MuatReview
```

---

## 2. Queued Reviewer-Proposed Optional Extension: Sharp `TV >= 2/3` Selective-Abstention Bound (`C2`)

- **Source:** Proposed and kernel-checked in temporary Lean `v4.16.0` by `Astra Orchestrator` (`2026-12-10T08:42:08Z`), queued outside the repository's `9/9` `MuatExtensions` proof count.
- **Mathematical Summary:**
  - For any fractional abstention rule $a(s) \in [0, 1]$ over finite transcript distributions $(P_{\rm control}, P_{\rm other})$, $|\mathbb{E}_{\rm control}[a] - \mathbb{E}_{\rm other}[a]| \le \mathrm{TV}(P_{\rm control}, P_{\rm other})$.
  - With $q = 1/4$ (`25%`) controls and at least `70%` overall coverage ($\frac{1}{4}\mathbb{E}_{\rm control}[a] + \frac{3}{4}\mathbb{E}_{\rm other}[a] \le \frac{3}{10}$), abstaining on $\ge 80\%$ of controls ($\mathbb{E}_{\rm control}[a] \ge 4/5$) forces $\mathrm{TV}(P_{\rm control}, P_{\rm other}) \ge 2/3$ — attained sharply by a binary observable with rates $4/5$ vs. $2/15$ (note: a near-chance trained classifier alone does not certify an upper bound on $\mathrm{TV}$).

```lean
import Mathlib

namespace MuatReview
open Finset

noncomputable def abst {I : Type*} [Fintype I] (p a : I → ℝ) : ℝ := ∑ i, p i * a i
noncomputable def tv {I : Type*} [Fintype I] (p q : I → ℝ) : ℝ :=
  (∑ i, |p i - q i|) / 2

theorem fractional_selector_tv {I : Type*} [Fintype I] (p q a : I → ℝ)
    (hp : ∑ i, p i = 1) (hq : ∑ i, q i = 1)
    (ha : ∀ i, 0 ≤ a i ∧ a i ≤ 1) :
    |abst p a - abst q a| ≤ tv p q := by
  have hz : (∑ i, (p i - q i) * (1/2:ℝ)) = 0 := by
    rw [← Finset.sum_mul, Finset.sum_sub_distrib, hp, hq]
    norm_num
  have hid : abst p a - abst q a = ∑ i, (p i - q i)*(a i - 1/2) := by
    unfold abst
    rw [← Finset.sum_sub_distrib]
    calc
      (∑ i, (p i * a i - q i * a i)) = ∑ i, (p i - q i) * a i := by
        apply Finset.sum_congr rfl
        intro i _
        ring
      _ = (∑ i, (p i-q i)*a i) - ∑ i, (p i-q i)*(1/2:ℝ) := by rw [hz,sub_zero]
      _ = ∑ i, (p i-q i)*(a i-1/2) := by
        rw [← Finset.sum_sub_distrib]
        apply Finset.sum_congr rfl
        intro i _
        ring
  rw [hid]
  unfold tv
  have hterm (i : I) : |(p i-q i)*(a i-1/2)| ≤ |p i-q i| * (1/2:ℝ) := by
    rw [abs_mul]
    apply mul_le_mul_of_nonneg_left _ (abs_nonneg _)
    rw [abs_le]
    constructor <;> linarith [(ha i).1,(ha i).2]
  calc
    |∑ i, (p i-q i)*(a i-1/2)| ≤ ∑ i, |(p i-q i)*(a i-1/2)| := by
      exact Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ i, |p i-q i| * (1/2:ℝ) := Finset.sum_le_sum (fun i _ => hterm i)
    _ = (∑ i, |p i-q i|)/2 := by rw [← Finset.sum_mul]; ring

theorem selective_abstention_70_80 {I : Type*} [Fintype I] (p q a : I → ℝ)
    (hp : ∑ i, p i = 1) (hq : ∑ i, q i = 1)
    (ha : ∀ i, 0 ≤ a i ∧ a i ≤ 1)
    (hctrl : 4/5 ≤ abst p a)
    (hcov : (1/4)*abst p a + (3/4)*abst q a ≤ 3/10) :
    2/3 ≤ tv p q := by
  have h := fractional_selector_tv p q a hp hq ha
  have h' := le_abs_self (abst p a - abst q a)
  linarith

theorem constructive_tight_binary :
    let p : Fin 2 → ℝ := ![4/5,1/5]
    let q : Fin 2 → ℝ := ![2/15,13/15]
    let a : Fin 2 → ℝ := ![1,0]
    (∑ i, p i) = 1 ∧ (∑ i, q i) = 1 ∧
    abst p a = 4/5 ∧ abst q a = 2/15 ∧
    (1/4)*abst p a + (3/4)*abst q a = 3/10 ∧ tv p q = 2/3 := by
  norm_num [abst, tv, Fin.sum_univ_two]
#print axioms fractional_selector_tv
#print axioms selective_abstention_70_80
#print axioms constructive_tight_binary
end MuatReview
```

---

## 3. Queued Reviewer-Proposed Scope Boundary: Single-Probe Injectivity on Known `±1` Singleton Menu (`C3`)

- **Source:** Proposed and kernel-checked in temporary Lean `v4.16.0` by `Astra Orchestrator` (`2026-12-10T08:59:10Z`), archived as an exact scope boundary outside the frozen `9/9` `MuatExtensions` count.
- **Mathematical Summary:**
  - The approved `OneForwardQuerySingletonCollisionStmt` proves that one forward query $M q$ cannot separate all arbitrary unknown real-amplitude singletons $c E_{ij}$ ($c \in \mathbb{R}$).
  - By contrast, on the **known unit-magnitude menu** $M = \pm E_{ij}$ ($|a| = 1$) used in `build_c3_analytic_splits`, a **single** ordinal probe $q_j = j + 1$ (or $q / \|q\|_2$) IS noiselessly injective (`signed_menu_one_forward_injective`): the unique nonzero output coordinate identifies $i$, its magnitude identifies $j$, and its sign identifies $a \in \{-1, +1\}$ (while nonzero $a I_d$ for $d \ge 2$ yields a dense response). At $d = 64$ with unit-norm $q / \|q\|_2$, adjacent level spacing is $1 / \sqrt{89440}$, tolerating uniform per-coordinate noise $< 1 / (2\sqrt{89440})$ — whereas the 2-probe $(M q_0, M q_1)$ control additionally handles arbitrary unknown amplitudes $c \in \mathbb{R}$.

```lean
import Mathlib

namespace MuatReview

def signedSingleton {d : ℕ} (i j : Fin d) (a : ℝ) : Fin d → Fin d → ℝ :=
  fun k t => if k = i ∧ t = j then a else 0

def ordinalProbe {d : ℕ} (j : Fin d) : ℝ := (j.val : ℝ) + 1

theorem forward_ordinal {d : ℕ} (i j k : Fin d) (a : ℝ) :
    (∑ t : Fin d, signedSingleton i j a k t * ordinalProbe t) =
      if k = i then a * ordinalProbe j else 0 := by
  dsimp [signedSingleton]
  by_cases hk : k = i
  · subst hk
    simp only [true_and, ↓reduceIte]
    rw [Finset.sum_eq_single j]
    · simp
    · intro t _ ht
      simp [ht]
    · intro hmem
      exact False.elim (hmem (Finset.mem_univ j))
  · simp [hk]

theorem signed_menu_one_forward_injective {d : ℕ} (i j l m : Fin d) (a b : ℝ)
    (ha : |a| = 1) (hb : |b| = 1)
    (eq : ∀ k : Fin d, (∑ t, signedSingleton i j a k t * ordinalProbe t) =
                          ∑ t, signedSingleton l m b k t * ordinalProbe t) :
    i = l ∧ j = m ∧ a = b := by
  have pos : ∀ k : Fin d, 0 < ordinalProbe k := by
    intro k
    unfold ordinalProbe
    positivity
  have an : a ≠ 0 := by intro h; simp [h] at ha
  have il : i = l := by
    by_contra hn
    have h := eq i
    rw [forward_ordinal, forward_ordinal, if_pos rfl, if_neg hn] at h
    exact (mul_ne_zero an (ne_of_gt (pos j))) h
  subst l
  have h : a * ordinalProbe j = b * ordinalProbe m := by
    simpa [forward_ordinal] using eq i
  have absv := congrArg abs h
  simp only [abs_mul, ha, hb, abs_of_pos (pos _), one_mul] at absv
  have hj : j = m := by
    apply Fin.ext
    unfold ordinalProbe at absv
    exact_mod_cast (add_right_cancel absv)
  subst m
  exact ⟨rfl, rfl, mul_right_cancel₀ (ne_of_gt (pos j)) h⟩

#print axioms forward_ordinal
#print axioms signed_menu_one_forward_injective
end MuatReview
```
