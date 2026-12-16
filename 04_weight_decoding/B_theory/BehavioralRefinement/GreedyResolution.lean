import ClassicalGeometry.Kernel

namespace Muat.BehavioralRefinement

open scoped InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Squared error along an arbitrary real line through the current iterate. -/
theorem line_error_sq (z f g : E) (a : ℝ) :
    ‖z - (f + a • g)‖ ^ 2 =
      ‖z - f‖ ^ 2 - 2 * a * ⟪z - f, g⟫_ℝ + a ^ 2 * ‖g‖ ^ 2 := by
  rw [← sub_sub, norm_sub_sq_real, real_inner_smul_right, norm_smul,
    mul_pow, Real.norm_eq_abs, sq_abs]
  ring

/-- Lean's division convention gives a zero step for a zero atom. -/
noncomputable def optimalStep (r g : E) : ℝ := ⟪r, g⟫_ℝ / ‖g‖ ^ 2

theorem closed_loop_optimal_step_drop (z f g : E) :
    ‖z - (f + optimalStep (z - f) g • g)‖ ^ 2 =
      ‖z - f‖ ^ 2 - ⟪z - f, g⟫_ℝ ^ 2 / ‖g‖ ^ 2 := by
  rw [line_error_sq, optimalStep]
  by_cases h : g = 0
  · simp [h]
  · have hnorm : ‖g‖ ≠ 0 := norm_ne_zero_iff.mpr h
    field_simp
    ring

theorem closed_loop_residual_step_nonincreasing (z f g : E) :
    ‖z - (f + optimalStep (z - f) g • g)‖ ^ 2 ≤ ‖z - f‖ ^ 2 := by
  rw [closed_loop_optimal_step_drop]
  exact sub_le_self _ (by positivity)

theorem closed_loop_prefix_monotonicity (z : E) (f g : ℕ → E)
    (step : ∀ t, f (t + 1) = f t + optimalStep (z - f t) (g t) • g t) :
    Antitone (fun t => ‖z - f t‖ ^ 2) := by
  apply antitone_nat_of_succ_le
  intro t
  simp only [step t]
  exact closed_loop_residual_step_nonincreasing _ _ _

/-- The prescribed convex update with coefficient 2 / (t + 2). -/
noncomputable def greedyMix (t : ℕ) (f g : E) : E :=
  (1 - 2 / ((t : ℝ) + 2)) • f + (2 / ((t : ℝ) + 2)) • g

/-- Tracking the iterate norm preserves the atom radius in the recurrence. -/
noncomputable def potential (z f : E) (t : ℕ) : ℝ :=
  ((t : ℝ) - 1) * ‖z - f‖ ^ 2 + 2 * ‖f‖ ^ 2

theorem greedy_convex_step (z f g : E) (t : ℕ)
    (align : ⟪z - f, z⟫_ℝ ≤ ⟪z - f, g⟫_ℝ) :
    ((t : ℝ) + 2) * potential z (greedyMix t f g) (t + 1) ≤
      t * potential z f t + 4 * ‖g‖ ^ 2 := by
  have h : 0 < (t : ℝ) + 2 := by positivity
  have identity :
      ((t : ℝ) + 2) * potential z (greedyMix t f g) (t + 1) =
        t * potential z f t + 4 * ‖g‖ ^ 2 -
        t * (‖z - f‖ ^ 2 + 4 * (⟪z - f, g⟫_ℝ - ⟪z - f, z⟫_ℝ)) := by
    simp only [potential, greedyMix, Nat.cast_add, Nat.cast_one, norm_sub_sq_real,
      norm_add_sq_real, inner_add_right, inner_sub_left, real_inner_smul_left,
      real_inner_smul_right, real_inner_self_eq_norm_sq, norm_smul, mul_pow,
      Real.norm_eq_abs, sq_abs, real_inner_comm z f]
    field_simp
    ring
  rw [identity]
  exact sub_le_self _ (mul_nonneg (Nat.cast_nonneg _) (add_nonneg (sq_nonneg _)
    (mul_nonneg (by norm_num) (sub_nonneg.mpr align))))

/-- A uniform invariant for one trajectory, valid at every stopping depth. -/
theorem anytime_greedy_convex_rate (z : E) (f g : ℕ → E) (B : ℝ)
    (start : f 0 = 0) (radius : ∀ t, ‖g t‖ ≤ B)
    (align : ∀ t, ⟪z - f t, z⟫_ℝ ≤ ⟪z - f t, g t⟫_ℝ)
    (step : ∀ t, f (t + 1) = greedyMix t (f t) (g t)) :
    ∀ k : ℕ, potential z (f k) k ≤ 2 * B ^ 2 := by
  intro k
  induction k with
  | zero =>
    simp only [potential, start, Nat.cast_zero, sub_zero, norm_zero]
    nlinarith [sq_nonneg ‖z‖, sq_nonneg B]
  | succ t ih =>
    rw [step]
    apply le_of_mul_le_mul_left _ (show 0 < (t : ℝ) + 2 by positivity)
    refine (greedy_convex_step z (f t) (g t) t (align t)).trans ?_
    have hg := pow_le_pow_left₀ (norm_nonneg _) (radius t) 2
    linarith only [hg, mul_le_mul_of_nonneg_left ih (Nat.cast_nonneg t : (0 : ℝ) ≤ t)]

/-- The same sequence obeys the squared-error guarantee at every positive depth. -/
theorem anytime_greedy_resolution_rate (z : E) (f g : ℕ → E) (B : ℝ)
    (start : f 0 = 0) (radius : ∀ t, ‖g t‖ ≤ B)
    (align : ∀ t, ⟪z - f t, z⟫_ℝ ≤ ⟪z - f t, g t⟫_ℝ)
    (step : ∀ t, f (t + 1) = greedyMix t (f t) (g t)) :
    ∀ k : ℕ, 1 ≤ k → ‖z - f k‖ ^ 2 ≤ 4 * B ^ 2 / k := by
  intro k hk
  rcases eq_or_lt_of_le hk with rfl | hk'
  · have h := align 0
    rw [start, sub_zero, real_inner_self_eq_norm_sq] at h
    have h₁ : f 1 = g 0 := by norm_num [step 0, greedyMix]
    rw [h₁, norm_sub_sq_real, Nat.cast_one, div_one]
    nlinarith [pow_le_pow_left₀ (norm_nonneg _) (radius 0) 2, sq_nonneg ‖z‖]
  · have h := anytime_greedy_convex_rate z f g B start radius align step k
    unfold potential at h
    have hk₂ : (2 : ℝ) ≤ k := by exact_mod_cast hk'
    apply (le_div_iff₀ (by linarith : (0 : ℝ) < k)).mpr
    nlinarith only [h, sq_nonneg ‖f k‖, mul_nonneg (sub_nonneg.mpr hk₂) (sq_nonneg ‖z - f k‖)]

end Muat.BehavioralRefinement
