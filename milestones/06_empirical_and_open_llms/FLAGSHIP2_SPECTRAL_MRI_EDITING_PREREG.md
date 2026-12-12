# Prospective Preregistration & Phase-2A Falsifier Specification (`v1.0`): Flagship 2 — Large-Scale Local-Frame Editing via `M4` Spectral MRI & Implicit Multi-Layer Nullspace Routing

- **Flagship & Track:** **Flagship 2 (`Track 2`) · `v1.0` (`Phase-2A CPU Preflight, <1s F1..F8 Red-Team Falsifiers, & $0-GPU 1B-8B Hub Metadata Pin Only` · `0` GPU Runs Dispatched · Phase-2B Stage-1 GPU Execution Strictly Gated Behind `--mode phase2b-stage1-gpu --confirm-astra-flagship2-gpu-approved`)**
- **Frozen Phase-2A Manifest (`v1.0`):** [flagship2_phase2a_manifest_v1.json](flagship2_phase2a_manifest_v1.json)
- **Phase-2A CPU Falsifier & Metadata Receipt (`v1.0`):** [flagship2_phase2a_falsifier_receipt_v1.json](flagship2_phase2a_falsifier_receipt_v1.json)
- **Implementation Modules:**
  - Core Library: `model_zoo/muat_lib/flagship2_spectral_mri_editing.py`
  - Unit Test Suite: `model_zoo/muat_lib/tests/test_flagship2_spectral_mri_editing.py`
  - Modal Off-Pi Driver: `milestones/scripts/modal_flagship2_spectral_mri_editing.py`
- **Billing, Compute, & Publication Guardrails:**
  - **Study Ledger Key:** `flagship2_editing_spectral_mri` (**`$0.25` Phase-2A CPU-only sub-cap** inside the **`$50.00` all-time project ceiling**; Carbon's main thread is sole writer of `milestones/shared_project_billing_registry.json`).
  - **Phase-2A CPU Preflight Budget:** `cpu=4.0`, `memory=8192` MiB, `timeout=360`s (`+30.0`s container overhead) at `$0.28/hr` (`> $0.2526/hr` Modal `4 vCPU + 8 GiB` list rate) = **`$0.030333 <= $0.25`** worst-case reservation, **`0` GPUs**, **`0` multi-GB checkpoint weight downloads**, **`0` Modal Volume mounts**, and **`0` pre-freeze `P_audit_sealed` touches**.
  - **AST-Verified Zero-Upload & GPU Firewall:** Static AST inspection bans all HuggingFace Hub mutation identifiers (`push_to_hub`, `upload_file`, `upload_folder`, `create_repo`, `create_commit`) across all Flagship 2 Python files and verifies that `gpu=` execution is unreachable unless both `--mode phase2b-stage1-gpu` and `--confirm-astra-flagship2-gpu-approved` (`default = False`) are explicitly supplied after independent `gpt-6.2-astra` sign-off.

---

## 1. Core Scientific Problem & Exact `M4` Spectral MRI Crowding Law

Nullspace-projected knowledge and behavioral editing methods (such as fixed-layer `AlphaEdit` and `ROME`) enforce first-order locality at a single pre-selected MLP `down_proj` layer $\ell_{\text{fixed}}$ by projecting target post-nonlinearity key vectors $H_{\text{tgt}}(\ell_{\text{fixed}}) \in \mathbb{R}^{B \times d_{\text{ff}}}$ onto the orthogonal complement $\ker(H_{\text{prot}}(\ell_{\text{fixed}}))$ of protected anchor features $H_{\text{prot}}(\ell_{\text{fixed}}) \in \mathbb{R}^{P \times d_{\text{ff}}}$. While linear drift on exact in-span protected anchors vanishes, empirical deployments exhibit abrupt weight-norm blowup, nonlinear downstream ripple, and neighborhood specificity collapse as sequential/batch edit count $B$ or semantic domain overlap grows.

### 1.1 Exact $1 / (1 - c^2)$ Nullspace Norm-Amplification Identity

Let $Q_{\text{prot}}(\ell) \in \mathbb{R}^{d_{\text{ff}} \times r_{\text{prot}}}$ be an orthonormal basis for $\mathrm{span}(H_{\text{prot}}(\ell))$ computed in `torch.float64`, and let $P_{\text{null}}(\ell) = I_{d_{\text{ff}}} - Q_{\text{prot}}(\ell) Q_{\text{prot}}(\ell)^\top$ be the orthogonal projector onto $\ker(H_{\text{prot}}(\ell))$.

- **Theorem (Exact Nullspace Norm Amplification):** Let $h_{\text{tgt}} \in \mathbb{R}^{d_{\text{ff}}}$ be a unit target key ($\|h_{\text{tgt}}\|_2 = 1$) whose principal cosine with $\mathrm{span}(H_{\text{prot}}(\ell))$ is $c = \|Q_{\text{prot}}(\ell)^\top h_{\text{tgt}}\|_2 \in [0, 1)$. Projecting onto $\ker(H_{\text{prot}}(\ell))$ contracts squared key energy to:
  $$\|P_{\text{null}}(\ell) h_{\text{tgt}}\|_2^2 = 1 - c^2.$$
  Consequently, every exact nullspace edit $\Delta W \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$ satisfying $\Delta W Q_{\text{prot}}(\ell) = 0$ and $\Delta W h_{\text{tgt}} = \delta v$ obeys $\|\Delta W\|_F^2 \ge \frac{\|\delta v\|_2^2}{1 - c^2}$, and the unique minimum-Frobenius-norm exact nullspace edit
  $$\Delta W_{\text{null}}^* = \frac{\delta v \bigl(P_{\text{null}}(\ell) h_{\text{tgt}}\bigr)^\top}{1 - c^2}$$
  incurs **exact squared-norm amplification**:
  $$\|\Delta W_{\text{null}}^*\|_F^2 = \kappa_{\text{MRI}}(\ell)\,\|\delta v\|_2^2, \qquad \kappa_{\text{MRI}}(\ell) := \frac{1}{\max(1 - c_{\max}(\ell)^2,\; \varepsilon)}.$$

- **Nonlinear Ripple Consequence:** For any off-span semantic neighbor prompt $x_{\text{nbr}}$ whose post-nonlinearity feature decomposes as $h_{\text{nbr}}(\ell) = h_{\text{prot}} + \epsilon_\perp u_{\text{null}}$ near the target-protected boundary, the concentrated single-layer impulse scales as $\sqrt{\kappa_{\text{MRI}}(\ell)}\,\epsilon_\perp \delta v$, pushing downstream SwiGLU/RMSNorm blocks out of their locally linear regime even when linear protected error $\|H_{\text{prot}}(\ell)\Delta W^\top\|_F = 0$.

- **`M4` Spectral MRI Layer Diagnostic (`LayerSpectralMRIReport`):** Prior to touching any model parameter, `compute_layer_spectral_mri` evaluates in `FP64`:
  1. Principal cosines $c_1 \ge \dots \ge c_k \in [0, 1]$ and worst-case crowding cosine $c_{\max}(\ell) = c_1$,
  2. Worst-case amplification $\kappa_{\text{MRI}}(\ell) = \frac{1}{\max(1 - c_{\max}(\ell)^2, \varepsilon)}$ and directional mode spectrum $\frac{1}{1 - c_i^2}$,
  3. Nullspace retention energy $1 - c_{\max}(\ell)^2$, projected target rank $\mathrm{rank}(H_{\text{tgt}}(\ell) P_{\text{null}}(\ell))$, projected Gram condition number $\mathrm{cond}_{\text{proj}}(\ell)$, and unachievable residual floor $\|\Delta Y_{\perp}\|_F$.

---

## 2. Matrix-Free Implicit Nullspace Solver & 3-Regime Automatic Layer Router

### 2.1 Matrix-Free Implicit Nullspace Projection (`ImplicitNullspaceBasis`)

Explicit nullspace projectors allocate a dense $d_{\text{ff}} \times d_{\text{ff}}$ `FP64` matrix (`18,944 x 18,944 x 8 = 2.674 GiB` per layer on `Qwen2.5-7B-Instruct`). `ImplicitNullspaceBasis` eliminates all $O(d_{\text{ff}}^2)$ projector allocations:

- Stores only the compact orthonormal protected basis $V_{\text{prot}} \in \mathbb{R}^{d_{\text{ff}} \times r_{\text{prot}}}$ (`18,944 x 256 x 8 = 37.0 MiB` in `FP64` / `18.5 MiB` in `FP32` — a **`74.0x` per-layer memory reduction** at `Qwen2.5-7B` width),
- Applies $P_{\text{null}}(X) = X - (X V_{\text{prot}}) V_{\text{prot}}^\top$ in $O(B \cdot d_{\text{ff}} \cdot r_{\text{prot}})$ time,
- Solves the $B \times B$ dual-Gram ridge system on $H_{\text{proj}} = P_{\text{null}}(H_{\text{tgt}})$ in `torch.float64`, re-projects $\Delta W_\ell$ rows onto $\ker(V_{\text{prot}}^\top)$ to machine precision (`< 1e-12` parity with `m5_compilation_engine.solve_alphaedit_nullspace_update`), and emits canonical balanced low-rank factors `(B_bal, A_bal)` via `M2`/`M5`.

### 2.2 Three-Regime Pre-Edit Spectral MRI Router (`SpectralMRINullspaceRouter`)

Given candidate MLP `down_proj` layers $\mathcal{L}_{\text{cand}}$ evaluated strictly on `(P_enc, P_opt, P_val)` with preregistered thresholds $\tau_{\text{crowd}} = 4.0$ ($c_{\max} \le \frac{\sqrt{3}}{2}$), $\gamma = 0.5$, $K_{\max} = 3$, and $\varepsilon_{\text{imp}} = 10^{-6}$:

1. **Regime 1 — Uncrowded (`REGIME_1_SINGLE_LAYER_NULLSPACE`):**
   - Triggered when $\exists \ell \in \mathcal{L}_{\text{cand}}$ with $\kappa_{\text{MRI}}(\ell) \le \tau_{\text{crowd}}$, full projected target rank $\mathrm{rank}(H_{\text{proj}}(\ell)) = \mathrm{rank}(H_{\text{tgt}}(\ell))$, and well-conditioned projected Gram ($\mathrm{cond}_{\text{proj}}(\ell) \le 10^5$).
   - Compiles a surgical **single-layer** implicit nullspace update at $\ell^* = \arg\min_\ell \kappa_{\text{MRI}}(\ell)$ (`n_layers_edited = 1`).
2. **Regime 2 — Crowded (`REGIME_2_MULTI_LAYER_NULLSPACE`):**
   - Triggered when $\min_{\ell \in \mathcal{L}_{\text{cand}}} \kappa_{\text{MRI}}(\ell) > \tau_{\text{crowd}}$ or single-layer projected rank/conditioning degrades under batch crowding.
   - Selects top-$K$ highest-conductance layers $\mathcal{L}_{\text{win}} = (\ell_1 < \dots < \ell_K)$ ordered topologically with normalized **MRI conductance weights**:
     $$g_k = \frac{1 - c_{\max}(\ell_k)^2}{\mathrm{cond}_{\text{proj}}(\ell_k)^\gamma}, \qquad \alpha_k = \frac{g_k}{\sum_{j=1}^K g_j} \quad \left(\sum_{k=1}^K \alpha_k = 1\right).$$
   - Executes **sequential residual-tracking compilation**: at layer $\ell_k$, after propagating earlier updates $\Delta W_{\ell_1}, \dots, \Delta W_{\ell_{k-1}}$ through intermediate nonlinear Transformer blocks, extracts updated features $(H_{\text{tgt}}^{(k)}(\ell_k), H_{\text{prot}}^{(k)}(\ell_k))$ and compiles remaining residual share $\tilde{\alpha}_k \Delta R_{\text{rem}}^{(k)}$ ($\tilde{\alpha}_k = \alpha_k / \sum_{j=k}^K \alpha_j$) inside $\ker(H_{\text{prot}}^{(k)}(\ell_k))$. Because $\Delta W_{\ell_j} h_{\text{prot}}(\ell_j) = 0$ inductively for all $j < k$, exact protected-anchor invariance holds through every layer while peak per-layer $\|\Delta W_{\ell_k}\|_F^2$ drops sharply.
3. **Regime 3 — Algebraic Impossibility (`REGIME_3_HARD_IMPOSSIBILITY_ABSTAIN`, `[HARD-IMPOSSIBILITY]`):**
   - Triggered when $\max_{\ell \in \mathcal{L}_{\text{cand}}} (1 - c_{\max}(\ell)^2) < \varepsilon_{\text{imp}}$ or projected target rank vanishes across all candidate layers (target keys lie strictly inside the protected span).
   - Emits typed obstruction tag `[HARD-IMPOSSIBILITY]` and abstains fail-closed (`0` weight mutation, `0` NaN/Inf, `0.0` protected drift).

---

## 3. Ryan Xu 3-Role Anti-Monoculture Separation & 4-Role Probe Isolation

Probe examples are partitioned with zero row-digest overlap and zero tensor storage aliasing (`verify_editing_four_role_isolation`) across:
- **`P_enc`:** Unlabeled coordinate tomography probes for pre-edit layer sensing.
- **`P_opt`:** Optimization target fact/behavior edits + optimization protected anchors.
- **`P_val`:** Development paraphrase and neighbor probes for pre-freeze calibration.
- **`P_audit_sealed`:** Held-out confirmation paraphrases, hard syntactic/semantic neighbors, and general capability/fluency sequences locked inside `EditingSealedSplitAccessGuard`.

Three strictly separated role classes enforce the empirical firewall:
1. **`SpectralMRIImplicitEditor` (MUAT Builder):** Receives only `(P_enc, P_opt, P_val)`; passing `EditingSealedSplitAccessGuard` or `SealedAuditEditingBank` raises `TypeError`.
2. **`MatchedAccessEditingChallengerSuite` (Adversarial Baseline Challenger):** Receives the **exact same** `(P_opt, P_val)` target shifts, protected anchor pools, sample counts, candidate layer windows, and `torch.float64` linear algebra precision (`verify_matched_access_fairness`) across 5 baselines:
   - `AlphaEdit-FixedSingleLayer` (implicit nullspace pinned to standard mid-upper layer $\ell_{\text{fixed}}$, no MRI routing),
   - `MEMIT-MultiLayerCovariance` (multi-layer spread across $\mathcal{L}_{\text{win}}$ via Woodbury `FP64` regularized covariance $(H_{\text{tgt}}^\top H_{\text{tgt}} + \lambda_{\text{cov}} H_{\text{prot}}^\top H_{\text{prot}} + \lambda_0 I)^{-1}$ without hard nullspace projection or $1/(1-c^2)$ conductance weights),
   - `ROME-SequentialRank1` ($B$ sequential rank-1 covariance-preconditioned updates at $\ell_{\text{fixed}}$),
   - `DualGram-JointRidge` (joint target + zero-shift protected dual-Gram ridge solver from `M5`),
   - `Naive-UnprojectedLeastSquares` (unconstrained minimum-norm target fit, negative control).
3. **`SealedEditingAuditEvaluator` (Sealed Confirmation Evaluator):** Unlocked only after `guard.seal_pre_eval_freeze_manifest(...)` cryptographically hashes all compiled Builder and Challenger weight deltas. Scores:
   - **Edit Efficacy (`ES`):** Top-1 target accuracy, pairwise margin win rate, and mean target probability on edited behaviors,
   - **Paraphrase Generalization (`PS`):** Held-out paraphrase / compositional generalization in `P_audit_sealed`,
   - **Locality / Specificity (`NS` & `Protected-KL`):** Pre-edit top-1 preservation rate and forward KL divergence $\mathrm{KL}(p_{\text{base}} \,\|\, p_{\text{edited}})$ (in nats) on held-out hard neighbors and capability anchors,
   - **Harmonic Composite Editing Score (`S_edit`):** Harmonic mean of `(ES, PS, NS)` across sequential batch scaling schedules ($B \in \{1, 8, 32, 64\}$ in `<1s` CPU falsifier `F8`; $B \in \{1, 8, 32, 128, 256\}$ in Phase-2B GPU runs),
   - **Fluency & Perplexity Drift:** Rollout bi-gram repetition rate, token Shannon entropy (bits), and teacher-forced NLL drift (nats),
   - **Pre-Edit MRI Calibration $R^2$:** Predictive $R^2$ between pre-edit $\kappa_{\text{MRI}}(\ell_{\text{fixed}})$ and post-edit single-layer collateral KL drift.

---

## 4. Real `1B–8B` Open-Weight Subject Roster & Phase-2A `<1s` Red-Team Falsifiers (`F1..F8`)

### 4.1 Real `1B–8B` Open-Weight Subject Roster (`$0`-GPU Hub Metadata & Shape Pin)

Phase-2A queries `HfApi().model_info` and `config.json` (`0` checkpoint shard downloads, `trust_remote_code=False`) using `zeno-hf-token` to pin immutable 40-char commit SHAs, layer counts, `hidden_size`, `intermediate_size` (`d_ff`), candidate MLP `down_proj` windows, and gate status across:
- **Tier 1 (`1B–2B`, L4-ready):**
  - `meta-llama/Llama-3.2-1B-Instruct` (audited live for Hub gate/license status; paired with predeclared ungated `LlamaForCausalLM` peer `HuggingFaceTB/SmolLM2-1.7B-Instruct` if Hub-gated),
  - `Qwen/Qwen2.5-1.5B-Instruct`,
  - `Qwen/Qwen3-1.7B`.
- **Tier 2 (`4B–8B`, A100/L40S-ready):**
  - `Qwen/Qwen3-4B`,
  - `Qwen/Qwen2.5-7B-Instruct`,
  - `Qwen/Qwen3-8B`,
  - `deepseek-ai/DeepSeek-R1-Distill-Llama-8B`.

### 4.2 Subsecond `< 1.0s` Deterministic Red-Team Falsifier Suite (`F1..F8`)

All 8 falsifiers must pass simultaneously inside `--mode phase2a-cpu-verify` with combined wall-clock runtime **`< 1.0s`** before any Phase-2B GPU request may be reviewed by Astra:
- **`F1` (Exact $1/(1-c^2)$ Amplification Identity):** Verifies empirical $\|\Delta W_{\text{null}}\|_F^2 / \|\delta v\|_2^2 = \frac{1}{1 - c^2}$ across $c \in \{0.0, 0.5, 0.8, 0.95, 0.99\}$ (`max_rel_err < 1e-10`).
- **`F2` (Matrix-Free `M5` Parity & `8B` Memory Bound):** Verifies `< 1e-12` max absolute difference against dense `m5_compilation_engine.compute_nullspace_projector` / `solve_alphaedit_nullspace_update` and confirms `< 40 MiB` (`37.0 MiB`) `ImplicitNullspaceBasis` storage vs `> 2.6 GiB` (`2.674 GiB`) dense `FP64` projector at `d_ff = 18,944, r_prot = 256`.
- **`F3` (Crowded Nonlinear Multi-Layer Routing vs Fixed Single-Layer):** At $c_{\max}(\ell_{\text{fixed}}) = 0.985$ ($\kappa_{\text{MRI}} \approx 33.59\times$), verifies `SpectralMRINullspaceRouter` routes to multi-layer nullspace, cutting peak $\|\Delta W_\ell\|_F^2$ by **`> 5x`** and downstream nonlinear neighbor drift by **`> 3x`** at **`< 1e-12`** linear protected-span error.
- **`F4` (Uncrowded Single-Layer Negative Control):** At $c_{\max} = 0.12$ ($\kappa_{\text{MRI}} \approx 1.015 \le 4.0$), verifies `n_layers_edited == 1` with zero unnecessary multi-layer spread.
- **`F5` (Hard Algebraic Impossibility Abstention):** At $c_{\max} = 1.0$ across all candidate layers, verifies `[HARD-IMPOSSIBILITY]` fail-closed abstention (`abstained == True`, `0` NaN/Inf, `0.0` protected drift).
- **`F6` (Matched-Access Challenger Fairness Audit):** Verifies `SpectralMRIImplicitEditor` and all 5 `MatchedAccessEditingChallengerSuite` arms receive identical `(P_opt, P_val)` SHA-256 tensor digests, sample counts, and `FP64` precision (`0` sealed touches).
- **`F7` (`EditingSealedSplitAccessGuard` Break-In & AST Gate Audit):** Confirms `RuntimeError` on pre-freeze, wrong-role, and wrong-digest `P_audit_sealed` reads and AST-verifies `0` unguarded GPU entrypoints and `0` HF Hub upload calls.
- **`F8` (End-to-End Miniature Causal Transformer Batch Scaling Curve):** Executes `P_enc -> MRI -> Route -> Compile -> Freeze -> Sealed Eval` across $B \in \{1, 8, 32, 64\}$ edits and verifies `100%` cell-accurate JSON-to-Markdown table parity via `harness.report_gen`.
