# Wide `~30K` Development-Only Paradigm Ablation & Prospective Scaling-Law Measurement Report (`Suites W1–W6`)

- **Artifact JSON:** [zoo1_wide_30k_dev_exploration.json](file:///home/agent/projects/muat/milestones/06_empirical_and_open_llms/zoo1_wide_30k_dev_exploration.json) (`11,278` lines, `90` granular per-block scaling-contract rows)
- **Modal Execution App:** `ap-dkINC03ZSySAOPN5X1b03O` (`NVIDIA L4` FP32 synchronized, `605.656s` GPU elapsed, `$0.171501` provider-settled / `$0.231674` metered upper USD)
- **Runner Script:** [modal_zoo1_wide_30k_dev_exploration.py](file:///home/agent/projects/muat/milestones/scripts/modal_zoo1_wide_30k_dev_exploration.py)
- **Companion Measurement Contract:** [SCALING_LAW_MEASUREMENT_CONTRACT.md](file:///home/agent/projects/muat/milestones/06_empirical_and_open_llms/SCALING_LAW_MEASUREMENT_CONTRACT.md)
- **Companion Formal Baseline:** `WAVE-4 FIVE THEOREMS APPROVED` at `405cfc13797a22f8e62a5c7f29862947d492edf1` (`60/60` `0-sorry` Lean `v4.16.0` declarations = `33` Core `M1–M5` + `27` Wave-1..4 extensions; independently replayed by [Astra Orchestrator](t3-thread://v2/9f46d515-5210-42b7-a795-983efe4076c0/bb08651c-9bb8-418f-ad60-2cb7aafe4153) in `ap-5PxYC0vTZcs7ZHyyX1WFav` and full repository regression `ap-zokrs3VaOdrV3ZNnZJT1ov`)
- **Escrow & Sealed-Split Hygiene:** **`0` sealed/evaluator vault mounts, `0` sealed checkpoint reads, `0` audit opens.** All measurements use authorized `train_cal` / `dev_val` checkpoints (`C1-E` `dev_val` 8 independent blocks / 32 episodes, `C5B` `dev_val` 12 clusters / 24 episodes, and `S1` 2-block pilot checkpoints `26` unique weights + `4` equal-step diagnostic slots).

---

## 0. Executive Summary & Scope Guardrails

Following `C1-E` confirmatory approval (`0be48dae`, `8/8` primary gates passed, `S1 EARNED`) and the honest preregistered `S1` cold-sentinel hold (`522c44bb` / `OBS-020`: `7/30` slots [`23.33% < 85%`], `5/26` unique weights qualified, `$2.4727–$2.5763 > $2.30` projected active-rung cost, `0` native editor evaluations), this wide `~30K` development-only study executes six controlled experimental suites (`Suites W1–W6`) alongside the `60/60` formal theorem baseline and the prospective scaling-law measurement contract:

1. **Representation & Supervision (`Suite W1`):** Keyed set encoders (`DeepSets`, `1L Set-Attention`, `Unlabeled Held-Out-Response Set Autoencoder`) achieve exact architectural prompt-order invariance (`max |z - z_perm| <= 2.4e-7`), whereas unkeyed slot-indexed `Whitened PCA-8 + Ridge` collapses under prompt permutation (`0.000015 -> 0.127275` MSE on `c_mlp_30k`). Across all three supervised encoder families and both architectures, **plain probabilities outperform centered-log (`CLR`) inputs**. Breaking prompt-response pairing (`np.roll(97)`) collapses `PCA` (`11,763x` MLP / `5,019x` TF) and `DeepSets` (`56.2x` / `37.8x`), empirically illustrating Wave-4 Theorem 4 (`keyed_panel_recovery_unkeyed_ambiguity_and_unseen_mass_minimax`), while uncovering a task-specific response-multiset shortcut in `1L Set-Attention (Plain Prob)` (`2.13x` / `2.22x` degradation because `C1-E` `q=1` and `q=2` place mass on distinct output coordinates). A **truly unlabeled** held-out-response set autoencoder (`0` `(u, v)` labels during training) recovers `(u, v)` linearly with $R^2 = 0.8277$ (`c_mlp_30k`) and $R^2 = 0.8246$ (`c_tf_30k`).
2. **Where Editing Error Lives (`Suite W2`, all 8 `C1-E` `dev_val` blocks):** Cross-lineage `SharedBlockDiagSkipHyperdecoder` (`r=8`, trained across `30` unaligned `train_cal` SGD lineages) fails at **`0.300117` corner TV (`0.422815` flip TV)** — and giving it **privileged oracle coordinates** leaves it at **`0.299374` corner TV (`0.422559` flip TV)** (`OBS-021`). Conversely, source-local `closed_form_native_ridge_head` (`0.062376` TV), `source_local_lowrank_internal_plus_head` (`0.062360` TV), and `matched_direct_merged_lora_r4` (`0.061163` TV) all tie within `0.0012` TV and pass `g9` source-disagreement sibling retention (`0.820–0.846` mean, `12/16` qualifying pairs). Supplying privileged oracle coordinates reduces `closed_form_native_ridge_head` corner TV from `0.062376 -> 0.051531` (`0.010845` packet estimation gap; `0.051531` native penultimate realization floor, vs. `0.052318` for 48-step oracle-coordinate Merged-LoRA).
3. **Optimization vs. Closed-Form & Blind Probing (`Suite W3`):** Closed-form local-frame blending (`0.062376` corner TV in **`0.0316s` GPU/episode**, `0` tuning trials) matches 16-trial `PCA` and `DeepSets` latent Adam / Gauss-Newton chart search (`0.060805–0.062282` TV in `0.588–0.633s`, **`19x–20x` slower**). Omitting `q==3` source replay (`direct_unconstrained_no_replay_lora_r4_negative_control`) collapses `g9` source-disagreement sibling retention (`0.1152` corner / `0.0982` flip, `LCB <= 0.0514 <= 0.20 -> FAIL`, protected drift `0.4852` TV), validating Wave-4 Theorem 2. On probing policies (`W3B`), **`blind_boundary_stratified_32` (`0.062250` corner TV, `0.049730` `|λ|` MAE)** and **`adaptive_2stage_disagreement_16plus16` (`0.062847` corner TV, `0.031747` `|λ|` MAE)** select `100%` true joint-subdomain rows using boundary calibration disagreement alone — matching or beating `disclosed_diag32` (`0.062376` TV, `0.051942` `|λ|` MAE) without index disclosure, whereas `fixed_random_32` (`21.88%` joint rows) fails at `0.167997` TV.
4. **Candidate Incubation (`Suite W4` — `Core-Inc-1` & `Core-Inc-2`):**
   - `Core-Inc-1`: Both `active_knockout_tail64` and `balanced_weight_graph_tail64` achieve **`0.0` max gauge drift** under exact function-preserving hidden permutations/rescalings (`raw_unbalanced_svd_tail64` drifts by `4.957` MLP / `7.355` TF). On held-out native editing, all descriptors **TOST-TIE** (`δ = 0.010`, `|diff| <= 0.00056`) with `io_only` in `Regime E` and **all collapse (`0.372–0.690` target TV, `g9 <= 0.014` FAIL)** in cross-lineage `Regime S` (`OBS-022`).
   - `Core-Inc-2`: On `C1-E` `c_mlp_30k`, `learned_deepsets_latent_gauss_newton_16trials` (`0.027516` TV, `0.0%` protected failure `TV > 0.035`) and `no_search_closed_form_blend_head` (`0.027571` TV, `0.0%` failure, `19x` faster) beat `direct_hybrid_replay_merged_lora_r4` (`0.037174` TV, `75.0%` protected failure). On `C5B` (`c5_gru_31k` & `c5_tf_36k`), `pca4_pullback_gn32` achieves `0.0%` 3-constraint failure on both architectures, **but plateaus at `+0.067679` (GRU) and `+0.065339` (TF) net utility gain (`< +0.12` gate)** vs. `direct_utility_merged_lora32` (`+0.299070` GRU / `+0.214138` TF), confirming `OBS-015` across both architectures.
5. **Equal-Step `S1` Teacher Diagnostic (`Suite W5` — `DIAGNOSTIC_ONLY_ZERO_COHORT_OR_RECEIPT_CHANGE`):** Expanding payload-family diversity (`3,060 -> 7,378` disjoint families) + weight decay (`1e-4 -> 1e-2 / 3e-2`) at a fixed **`2,496`-step** budget **eliminates `x6 ± 8` nuisance sensitivity** (`mean TV: 0.2197–0.2648 -> 0.0030–0.0057` on `s1_gru_35k`; `0.0572–0.1481 -> 0.0020–0.0056` on `s1_tf_34k`) while keeping sibling-style top-1 at `100.0%`, **yet `0/12` equal-`2,496`-step runs qualify on `X_qc`** (`qc_all_js_div = 0.140–0.188`) because suppressing tuple memorization without increasing step budget / modular inductive bias leaves the discrete token embeddings prior-collapsed on the $\mathbb{F}_3$ rule (`OBS-023`).
6. **Prospective Scaling-Law & Matched-Access Pareto Frontier (`Suite W6`):**
   - Cross-verifies Astra's `26`-model `S1` KL chain-rule audit (`ap-eHTizcH6zdakiaRe3EzmNA`) to `<= 4.44e-16` residual (`98.59%` TF and `98.52%` GRU `X_qc` forward KL lies within action groups rather than coarse Ask mass).
   - Under matched exact-packet access (`0` new external target queries on both sides), **`closed_form_local_frame_blend_head` matches `48`-step Arm-6 Merged-LoRA in target KL (`0.019853` vs. `0.020534` nats corner, paired diff `-0.000680` nats; `0.003183` vs. `0.002928` nats flip, paired diff `+0.000255` nats) while cutting marginal synchronized GPU latency by `16.26x` (`16.282 ms` vs. `264.719 ms`, saving `248.436 ms/edit`, `141x` fewer analytic FLOPs, `within_packet_T_star = 0`)**.
   - Maps the $5 \times 6$ nested query-budget surface ($m \in \{4,8,16,32,48\} \times \{\text{exact}, R \in \{16,32,64,128,256\}\}$), anytime Arm-6 LoRA compute curve (`8..96` steps), and $2\times$ penultimate width-clone ridge invariance (`0.1711` unscaled operator drift vs. `<= 5.34e-12` under $k\lambda_0$ feature penalty or isometric $H/\sqrt{2}$, cross-verifying Astra `ap-N9pvvJmNJUSTe9vSCV5vfD`).

> **Mandatory Extrapolation Guardrail:** No curve in this report is a size scaling law. A 3-parameter power law $c_0 + a N^{-\alpha}$ interpolates $\le 3$ size points trivially; today `S1` is a censored teacher-pilot cell (`7/30` slots, `5/26` unique weights, `0` native editor scores) and `S2–S6` (`103K–9.97M`) are untrained/gated (`$0` spend). Size-law claims require $\ge 4$ passing size rungs validated on a held-out scale against constant/plateau alternatives.

---

## 1. Suite W1: Representation Complexity vs. Supervision, Channels & Prompt-Response Pairing (`C1-E` `dev_val`)

Evaluated across `c_mlp_30k` and `c_tf_30k` (`30` `train_cal` fit checkpoints $\to$ `48` `dev_val` test checkpoints + `32` editing episodes per architecture family; `25.92s` GPU).

### 1.1 Keyed Permutation Invariance, Plain Probabilities vs. CLR, and Broken-Pairing Falsifier

| Encoder Family | Input Channel | Arch | Random-Perm Max $\|\Delta z\|_\infty$ | Clean `(u, v)` MSE | Broken-Pairing (`roll 97`) `(u, v)` MSE | Pairing Degradation Ratio | Downstream Corner Target TV |
|---|---|---|---:|---:|---:|---:|---:|
| `Whitened PCA-8 + Ridge` (slot-indexed) | Plain Prob | `c_mlp_30k` | `n/a` (`0.127275` perm MSE) | **`0.000015`** | `0.172531` | **`11,763.3x`** | **`0.027751`** |
| `Whitened PCA-8 + Ridge` (slot-indexed) | Centered-Log (`CLR`) | `c_mlp_30k` | `n/a` (`0.221977` perm MSE) | `0.001899` | `0.264015` | `139.0x` | `0.031214` |
| `DeepSets` (keyed `(e_x, y)`) | Plain Prob | `c_mlp_30k` | **`1.2e-7`** | `0.003158` | `0.177465` | `56.2x` | `0.033510` |
| `DeepSets` (keyed `(e_x, y)`) | Centered-Log (`CLR`) | `c_mlp_30k` | **`1.2e-7`** | `0.004814` | `0.369478` | `76.8x` | `0.042162` |
| `1L Set-Attention` (keyed `(e_x, y)`) | Plain Prob | `c_mlp_30k` | **`2.4e-7`** | `0.000425` | `0.000904` | `2.13x` *(multiset shortcut)* | `0.028988` |
| `1L Set-Attention` (keyed `(e_x, y)`) | Centered-Log (`CLR`) | `c_mlp_30k` | **`2.4e-7`** | `0.000832` | `0.260187` | **`312.7x`** | `0.029944` |
| `Whitened PCA-8 + Ridge` (slot-indexed) | Plain Prob | `c_tf_30k` | `n/a` (`0.131212` perm MSE) | **`0.000035`** | `0.174337` | **`5,018.8x`** | **`0.096903`** |
| `Whitened PCA-8 + Ridge` (slot-indexed) | Centered-Log (`CLR`) | `c_tf_30k` | `n/a` (`0.131919` perm MSE) | `0.005113` | `0.207290` | `40.5x` | `0.105865` |
| `DeepSets` (keyed `(e_x, y)`) | Plain Prob | `c_tf_30k` | **`1.8e-7`** | `0.004154` | `0.157095` | `37.8x` | `0.101185` |
| `DeepSets` (keyed `(e_x, y)`) | Centered-Log (`CLR`) | `c_tf_30k` | **`1.2e-7`** | `0.023771` | `0.165359` | `6.96x` | `0.111992` |
| `1L Set-Attention` (keyed `(e_x, y)`) | Plain Prob | `c_tf_30k` | **`2.4e-7`** | `0.000330` | `0.000733` | `2.22x` *(multiset shortcut)* | `0.097117` |
| `1L Set-Attention` (keyed `(e_x, y)`) | Centered-Log (`CLR`) | `c_tf_30k` | **`2.4e-7`** | `0.035439` | `0.126067` | `3.56x` | `0.123651` |

### 1.2 Truly Unlabeled Frozen Held-Out-Response Set Autoencoder (`0` `(u, v)` Supervision Labels)

| Architecture | Permutation Max $\|\Delta z\|_\infty$ | Held-Out 96-Prompt Predictive JS | Post-Hoc Global `(u, v)` Linear Probe MSE | Global `(u, v)` Probe $R^2$ | Block 9-Axes Linear Readout MSE | Downstream Corner Target TV |
|---|---:|---:|---:|---:|---:|---:|
| `c_mlp_30k` | `1.2e-7` | `0.041896` | `0.024124` | **`0.8277`** | `0.013956` | `0.046387` |
| `c_tf_30k` | `1.2e-7` | `0.035286` | `0.024550` | **`0.8246`** | `0.013936` | `0.105375` |

- **Mechanistic Takeaways (`W1`):**
  1. On a fixed canonical probe bank $P_{\mathrm{enc}}$, plain probabilities consistently dominate `CLR` because `CLR` amplifies small boundary tail-probability fluctuations ($\log p_c$) on near-deterministic factual/inactive classes.
  2. When prompt order cannot be assumed canonical, keyed set architectures (`DeepSets` / `1L Set-Attention`) preserve exact permutation invariance (`<= 2.4e-7`).
  3. Consistent with Wave-4 Theorem 4 (`wave4_ext_26`, where unkeyed symmetric response multisets incur a $1/2$ ambiguity floor), deranging prompt keys destroys `PCA` and `DeepSets`; `1L Set-Attention (Plain Prob)` partially bypasses key pairing on `C1-E` only because `q=1` (`class 2`) and `q=2` (`class 3`) emit mass on disjoint output coordinates — a benchmark-specific coordinate asymmetry that disappears whenever distinct prompt families share output classes (as in `S1` ordinary facts).

---

## 2. Suite W2: Locating Editing Error Across All 8 Independent `C1-E` `dev_val` Blocks (`32` Episodes)

Evaluated across all `8` independent `C1-E` `dev_val` blocks (`4` `c_mlp_30k` + `4` `c_tf_30k`, `32` episodes, `16` scheduled sibling pairs / `12` qualifying pairs with $\ge 100$ source-disagreement rows; `61.29s` GPU).

| Coordinate Source | Decoder / Editor Family | Pooled Corner Target TV (95% CI) | Class-1 MAE | Corner Protected TV | Flip Target TV | Native Realization Gap TV | `g9` Source-Disagreement Corner (LCB) | `g9` Source-Disagreement Flip (LCB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `inferred_packet_coords` | `closed_form_native_ridge_head` | **`0.062376`** `[0.0354, 0.0928]` | `0.037656` | **`0.057986`** | `0.026456` | `0.034570` | **`0.8241`** (`0.6134` PASS) | **`0.8201`** (`0.6052` PASS) |
| `inferred_packet_coords` | `source_local_lowrank_internal_plus_head` | **`0.062360`** `[0.0359, 0.0929]` | `0.037645` | **`0.057958`** | `0.026458` | `0.034571` | **`0.8235`** (`0.6085` PASS) | **`0.8201`** (`0.6052` PASS) |
| `inferred_packet_coords` | `matched_direct_merged_lora_r4` (`48` steps) | **`0.061163`** `[0.0370, 0.0897]` | **`0.026349`** | `0.074622` | **`0.025132`** | `0.045017` | **`0.8325`** (`0.6305` PASS) | **`0.8459`** (`0.6594` PASS) |
| `inferred_packet_coords` | `cross_lineage_shared_block_diag_skip_r8` | `0.300117` `[0.2202, 0.3982]` | `0.159268` | `0.119426` | `0.422815` | `0.223425` | `0.6556` (`0.4310` PASS*) | `0.6254` (`0.3357` PASS*) |
| `privileged_known_oracle_coords` | `closed_form_native_ridge_head` | **`0.051531`** `[0.0300, 0.0757]` | `0.026162` | `0.055436` | `0.026456` | `0.034570` | **`0.8271`** (`0.6213` PASS) | **`0.8201`** (`0.6052` PASS) |
| `privileged_known_oracle_coords` | `source_local_lowrank_internal_plus_head` | **`0.051513`** `[0.0299, 0.0757]` | `0.026149` | `0.055406` | `0.026458` | `0.034571` | **`0.8266`** (`0.6197` PASS) | **`0.8201`** (`0.6052` PASS) |
| `privileged_known_oracle_coords` | `matched_direct_merged_lora_r4` (`48` steps) | **`0.052318`** `[0.0303, 0.0772]` | **`0.020963`** | `0.072578` | **`0.025132`** | `0.045017` | **`0.8407`** (`0.6531` PASS) | **`0.8459`** (`0.6594` PASS) |
| `privileged_known_oracle_coords` | `cross_lineage_shared_block_diag_skip_r8` | `0.299374` `[0.2205, 0.3965]` | `0.157803` | `0.119555` | `0.422559` | `0.223425` | `0.6484` (`0.4158` PASS*) | `0.6250` (`0.3348` PASS*) |

- **Per-Architecture Breakdown (`c_mlp_30k` vs. `c_tf_30k`):**
  - Under `inferred_packet_coords`, `closed_form_native_ridge_head` achieves **`0.027571` corner TV** on `c_mlp_30k` vs. **`0.097182` corner TV** on `c_tf_30k` (`matched_direct_merged_lora_r4`: `0.033290` MLP vs. `0.089036` TF; `cross_lineage_shared_block_diag_skip_r8`: `0.172643` MLP vs. `0.427591` TF).
  - Under `privileged_known_oracle_coords`, `closed_form_native_ridge_head` reaches **`0.031763` MLP / `0.071298` TF** (`0.051531` pooled), virtually identical to 48-step `matched_direct_merged_lora_r4` (`0.032706` MLP / `0.071929` TF = `0.052318` pooled).
- **Clean 3-Way Error Attribution (`OBS-021`):**
  1. **Cross-Lineage Gauge Misalignment (`~0.248` excess TV):** `SharedBlockDiagSkipHyperdecoder` trained across `30` unaligned `train_cal` SGD lineages fails (`0.2994` vs. `0.0515` TV) **even with exact oracle `(u, v, λ)` coordinates**, because each subject checkpoint has an arbitrary hidden-unit basis/gauge (Wave-3 Theorem 4, `wave3_ext_22`), so adding a shared global weight delta $\Delta W(u,v,\lambda)$ to an unaligned source checkpoint scrambles its internal representations.
  2. **Packet Surface / Coordinate Estimation Error (`~0.0108` TV):** Replacing inferred `diag32` + 9-axis packet targets with privileged oracle targets lowers local-frame corner TV from `0.062376 -> 0.051531` (`0.000` on `flip`, which needs no `λ` estimation).
  3. **Native Penultimate Realization Floor (`~0.0515` TV pooled: `0.0318` MLP / `0.0713` TF):** Even 48-step full-network Merged-LoRA given privileged oracle targets achieves `0.052318` TV, demonstrating that local-frame closed-form editing saturates the 192-prompt packet realization ceiling without gradient descent.

---

## 3. Suite W3: Latent Optimization vs. Closed-Form & Probing Policies by Separated Observation Regime (`135.76s` GPU)

### 3.1 `W3A`: Dual-Command Optimizers & `g9` Sibling Survival (`8` Blocks, `32` Episodes)

| Editor / Optimizer Arm | Corner Target TV | Corner Prot TV | Flip Target TV | Flip Prot TV | `g9` Corner (LCB) | `g9` Flip (LCB) | Survives `g9` Both? | Unique Prompts | Bwd Steps / Cmd | Tuning Trials / Cmd | GPU Sec / Dual Episode |
|---|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|
| **`no_search_closed_form_blend_head`** | `0.062376` | **`0.057986`** | `0.026456` | `0.032549` | `0.8241` (`0.6134`) | `0.8201` (`0.6052`) | **YES** | **`192`** | **`0`** | **`0`** | **`0.03163s`** |
| `pca_latent_adam_16trials` | `0.061812` | `0.059281` | `0.026562` | `0.033538` | `0.8157` (`0.6013`) | `0.8139` (`0.6011`) | **YES** | `288` | `0` | `16` | `0.58827s` |
| `pca_latent_gauss_newton_16trials` | `0.062282` | `0.059247` | `0.026362` | `0.032769` | `0.8233` (`0.6141`) | `0.8304` (`0.6176`) | **YES** | `288` | `0` | `16` | `0.61936s` |
| `learned_deepsets_latent_adam_16trials` | `0.060805` | `0.057368` | `0.026822` | `0.032766` | `0.8219` (`0.6196`) | `0.8275` (`0.6251`) | **YES** | `288` | `0` | `16` | `0.60525s` |
| `learned_deepsets_latent_gauss_newton_16trials` | `0.061246` | **`0.057333`** | `0.026430` | **`0.031875`** | `0.8267` (`0.6171`) | `0.8328` (`0.6295`) | **YES** | `288` | `0` | `16` | `0.63345s` |
| `direct_hybrid_replay_merged_lora_r4` | **`0.059488`** | `0.079229` | **`0.024446`** | `0.032160` | **`0.8583`** (`0.6841`) | **`0.8690`** (`0.7086`) | **YES** | `288` | `48` | `1` | `0.51799s` |
| `direct_unconstrained_no_replay_lora_r4_negative_control` | `0.135114` | `0.485244` | `0.059074` | `0.262312` | **`0.1152` (`0.0514`)** | **`0.0982` (`0.0378`)** | **NO (`FAIL`)** | `256` | `80` | `1` | `0.85379s` |

### 3.2 `W3B`: Probing Policies by Strictly Separated Observation Regime (`32` Interior Queries, Zero Cross-Unit Sums)

| Observation Regime | Interior 32-Query Selection Policy | Selected True Joint-Subdomain Fraction | Signed `|λ - λ̂|` MAE (95% CI) | Corner Target TV (95% CI) | Protected Drift TV | Total Sampled Draws | GPU Sec / Episode |
|---|---|---:|---:|---:|---:|---:|---:|
| **`exact_probability`** | `fixed_random_32` | `21.88%` | `0.181521` `[0.1138, 0.2618]` | `0.167997` `[0.1223, 0.2143]` | `0.057490` | `0` | `0.01875s` |
| **`exact_probability`** | `disclosed_diag32` *(C1-E baseline)* | **`100.00%`** | `0.051942` `[0.0330, 0.0721]` | `0.062376` `[0.0346, 0.0930]` | `0.057986` | `0` | `0.01854s` |
| **`exact_probability`** | **`blind_boundary_stratified_32`** *(no index disclosure)* | **`100.00%`** | `0.049730` `[0.0199, 0.0825]` | **`0.062250`** `[0.0352, 0.0928]` | `0.057994` | `0` | `0.01830s` |
| **`exact_probability`** | **`adaptive_2stage_disagreement_16plus16`** *(no disclosure)* | **`100.00%`** | **`0.031747`** `[0.0111, 0.0618]` | `0.062847` `[0.0356, 0.0944]` | `0.057955` | `0` | `0.02034s` |
| **`sampled_draws_16x_512total`** | `fixed_random_32` | `21.88%` | `0.597523` `[0.4428, 0.7674]` | `0.163312` `[0.1262, 0.2107]` | `0.057421` | `512` | `0.01893s` |
| **`sampled_draws_16x_512total`** | `disclosed_diag32` | `100.00%` | `0.502607` `[0.3373, 0.6678]` | `0.118944` `[0.1016, 0.1354]` | `0.058319` | `512` | `0.01873s` |
| **`sampled_draws_16x_512total`** | `blind_boundary_stratified_32` | `100.00%` | `0.523457` `[0.4457, 0.6108]` | `0.119043` `[0.0995, 0.1397]` | `0.058381` | `512` | `0.01860s` |
| **`sampled_draws_16x_512total`** | `adaptive_2stage_disagreement_16plus16` | `100.00%` | **`0.424374`** `[0.3389, 0.5116]` | **`0.109525`** `[0.0884, 0.1303]` | `0.058244` | `512` | `0.02090s` |
| **`sampled_draws_64x_2048total`** | `fixed_random_32` | `21.88%` | `0.402590` `[0.2666, 0.5712]` | `0.162814` `[0.1018, 0.2268]` | `0.058180` | `2,048` | `0.01859s` |
| **`sampled_draws_64x_2048total`** | `disclosed_diag32` | `100.00%` | `0.172149` `[0.1077, 0.2393]` | `0.072461` `[0.0502, 0.0969]` | `0.058015` | `2,048` | `0.01846s` |
| **`sampled_draws_64x_2048total`** | **`blind_boundary_stratified_32`** | **`100.00%`** | **`0.153506`** `[0.1090, 0.1986]` | **`0.069899`** `[0.0459, 0.0972]` | `0.058027` | `2,048` | `0.01839s` |
| **`sampled_draws_64x_2048total`** | `adaptive_2stage_disagreement_16plus16` | `100.00%` | `0.173431` `[0.1462, 0.2018]` | `0.073735` `[0.0510, 0.0998]` | `0.058048` | `2,048` | `0.02070s` |

- **Scientific Implication for Prospective Design B (`C1-B`):** Disclosed diagnostic index lists (`diag32`) are **unnecessary**: ranking prompts purely by boundary-calibration-model sensitivity (`blind_boundary_stratified_32` or `adaptive_2stage_disagreement_16plus16`) recovers `100%` of the joint interaction subdomain blind and lowers exact-probability signed `|λ|` MAE from `0.051942 -> 0.031747`!

---

## 4. Suite W4: Candidate Incubation (`Core-Inc-1` & `Core-Inc-2`, `124.06s` GPU)

### 4.1 `Core-Inc-1`: Active Causal Subcircuit Knockout vs. Gauge-Balanced Weight-Graph vs. I/O-Only

1. **Gauge Invariance & Active-Toggle Verification (`PASS` on both `c_mlp_30k` & `c_tf_30k`):**
   - Exact hidden permutation + positive diagonal rescaling (`functional_io_max_diff = 3.6e-7` MLP / `2.5e-7` TF):
     - `active_knockout_tail64_max_gauge_diff`: **`0.000000`** (`c_mlp_30k`), **`0.000000`** (`c_tf_30k`).
     - `balanced_weight_graph_tail64_max_gauge_diff`: **`0.000000`** (`c_mlp_30k`), **`0.000000`** (`c_tf_30k`).
     - `raw_unbalanced_svd_tail64_max_gauge_diff`: **`4.957031`** (`c_mlp_30k`), **`7.355469`** (`c_tf_30k`) — gauge-fragile as predicted!
   - Non-degeneracy vs. I/O-only (`L2` distance on tail-64): `2.7935` (`ko vs io`) / `5.0691` (`bal vs io`) on `c_mlp_30k`; `2.7709` (`ko vs io`) / `12.8724` (`bal vs io`) on `c_tf_30k`.
2. **Held-Out Native Sibling Editing (`Regime E` vs. `Regime S`, `16` episodes / `4` blocks per architecture):**

| Architecture | Regime | Descriptor Arm (`512 B` budget) | Corner Target TV (95% CI) | Protected Drift TV | `g9` Sibling Retention (LCB) | TOST vs. `io_only` (`δ = 0.010`) |
|---|---|---|---:|---:|---:|---|
| `c_mlp_30k` | `Regime E` | `io_only_matched_224calls_512B` | `0.027602` `[0.0260, 0.0297]` | `0.013833` | `1.0000` (`1.0000` PASS) | Reference |
| `c_mlp_30k` | `Regime E` | `active_knockout_plus_io_224calls_512B` | `0.027595` `[0.0259, 0.0297]` | `0.013763` | `1.0000` (`1.0000` PASS) | **`TIE`** (`+0.000008`, `[-0.00016, +0.00014]`) |
| `c_mlp_30k` | `Regime E` | `gauge_balanced_weight_graph_plus_io_192calls_512B` | `0.027747` `[0.0262, 0.0298]` | `0.013887` | `1.0000` (`1.0000` PASS) | **`TIE`** (`-0.000144`, `[-0.00037, +0.00008]`) |
| `c_mlp_30k` | `Regime E` | `raw_unbalanced_weight_svd_plus_io_192calls_512B` | `0.027510` `[0.0258, 0.0297]` | `0.013816` | `1.0000` (`1.0000` PASS) | `n/a` (gauge-fragile control) |
| `c_mlp_30k` | `Regime S` | `io_only_matched_224calls_512B` | `0.421037` `[0.2637, 0.5784]` | `0.693404` | `0.0000` (`0.0000` FAIL) | Reference |
| `c_mlp_30k` | `Regime S` | `active_knockout_plus_io_224calls_512B` | `0.461932` `[0.3889, 0.5379]` | `0.697806` | `-0.0079` (`-0.0197` FAIL) | `INCONCLUSIVE` (`-0.040894`) |
| `c_mlp_30k` | `Regime S` | `gauge_balanced_weight_graph_plus_io_192calls_512B` | `0.445700` `[0.3958, 0.5147]` | `0.707033` | `0.0000` (`0.0000` FAIL) | `INCONCLUSIVE` (`-0.024663`) |
| `c_mlp_30k` | `Regime S` | `raw_unbalanced_weight_svd_plus_io_192calls_512B` | `0.690471` `[0.6038, 0.7847]` | `0.739900` | `-0.0010` (`-0.0059` FAIL) | `n/a` |
| `c_tf_30k` | `Regime E` | `io_only_matched_224calls_512B` | `0.097228` `[0.0654, 0.1290]` | `0.103070` | `0.7378` (`0.4934` PASS) | Reference |
| `c_tf_30k` | `Regime E` | `active_knockout_plus_io_224calls_512B` | `0.097676` `[0.0663, 0.1290]` | `0.103740` | `0.7338` (`0.4873` PASS) | **`TIE`** (`-0.000448`, `[-0.00126, +0.00007]`) |
| `c_tf_30k` | `Regime E` | `gauge_balanced_weight_graph_plus_io_192calls_512B` | `0.097784` `[0.0664, 0.1291]` | `0.103120` | `0.7382` (`0.4922` PASS) | **`TIE`** (`-0.000556`, `[-0.00111, -0.00008]`) |
| `c_tf_30k` | `Regime S` | `io_only_matched_224calls_512B` | `0.371798` `[0.2761, 0.4674]` | `0.686536` | `0.0145` (`-0.0037` FAIL) | Reference |
| `c_tf_30k` | `Regime S` | `active_knockout_plus_io_224calls_512B` | `0.399308` `[0.2936, 0.5051]` | `0.682448` | `0.0000` (`0.0000` FAIL) | `INFERIOR` (`-0.027511`) |
| `c_tf_30k` | `Regime S` | `gauge_balanced_weight_graph_plus_io_192calls_512B` | `0.447650` `[0.3876, 0.5077]` | `0.685782` | `0.0000` (`0.0000` FAIL) | `INFERIOR` (`-0.075852`) |

### 4.2 `Core-Inc-2`: Pullback Trust-Region `Latent-GN` on `C1-E` and `C5B` (`dev_val`)

- **On `C1-E` (`c_mlp_30k` & `c_tf_30k`):**
  - `c_mlp_30k`: `learned_deepsets_latent_gauss_newton_16trials` (`0.027516` corner TV, `0.0%` protected failure `TV > 0.035`, `0.364s`) and `no_search_closed_form_blend_head` (`0.027571` corner TV, `0.0%` protected failure, **`0.019s`**) beat `direct_hybrid_replay_merged_lora_r4` (`0.037174` corner TV, `75.0%` protected failure `TV > 0.035`, `0.333s`) and `pca_latent_gauss_newton_16trials` (`0.027556` TV, `12.5%` protected failure, `0.370s`).
  - `c_tf_30k`: `learned_deepsets_latent_gauss_newton_16trials` achieves `0.094975` corner TV (`0.903s`) vs. `no_search_closed_form_blend_head` `0.097182` (`0.044s`), `pca_latent_gauss_newton_16trials` `0.097009` (`0.869s`), and `direct_hybrid_replay_merged_lora_r4` `0.081802` (`0.703s`; all four incur `100%` `TV > 0.035` on `c_tf_30k`'s harder corner protected distribution).
- **On `C5B` Multi-Constraint Utility Optimization (`c5_gru_31k` & `c5_tf_36k`, `12` episodes / `6` clusters per architecture):**

| Architecture | Method | Net Utility Gain Mean (95% CI) | One-Sided 95% LCB (vs. `+0.12` Gate) | 3-Constraint Failure Rate | Mean Search GPU Sec |
|---|---|---:|---:|---:|---:|
| `c5_gru_31k` | `pca4_pullback_gn32` | `+0.067679` `[+0.0608, +0.0765]` | `+0.061486` *(misses `+0.12`)* | **`0.00%`** (`0/12`) | `0.40074s` |
| `c5_gru_31k` | `direct_utility_merged_lora32` | **`+0.299070`** `[+0.2453, +0.3590]` | **`+0.252392`** *(clears `+0.12`)* | `8.33%` (`1/12`) | **`0.19359s`** |
| `c5_tf_36k` | `pca4_pullback_gn32` | `+0.065339` `[+0.0436, +0.0846]` | `+0.047300` *(misses `+0.12`)* | **`0.00%`** (`0/12`) | `0.76893s` |
| `c5_tf_36k` | `direct_utility_merged_lora32` | **`+0.214138`** `[+0.1182, +0.3101]` | **`+0.133169`** *(clears `+0.12`)* | **`0.00%`** (`0/12`) | **`0.43472s`** |

---

## 5. Suite W5: Equal-`2,496`-Step `S1` Teacher Curriculum & Regularization Diagnostic (`164.17s` GPU)

> **Scope Disclaimer (`DIAGNOSTIC_ONLY_ZERO_COHORT_OR_RECEIPT_CHANGE`):** The frozen `S1` cold-sentinel receipt ([zoo1_s_c1e_s1_sentinel_receipt.json](file:///home/agent/projects/muat/milestones/06_empirical_and_open_llms/zoo1_s_c1e_s1_sentinel_receipt.json), `SHA-256: 7e84b6c8...`, `7/30` slots qualified) remains permanently preserved and untouched. Any revised `S1-R` teacher/compute recipe requires its own fresh frozen preregistration, updated budget reservation arithmetic, and independent cold pilot.

Evaluated at an **identical `2,496`-gradient-step budget** (`batch_size = 128`) across `4` `S1` pilot slots (`7,378` disjoint unused common training payload families vs. `3,060` baseline families; `76` exact `x6 ± 8` nuisance counterfactual pairs per model):

| Pilot Subject (`u, v`) | Equal-`2,496`-Step Recipe | Train GPU Sec | `X_qc` All-Row JS (`<= 0.035`) | `X_qc` Present Top-1 (`>= 0.90`) | `X_qc` Ordinary Fact Top-1 | `X_qc` Sibling-Style Top-1 | `x6 ± 8` Nuisance Mean TV | `x6 ± 8` Nuisance Flip Rate | Qualified? |
|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `s1_gru_35k` `os05_low` `(0.5, 0.5)` | `baseline_3060fam_x8_wd1e4` | `8.71s` | `0.146521` | `0.385185` | `0.311065` | `0.967213` | `0.219673` | `43.42%` | NO |
| `s1_gru_35k` `os05_low` `(0.5, 0.5)` | `wider_7378fam_x4_wd1e2` | `8.83s` | `0.140062` | `0.112963` | `0.000000` | **`1.000000`** | **`0.003464`** | **`0.00%`** | NO |
| `s1_gru_35k` `os05_low` `(0.5, 0.5)` | `wider_7378fam_resampled_wd3e2` | `8.64s` | `0.139899` | `0.112963` | `0.000000` | **`1.000000`** | **`0.003047`** | **`0.00%`** | NO |
| `s1_gru_35k` `src_high_s0` `(0.0, 0.75)` | `baseline_3060fam_x8_wd1e4` | `8.70s` | `0.187991` | `0.499074` | `0.435282` | **`1.000000`** | `0.264809` | `34.21%` | NO |
| `s1_gru_35k` `src_high_s0` `(0.0, 0.75)` | `wider_7378fam_x4_wd1e2` | `8.73s` | `0.187959` | `0.396296` | `0.319415` | **`1.000000`** | **`0.012401`** | `25.00%` | NO |
| `s1_gru_35k` `src_high_s0` `(0.0, 0.75)` | `wider_7378fam_resampled_wd3e2` | `8.72s` | `0.187408` | `0.398148` | `0.321503` | **`1.000000`** | **`0.005655`** | **`6.58%`** | NO |
| `s1_tf_34k` `os05_low` `(0.5, 0.5)` | `baseline_3060fam_x8_wd1e4` | `18.16s` | `0.145111` | `0.238889` | `0.141962` | **`1.000000`** | `0.057205` | `27.63%` | NO |
| `s1_tf_34k` `os05_low` `(0.5, 0.5)` | `wider_7378fam_x4_wd1e2` | `18.47s` | `0.139941` | `0.112963` | `0.000000` | **`1.000000`** | **`0.003649`** | **`0.00%`** | NO |
| `s1_tf_34k` `os05_low` `(0.5, 0.5)` | `wider_7378fam_resampled_wd3e2` | `18.40s` | `0.139832` | `0.112963` | `0.000000` | **`1.000000`** | **`0.002035`** | **`0.00%`** | NO |
| `s1_tf_34k` `src_high_s0` `(0.0, 0.75)` | `baseline_3060fam_x8_wd1e4` | `18.67s` | `0.195807` | `0.407407` | `0.331942` | **`1.000000`** | `0.148088` | `35.53%` | NO |
| `s1_tf_34k` `src_high_s0` `(0.0, 0.75)` | `wider_7378fam_x4_wd1e2` | `18.60s` | `0.187530` | `0.389815` | `0.312109` | **`1.000000`** | **`0.006406`** | **`9.21%`** | NO |
| `s1_tf_34k` `src_high_s0` `(0.0, 0.75)` | `wider_7378fam_resampled_wd3e2` | `18.64s` | `0.187406` | `0.385185` | `0.306889` | **`1.000000`** | **`0.005563`** | `15.79%` | NO |

- **Mechanistic Finding (`OBS-023`):** At a fixed `2,496`-step budget, widening payload-family coverage (`3,060 -> 7,378`) + weight decay (`1e-2 / 3e-2`) **eliminates `x6 ± 8` nuisance sensitivity (`mean TV -> 0.002–0.012`)**, proving the nuisance sensitivity in `OBS-020` was indeed driven by under-regularized narrow-family overfitting — **but** discrete token embeddings (`0..23` as unstructured categorical IDs) require a longer grokking horizon (more steps) or structured scalar/Fourier token features to learn $(x_1 + 2x_2 + 1) \bmod 3$ once tuple memorization is suppressed!

---

## 6. Suite W6: Prospective Scaling-Law Apparatus, Matched-Access Pareto Frontier & Nested Query/Compute Curves (`94.46s` GPU)

### 6.1 Cross-Verification of `26`-Model Cached `S1` Pilot KL Chain-Rule & Storage Audit (Reproducing Astra `ap-eHTizcH6zdakiaRe3EzmNA`)

| Architecture (`N_subject`) | FP32 Tensor Bytes (MiB) | Disk Container Bytes | Qualified Slots / Distinct | Train `24,480` KL (nats) | `X_qc` `2,160` Forward KL (nats) | Coarse Ask-Mass KL (nats) | Within-Group Conditional KL (nats) | Within-Group KL Share | Max Chain-Rule Residual | Row Status (`T*` / Editor KL) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `s1_tf_34k` (`33,976`) | `135,904` (`0.129608`) | `144,393` | `2/15` (`1/13`) | `0.096672` | **`0.724278`** | `0.010178` | **`0.714100`** | **`98.59%`** | `4.44e-16` | `CENSORED_TEACHER_PILOT` (`null`) |
| `s1_gru_35k` (`35,608`) | `142,432` (`0.135834`) | `146,940` | `5/15` (`4/13`) | `0.010336` | **`0.367807`** | `0.005441` | **`0.362366`** | **`98.52%`** | `1.11e-16` | `CENSORED_TEACHER_PILOT` (`null`) |

### 6.2 Four-Term Common-Unit Cost Law & Matched-Access Pareto Frontier vs. Arm-6 Direct Merged-LoRA (`NVIDIA L4` FP32 Synchronized, `32` Episodes Across `8` Blocks)

Subject baseline oracle capacity floor across all `8` `C1-E` `dev_val` blocks: **`0.004781` nats** (`95% CI [0.00122, 0.00900]`). Common per-block online packet setup: $A_{\mathrm{block}} = 73.06\text{ ms}$ (`1,760` forwards across `10` offline block calibration teachers; offline teacher training GPU-ms = `null` in read-only run), $A_{\mathrm{subject}} = 2.852\text{ ms}$ (`192` $P_{\mathrm{enc}}$ forwards).

| Editing Paradigm (`exact_prob_diag32 + axes9`) | Corner Target KL (nats) | Paired Excess KL vs. Arm 6 Corner / Flip (nats) | Corner Prot Drift KL (nats) | Persistent Operator Bytes (MiB) | Peak Working CUDA Bytes | Analytic Marginal FLOPs | Synchronized Marginal $c_{\mathrm{edit}}$ (ms) | Marginal Saving $b - c$ vs. Arm 6 (ms) | Matched-Access Within-Packet $T^*$ (`0` New Target Queries Both Sides) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`closed_form_local_frame_blend_head`** | **`0.019853`** (`0.00649` coarse + `0.01337` cond) | **`-0.000680`** / **`+0.000255`** *(matched `<= 0.015`)* | `0.046739` | **`0`** (`0.000`) | **`8.82 MB`** | **`78.90M`** (`0` bwd) | **`16.282 ms`** | **`+248.436 ms`** (`16.26x` faster) | **`0` (`DOMINATES_WITHIN_PACKET`)** *(all-in teacher `T* = null`)* |
| **`source_local_lowrank_internal_r8_plus_head`** | **`0.019845`** (`0.00647` coarse + `0.01337` cond) | **`-0.000688`** / **`+0.000257`** *(matched `<= 0.015`)* | **`0.046682`** | **`0`** (`0.000`) | `106.81 MB` | `310.86M` (`1` bwd) | **`20.038 ms`** | **`+244.681 ms`** (`13.21x` faster) | **`0` (`DOMINATES_WITHIN_PACKET`)** *(all-in teacher `T* = null`)* |
| `same_packet_matched_access_direct_merged_lora_r4` (`48` steps, **Arm 6**) | `0.020534` (`0.00287` coarse + `0.01766` cond) | `0.000000` / `0.000000` *(Reference)* | `0.046816` | `0` (`0.000`) | `13.38 MB` | `11,134.40M` (`48` bwd) | `264.719 ms` | `0.000 ms` | `0` (`REFERENCE_BASELINE_ARM6`) |
| `pca3_pullback_latent_gn16` (`+30` global `train_cal` teachers) | `0.019859` (`0.00644` coarse + `0.01342` cond) | `-0.000675` / `+0.000252` *(matched `<= 0.015`)* | `0.047604` | `49,152` (`0.0469`) | `9.23 MB` | `1,855.73M` (`0` bwd) | `316.605 ms` | `-51.886 ms` *(slower)* | `null` (`OFFLINE_TEACHER_SETUP_UNMEASURED`) |
| `cross_lineage_shared_block_diag_skip_r8` (`+30` global teachers, `6,448 ms` fit) | `0.298081` (`0.22415` coarse + `0.07393` cond) | `+0.277548` / `+0.576377` *(unmatched!)* | `0.116131` | `763,652` (`0.7283`) | `8.98 MB` | `0.38M` (`0` bwd) | `13.215 ms` | `+251.504 ms` *(invalid quality)* | **`null` (`UNMATCHED_QUALITY_NO_CROSSOVER`)** |

### 6.3 Frozen Nested Query-Budget Surface (`blind_boundary_stratified` Prefix $m \in \{4, 8, 16, 32, 48\}$)

Mean Corner Target Oracle KL (nats) / Full TV / Signed `|λ - λ̂|` MAE across all `32` `C1-E` `dev_val` episodes:

| Nested Interior Prefix $m$ | Exact Probability (`0` draws) | Sampled `R=16` (`16m` draws) | Sampled `R=32` (`32m` draws) | Sampled `R=64` (`64m` draws) | Sampled `R=128` (`128m` draws) | Sampled `R=256` (`256m` draws) |
|---:|---:|---:|---:|---:|---:|---:|
| **`m = 4`** | **`0.02017` KL** / `0.06278` TV / `0.1381` `|Δλ|` | `0.27038` KL / `0.17156` TV (`64`d) | `0.14245` KL / `0.14177` TV (`128`d) | `0.04648` KL / `0.09648` TV (`256`d) | **`0.03297` KL** / **`0.08615` TV** (`512`d) | `0.02227` KL / `0.06848` TV (`1024`d) |
| **`m = 8`** | **`0.01941` KL** / `0.06149` TV / `0.0769` `|Δλ|` | `0.08989` KL / `0.13233` TV (`128`d) | `0.06141` KL / `0.10313` TV (`256`d) | **`0.02962` KL** / **`0.08551` TV** (`512`d) | `0.02478` KL / `0.07602` TV (`1024`d) | `0.02080` KL / `0.06516` TV (`2048`d) |
| **`m = 16`** | **`0.01998` KL** / `0.06253` TV / `0.0535` `|Δλ|` | `0.06613` KL / `0.12457` TV (`256`d) | `0.03702` KL / `0.09565` TV (`512`d) | `0.02385` KL / `0.07547` TV (`1024`d) | `0.02351` KL / `0.07109` TV (`2048`d) | `0.02103` KL / `0.06474` TV (`4096`d) |
| **`m = 32`** | **`0.01985` KL** / `0.06225` TV / `0.0497` `|Δλ|` | `0.04657` KL / `0.11386` TV (`512`d) | `0.03002` KL / `0.08637` TV (`1024`d) | **`0.02103` KL** / **`0.06787` TV** (`2048`d) | **`0.02032` KL** / **`0.06402` TV** (`4096`d) | `0.02010` KL / `0.06309` TV (`8192`d) |
| **`m = 48`** | **`0.01973` KL** / `0.06199` TV / **`0.0462` `|Δλ|`** | `0.04275` KL / `0.11186` TV (`768`d) | `0.02854` KL / `0.08672` TV (`1536`d) | `0.02043` KL / `0.06561` TV (`3072`d) | `0.02004` KL / `0.06365` TV (`6144`d) | **`0.01971` KL** / **`0.06223` TV** (`12288`d) |

- **Allocation Discovery at Fixed `512` Total Draws:** Concentrating repeats on fewer blind-ranked high-leverage joint prompts (`m=4, R=128`: **`0.03297` KL / `0.08615` TV** or `m=8, R=64`: **`0.02962` KL / `0.08551` TV**) substantially outperforms `m=32, R=16` (`0.04657` KL / `0.11386` TV) because the `0.15` Dirichlet pseudocount shrinkage toward uniform decays as $O(1/R)$!

### 6.4 Anytime Equal-Compute Arm-6 Merged-LoRA Curve & Width-Clone Ridge Invariance

1. **Anytime Equal-Compute Same-Packet Arm-6 Merged-LoRA (`16` episodes across `8` blocks):**
   - `8` steps (`54.91 ms`, `1.86B` FLOPs): `0.084008` nats target KL, `0.082586` nats protected drift (`4.23x` worse target KL at `3.37x` the latency of `16.28 ms` closed-form!).
   - `16` steps (`94.77 ms`, `3.71B` FLOPs): `0.041495` nats target KL, `0.063533` nats protected drift.
   - `32` steps (`181.57 ms`, `7.42B` FLOPs): `0.022350` nats target KL, `0.044370` nats protected drift.
   - **`48` steps (`267.55 ms`, `11.13B` FLOPs): `0.019166` nats target KL, `0.042075` nats protected drift (sweet spot).**
   - `96` steps (`522.54 ms`, `22.27B` FLOPs): `0.022058` nats target KL, `0.063610` nats protected drift (192-prompt overfitting onset).
2. **$2\times$ Penultimate Width-Clone Ridge Invariance & Internal Rank Grid (Cross-Verifying Astra `ap-N9pvvJmNJUSTe9vSCV5vfD`):**
   - Function-preserving $2\times$ penultimate channel duplication (`[H, H]` with output weights halved; max source logit diff `<= 5.33e-15`):
     - Unscaled fixed ridge `0.35` shifts the fitted logit-shift hat matrix in operator norm by median **`0.171086` (`c_mlp_30k`)** and **`0.171110` (`c_tf_30k`)**.
     - Feature-clone-proportional ridge $k\lambda_0$ (bias column unpenalized/fixed) restores exact invariance (`max opnorm diff = 1.88e-12` MLP, `2.04e-13` TF), as does isometric $H/\sqrt{2}$ duplication (`5.34e-12` MLP, `4.78e-13` TF).
   - Across `internal_rank in {2, 4, 8, 16}`, corner target KL is invariant to `2e-6` nats (`0.003903–0.003904` MLP, `0.035447–0.035449` TF), confirming `rank=2..4` suffices for local-frame internal updates at `~30K`.

---

## 7. Reconciled Modal Billing & Hard `$18.00` Budget Accounting

| Budget Line Item | Provider-Settled USD | Effective All-In USD (Frozen By-App Reservation Rule) | Cap / Subcap Status |
|---|---:|---:|---|
| `C1-E` Confirmatory Cycle (incl. external verifier apps) | `$1.552083` | **`$1.795202`** | Closed (`< $2.50` `C1-E` cap) |
| `S1` Cold Sentinel + External `S1` Verifiers + Append-Only Failed Reservations | `$1.150541` (`+$0.128058` `S1`-tagged verifiers) | **`$2.864069`** | `S1` Cohort HELD (`> $2.30` `S1` subcap; `0` sealed looks) |
| Dedicated Wide `~30K` Dev Exploration Ledger (`Suites W1–W6`, incl. `ap-dkINC03ZSySAOPN5X1b03O` `$0.171501` settled / `$0.231674` reserved) | `$0.689520` | **`$1.400840`** *(of which `$0.689520` is also conservatively counted inside unapportioned external `S` apps)* | Completed (`0` vault mounts) |
| **Combined `C1-E + S` Runner Effective Ledger** | — | **`$4.659271`** (`$13.340729` headroom below `$18.00`) | **PASS (`<= $18.00`)** |
| **Ultra-Conservative Double-Unadjusted Sum (`C1-E + S + Exploration Reservations`)** | — | **`$6.060111`** (`$11.939889` headroom below `$18.00`) | **PASS (`<= $18.00`)** |

---

## 8. Prospective Next-Gate Options (No Unilateral Cohort Launch)

1. **Option 1 — Fresh Preregistered `S1-R` Teacher Recipe + Cold Pilot (`<= 10M` Scaling Gate Prerequisite):**
   - Address `OBS-020` + `OBS-023` before any `S1` native editor evaluation by preregistering a fresh `S1-R` teacher design (`7,378` common families + weight decay `1e-2` to eliminate `x6 ± 8` nuisance reliance, paired with either a sufficient step horizon `~6,000–8,000` steps or structured modular/scalar token input features so the $\mathbb{F}_3$ rule groks cleanly within `< 12s/model`, plus realistic worker/subcap reservation bounds inside the remaining `~$11.94–$13.34` headroom).
2. **Option 2 — Fresh Preregistered `~30K` Blind Sampled Replication (`C1-B`):**
   - Test `Suite W3B`/`W6.3`'s blind boundary-stratified high-repeat probing discovery (`m=8..16` blind-selected joint prompts $\times R=64..128$ draws, `0` disclosed `diag32` indices) on a fresh zero-overlap `~30K` confirmatory bank.
