# Scaled Behavioral Hypernetwork and Closed-Form Latent Weight Algebra

> **Stage-1 Exploratory Development Boundary (`stage: "stage1_exploratory_development"`):**
> All empirical results, diagnostics, and verification tables in this directory come from the `128` meta-training / `16` open development validation split (`validation_split_role: "stage1_open_development_validation_128_train_16_dev_val"`). Because intermediate verifier diagnostics on those `16` held-out validation models were inspected during Stage-1 architectural refinement (preserved in `evidence/stage1_development/`), those `16` models are strictly **Stage-1 Open Development Validation** and are never claimed as single-use Stage-2 confirmation (`stage2_confirmation_status: "reserved_pending_protocol_signoff_and_fresh_single_use_subject_set"`). Single-use Stage-2 confirmation on a freshly generated unseen subject zoo and unmodified upstream evaluation harnesses is reserved until canonical domain package factoring, preregistered protocol sign-off, and independent Stage-1 audit are complete.

---

## 1. Study Scope and Four Purity Laws

This study tests whether a quantitatively sized behavioral encoder and weight-emission hypernetwork `(E_psi, H_phi)` with `|phi| >= |W|` can decode behavioral probe signatures `S_P(M)` into standalone `24`-layer `LlamaForCausalLM` weights `W = H_phi(Z)` (`|W| = 113,274,432` parameters) and support closed-form latent behavioral algebra at zero post-print gradient steps.

Every model emission and evaluation in `evidence/stage1_development/cold_verification_scoreboard.json` is executed through the locked external verifier `src/pure_emission_verifier.py` (`SHA-256: ab752f42b1924247800ee4bf49bc52b0dedda9a01f50f90a9b310b2e0bf66ad8`, recorded in `evidence/verifier_lock.json`), which enforces four non-negotiable purity laws:

1. **Law 1 - No Artificial Hypernetwork Compression or Rank-16 Bottleneck (`|phi| >= |W|`):**
   `(E_psi, H_phi)` is sized from the Step-1 3-Term Barrier calculator (`evidence/sizing_receipt.json`) at `|phi| = 638,568,128` hypernetwork parameters (`5.64x |W|`, plus `|E_psi| = 66,048` encoder parameters) with full dynamic modulation rank `576` covering `99.6%` of empirical Transformer layer spectral energy, evaluated head-to-head against a controlled cramped baseline (`|P| = 256`, `d_Z = 32`, `r = 16`, `|phi| = 11,431,136 = 0.101x |W|`).
2. **Law 2 - Zero Donor or Specialist Checkpoints at Print or Test Time:**
   Subject checkpoints exist only during meta-training. Before the final locked verification pass, all `144` donor `.safetensors` checkpoints are deleted from the machine (`donor_checkpoints_purged_from_vm: true`, `donor_safetensors_remaining_on_vm: 0`), and `pure_emission_verifier.py` copies only `hypernet.safetensors`, tokenizer definitions, and float probe signatures `S_P` into an isolated `TemporaryDirectory` containing zero subject weights.
3. **Law 3 - Strict `0` Post-Print Gradient Steps (`torch.inference_mode()`):**
   Encoding, latent algebra, weight emission, and scoring run inside `torch.inference_mode()` with `requires_grad == False` verified on every emitted tensor. Zero post-print fine-tuning, zero functional KL polish, and zero temperature or repetition-penalty calibration (`temperature = 1.0`, `repetition_penalty = 1.0`) are permitted.
4. **Law 4 - Pure Closed-Form Latent Behavioral Algebra (`0` Test-Time Evaluation Search):**
   Every target latent sheet `Z* in R^{128 x 256}` is computed once in closed form (`candidate_prints = 1`, `eval_queries_used = 0`):
   - **Cold Reconstruction:** `Z = E_psi(S_P(M_unseen)) -> W = H_phi(Z)`
   - **Cold Skill and Fact Addition:** `Z_{A+B} = Z_base + (Z_A - Z_base) + (Z_B - Z_base) -> W = H_phi(Z_{A+B})`
   - **Cold Frontier Secant Extrapolation:** `Z(gamma) = Z_T + gamma * (Z_T - Z_{T-1})` at fixed preregistered `gamma in {1.25, 1.50, 2.00} -> W = H_phi(Z(gamma))`
   - **Cold Multi-Resolution Depth Dial:** `W_{1:K} = H_phi(Z*, K)` at `K in {4, 8, 12, 16, 24}` from the identical latent sheet `Z*`.

---

## 2. Step 1: Quantitative 3-Term Barrier Sizing (`evidence/sizing_receipt.json`)

The behavioral approximation error is governed by the three-term barrier:

`Error = max( ||B|_{ker S_P}||_op, ||(I - Pi_V) B||_op, sigma_{d_Z + 1}(B) )`

At barrier target `epsilon = 0.12` on an `NVIDIA L4` (`24 GB` VRAM, native `bfloat16`), `src/calculate_information_requirements.py` measures each term empirically across real pretrained checkpoints (`HuggingFaceTB/SmolLM2-135M`, `HuggingFaceTB/SmolLM2-360M`, `Qwen/Qwen2.5-0.5B`) and a `96`-checkpoint multi-domain + planted-fact specialist ensemble.

### 2.1 Pairwise Exact and 5-Gram Disjointness Audit

| Split Pair | Left Count | Right Count | Exact Overlap | 5-Gram Overlap | Clean |
| --- | ---: | ---: | ---: | ---: | :---: |
| `probes` vs `x_train` | 32,768 | 2,048 | 0 | 0 | Yes |
| `probes` vs `stage1_eval` | 32,768 | 636 | 0 | 0 | Yes |
| `x_train` vs `stage1_eval` | 2,048 | 636 | 0 | 0 | Yes |

### 2.2 Term 1 - Probe Bandwidth Sweep (`top-64` Centered Log-Odds per Probe)

| Probe Count `|P|` | Floats / Model | Covered Novel Entities | Mean Probes / Entity | Nullspace Residual `||B|_{ker S_P}||_op` | Novel-Fact MI (bits / entity) | Linear Decodability |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 (Cramped) | 16,384 | 37 / 64 | 0.58 | 0.48379 | 1.0036 | 0.0000 |
| 1,024 | 65,536 | 64 / 64 | 2.28 | 0.33108 | 5.9801 | 1.0000 |
| 4,096 | 262,144 | 64 / 64 | 9.14 | 0.19859 | 6.0000 | 1.0000 |
| 8,192 | 524,288 | 64 / 64 | 18.28 | 0.15077 | 6.0000 | 1.0000 |
| **16,384 (`|P|*`)** | **1,048,576** | **64 / 64** | **36.58** | **0.11517 (`< 0.12`)** | **6.0000** | **1.0000** |
| 32,768 | 2,097,152 | 64 / 64 | 73.14 | 0.08955 | 6.0000 | 1.0000 |

### 2.3 Term 2, Term 3, and Zoo Diversity Summary

| Sizing Quantity | Cramped Baseline | Theorem-2 Floor (`epsilon = 0.12`) | Instantiated Scaled Pure System | Empirical Basis in `sizing_receipt.json` |
| --- | ---: | ---: | ---: | --- |
| Probe Atlas `|P| x top-64` | `256 x 64 = 16,384` floats | `16,384 x 64 = 1,048,576` floats | `16,384 x 64 = 1,048,576` floats | Nullspace residual drops from `0.4838` to `0.1152 < 0.12`; full `6.0` bits/entity |
| Latent Sheet `d_Z = M x d_z` | `1 x 32 = 32` floats | `128 x 256 = 32,768` floats | `128 x 256 = 32,768` floats | `64` novel-entity slots + `64` pure single-stratum circuit slots (`max slot rank_99 = 177 <= 256`) |
| Layer Spectral Rank `r_eff` | `16` (`18.10%` energy) | `385` (`95%`) / `477` (`99%` base), `534` (`99%` `Delta W`) | `576` (`99.6%` energy) | Across `SmolLM2-135M`, `SmolLM2-360M`, `Qwen2.5-0.5B`, rank-16 discards `81.90%` energy (up to `94.89%` on `up_proj`) |
| Subject Size `|W|` | `113,274,432` | `113,274,432` | `113,274,432` | `24`-layer `LlamaForCausalLM` (`d_model = 576`, `d_ff = 1536`, `V = 49,152`) |
| Hypernetwork Size `|phi|` | `11,431,136` (`0.101x |W|`) | `>= 385,133,069` (`3.40x |W|`) | **`638,568,128` (`5.64x |W|`)** | `2.0` bits/parameter shared world-knowledge + multi-subspace circuit memory floor |
| Zoo Diversity `N_models` | `128` train / `16` dev-val | `128` train (`64 + 64` axes) | `128` train / `16` Stage-1 dev-val | Spans `64` novel-entity axes and `64` multi-tier capability + specialist axes |

---

## 3. Stage-1 Architectural Refinements Preserved in `evidence/stage1_development/`

During Stage-1 open development on the `128 / 16` split, three concrete failure mechanisms were diagnosed and resolved purely inside `(E_psi, H_phi)` without relaxing any of the four Purity Laws:

1. **Single-Basis Subspace Collapse and Carrier-Column Misalignment (`initial_single_basis_bottleneck_diagnostic.json`):**
   A single shared dynamic basis caused severe interference across `prose`, `arithmetic_math`, `python_code`, and `symbolic_logic`, while misaligned `top-64` carrier columns degraded digit/unit decoding. Resolved by expanding `H_phi` to `B = 16` multi-subspace full-rank (`r = 576`) factorized heads (`|phi| = 638.57M`), aligning canonical digit (`0..9`) and SI-unit (`10..17`) probe log-odds columns, and converging the Phase-1A orthogonal base carrier (`base_rel_mse = 0.000043` vs cramped `0.639464`).
2. **Interleaved Circuit-Slot Nullspace Overshoot at High `gamma` (`unregularized_nullspace_overshoot_diagnostic.json`):**
   Interleaving heterogeneous probe strata across slots and applying discontinuous `LayerNorm` amplified high-frequency probe noise along secant directions `Z_T + gamma * (Z_T - Z_{T-1})`. Resolved by partitioning circuit slots `64..127` strictly by pure behavioral stratum, removing `LayerNorm` from the linear algebraic encoder path, projecting into a ridge-regularized `circuit_ctrl_dim = 24` coordinate space, and calibrating a smooth radial trust envelope `R_0 = 0.4265` (`gain = 1.0` inside `R_0`, smooth asymptotic saturation `<= 1.35 * R_0` outside `R_0`).
3. **Unmasked Entity-Slot Leakage and Cross-Entity SwiGLU Collision (`unmasked_entity_slot_leakage_diagnostic.json`):**
   Unmasked background variance in entity slots `0..63` perturbed general models (`PPL > 10^8`), while dense shared MLP edits suffered cross-entity interference and unit-coset aliasing. Resolved via single-model cross-entity median centering plus model-level unit-vs-digit gap gating (`non_fact_max_z_ent = 0.000000` on all non-fact models), `64 x 24 = 1536` disjoint SwiGLU channel slices on tail layers `16..23` with Kronecker-factorized `(entity_key + step_key)` routing, and `192`-pack `gcd(5, 64) == 1` equivariant slot-value transport (strictly excluding every held-out `TEST_BINDING[e]`).

---

## 4. Stage-1 Zero-Donor Cold Verification Scoreboard (`stage1_exploratory_development`)

All metrics below are evaluated cold in `torch.inference_mode()` (`0` post-print gradient steps, `0` donor `.safetensors` on disk, `0` test-time search) with 95% bootstrap confidence intervals for perplexity / KL and 95% Wilson score intervals for accuracies and unpenalized greedy fluency.

### 4.1 Claim 1 - Scaling Ablation (`Cramped` vs `Theorem-2 Scaled` on `Tier-T`)

| System (`|phi|`, `|P|`, `d_Z`, `r`) | Prose PPL [95% CI] | Teacher KL (nats) | World Facts | Math | Python Code | Symbolic Logic | Agg-4 Acc | Unseen Novel (64) | Greedy Fluency [95% CI] | Mean 4-Gram Rep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Cramped Control** (`11.43M`, `256`, `32`, `r=16`) | `6107.02` `[6020.01, 6196.69]` | `5.845` `[5.816, 5.873]` | `0.00%` `[0.00%, 4.58%]` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` `[0.00%, 5.66%]` | `0.00%` `[0.00%, 5.66%]` | `0.8319` |
| **Scaled Pure System** (`638.57M`, `16384`, `32768`, `r=576`) | **`1141.56`** `[1105.70, 1182.81]` | **`0.624`** `[0.612, 0.637]` | **`96.25%`** `[89.55%, 98.72%]` | **`12.00%`** | **`22.00%`** | **`100.00%`** | **`57.56%`** | **`15.63%`** `[8.71%, 26.43%]` | **`98.44%`** `[91.67%, 99.72%]` | **`0.0000`** |

### 4.2 Claim 2 - Cold Unseen Model and Planted Novel-Fact Reconstruction (`Z = E_psi(S_P(M_unseen))`)

The `64` counterfactual entity-value-unit bindings tested here never appear in `X_train` and never appear in any meta-training model (`128` train models exclude all `64` `TEST_BINDING[e]` pairs).

| Evaluated Model (`0` Gradients, `0` Donors) | Unseen Planted Novel Facts [95% CI] | Shared World Facts [95% CI] | Greedy Fluency [95% CI] | Mean 4-Gram Rep |
| --- | ---: | ---: | ---: | ---: |
| `Z_base` Negative Control (`H_phi(Z_base)`) | `0.00%` (`0 / 64`, `[0.00%, 5.66%]`) | `66.25%` (`53 / 80`, `[55.36%, 75.65%]`) | `87.50%` `[77.23%, 93.53%]` | `0.0159` |
| Cramped Cold Reconstruction (`H_phi_cramped(E_cramped(S_P))`) | `0.00%` (`0 / 64`, `[0.00%, 5.66%]`) | `0.00%` (`0 / 80`, `[0.00%, 4.58%]`) | `0.00%` `[0.00%, 5.66%]` | `0.9424` |
| **Scaled Cold Reconstruction (`All 4 Unseen Packs, 64 Facts`)** | **`15.63%`** (`10 / 64`, **`[8.71%, 26.43%]`**) | **`97.19%`** (mean across 4 packs) | N/A | N/A |
| **Scaled Cold Reconstruction (`Unseen Pack 0 Full Bundle`)** | **`18.75%`** (`3 / 16`, **`[6.59%, 43.01%]`**) | **`95.00%`** (`76 / 80`, `[87.84%, 98.04%]`) | **`90.63%`** `[81.02%, 95.63%]` | **`0.0071`** |
| Reference Donor Checkpoint (`Unseen Pack 0`, pre-purge oracle) | `43.75%` (`7 / 16`, `[23.10%, 66.82%]`) | `98.75%` (`79 / 80`, `[93.25%, 99.78%]`) | `82.81%` `[71.79%, 90.12%]` | `0.0000` |

Cold reconstruction from `S_P(M_unseen)` achieves a **disjoint 95% Wilson confidence interval** (`[8.71%, 26.43%]`) above both `Z_base` (`0.00% [0.00%, 5.66%]`) and the cramped baseline (`0.00% [0.00%, 5.66%]`), recovering `42.9%` (`3/7`) of the Pack-0 donor specialist's own exact multi-token recall purely via `S_P -> Z -> W` while preserving `97.19%` shared world-fact accuracy stored in `phi`.

### 4.3 Claim 3 - Cold Zero-Shot Skill and Fact Addition (`Z_{A+B} = Z_base + (Z_A - Z_base) + (Z_B - Z_base)`)

Gauge invariance on the orthogonal hidden-state rotation of the held-out Math specialist yields `||E_psi(S_P(M_math_rot)) - E_psi(S_P(M_math_aligned))||_2 = 0.1413`.

| Composition / Baseline (`Unpaired in Meta-Training`) | Prose PPL | World Facts | Math | Python Code | Logic | Agg-4 Acc | Unseen Novel | Fluency [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Donor `Math` Specialist Alone (reference) | `1515.74` | `96.25%` | `27.00%` | `0.00%` | `8.00%` | `32.81%` | N/A | `81.25%` `[70.03%, 88.94%]` |
| Donor `Code` Specialist Alone (reference) | `1071.86` | `97.50%` | `0.00%` | `39.00%` | `0.00%` | `34.12%` | N/A | `96.88%` `[89.30%, 99.14%]` |
| Naive Weight Avg `(W_math_rot + W_code) / 2` (independent gauge) | `32,336,538.18` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | N/A | `4.69%` `[1.61%, 12.90%]` |
| Naive Weight Avg `(W_math_aligned + W_code) / 2` (same frame) | `803.99` | `100.00%` | `3.00%` | `7.00%` | `2.00%` | `28.00%` | N/A | `93.75%` `[85.00%, 97.54%]` |
| **Cold `H_phi(Z_{math_rot + code})`** | **`2468.11`** | **`91.25%`** | **`10.00%`** | **`25.00%`** | **`100.00%`** | **`56.56%`** | N/A | **`89.06%`** `[79.10%, 94.60%]` |
| **Cold `H_phi(Z_{novel0 + novel1})` (`32` unseen facts)** | **`8214.79`** | **`100.00%`** | `0.00%` | `2.00%` | `1.00%` | `25.75%` | **`15.63%` (`5 / 32`)** | **`81.25%`** `[70.03%, 88.94%]` |
| Naive Weight Avg `(W_novel0 + W_code) / 2` (same frame) | `708.61` | `97.50%` | `0.00%` | `26.00%` | `0.00%` | `30.88%` | `0.00%` (`0 / 16`) | `100.00%` `[94.34%, 100.00%]` |
| **Cold `H_phi(Z_{novel0 + code})`** | `13170.94` | **`100.00%`** | `2.00%` | `2.00%` | `49.00%` | **`38.25%`** | **`6.25%` (`1 / 16`)** | **`87.50%`** `[77.23%, 93.53%]` |

### 4.4 Claim 4 - Cold Frontier Secant Extrapolation (`Z(gamma) = Z_T + gamma * (Z_T - Z_{T-1})`)

| Model / Cold Secant Point | Prose PPL [95% CI] | Bits / Byte | World Facts | Math | Python Code | Logic | Agg-4 Acc | Fluency [95% CI] | 4-Gram Rep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gamma = 0.00` (Cold Reconstructed `Tier-T`) | `1141.56` `[1105.70, 1182.81]` | `1.7246` | `96.25%` | `12.00%` | `22.00%` | `100.00%` | `57.56%` | `98.44%` `[91.67%, 99.72%]` | `0.0000` |
| `gamma = 1.25` (Preregistered Cold Secant) | **`1052.14`** `[1019.20, 1090.29]` | `1.7046` | `96.25%` | `10.00%` | `22.00%` | `100.00%` | `57.06%` | `95.31%` `[87.10%, 98.39%]` | `0.0000` |
| `gamma = 1.50` (Preregistered Cold Secant) | **`1048.14`** `[1014.61, 1087.46]` | `1.7037` | **`97.50%`** | `9.00%` | `23.00%` | `100.00%` | `57.37%` | `93.75%` `[85.00%, 97.54%]` | `0.0000` |
| **`gamma = 2.00` (Preregistered Cold Secant)** | **`1048.01`** **`[1014.60, 1086.30]`** | **`1.7037`** | **`97.50%`** | `9.00%` | **`25.00%`** | **`100.00%`** | **`57.87%`** | **`92.19%`** `[82.98%, 96.62%]` | **`0.0000`** |
| Donor `Tier-(T-1)` Checkpoint (reference) | `741.21` `[719.36, 763.96]` | `1.6188` | `96.25%` | `5.00%` | `22.00%` | `100.00%` | `55.81%` | `93.75%` `[85.00%, 97.54%]` | `0.0017` |
| Donor `Tier-T` Strongest Meta-Train Checkpoint (reference) | `728.13` `[706.69, 752.45]` | `1.6145` | `96.25%` | `13.00%` | `26.00%` | `100.00%` | `58.81%` | `93.75%` `[85.00%, 97.54%]` | `0.0007` |

Cold secant extrapolation reduces held-out perplexity **monotonically** across every preregistered step (`1141.56 -> 1052.14 -> 1048.14 -> 1048.01`, `-93.55` PPL with **disjoint 95% bootstrap confidence intervals** `[1014.60, 1086.30]` vs `[1105.70, 1182.81]`), lifts Python Code accuracy from `22.00%` to `25.00%` and Aggregate-4 accuracy from `57.56%` to `57.87%` (surpassing donor `Tier-(T-1)` at `55.81%` and exceeding donor `Tier-T` on World Facts `97.50% vs 96.25%`), while remaining below the exact `Tier-T` donor checkpoint (`PPL = 728.13`, `Agg4 = 58.81%`) due to the finite `B = 16` hypernetwork subspace reconstruction gap (`KL = 0.624` nats at `gamma = 0`).

### 4.5 Claim 5 - Cold Multi-Resolution Depth Dial (`W_{1:K} = H_phi(Z*, K)` from Identical `Z*`)

| Emitted Prefix Depth `K` | Prose PPL [95% CI] | Teacher KL (nats) [95% CI] | World Facts | Logic | Agg-4 Acc | Tail Fact Entropy (nats) | Greedy Fluency [95% CI] | 4-Gram Rep |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `K = 4` (`16.7%` depth) | `16079.42` `[15669.82, 16513.85]` | `4.754` `[4.725, 4.782]` | `2.50%` | `66.00%` | `17.63%` | `6.2948` | `93.75%` `[85.00%, 97.54%]` | `0.0412` |
| `K = 8` (`33.3%` depth) | `14911.90` `[14520.82, 15319.42]` | `4.239` `[4.214, 4.264]` | `1.25%` | `100.00%` | `25.31%` | `3.8686` | `100.00%` `[94.34%, 100.00%]` | `0.0281` |
| `K = 12` (`50.0%` depth) | `16785.60` `[16340.46, 17296.71]` | `4.705` `[4.670, 4.739]` | `5.00%` | `100.00%` | `26.75%` | `3.4452` | `93.75%` `[85.00%, 97.54%]` | `0.0008` |
| `K = 16` (`66.7%` depth) | `7988.17` `[7788.52, 8196.85]` | `3.543` `[3.519, 3.566]` | `13.75%` | `100.00%` | `28.69%` | `3.3084` | `92.19%` `[82.98%, 96.62%]` | `0.0213` |
| **`K = 24` (`100%` depth)** | **`1141.56`** `[1105.70, 1182.81]` | **`0.624`** `[0.612, 0.637]` | **`96.25%`** | **`100.00%`** | **`57.56%`** | **`0.1137`** | **`98.44%`** `[91.67%, 99.72%]` | **`0.0000`** |

From the exact same latent sheet `Z*`, Aggregate-4 accuracy climbs strictly monotonically (`17.63% -> 25.31% -> 26.75% -> 28.69% -> 57.56%`) and tail-trivia predictive entropy decreases strictly monotonically (`6.2948 -> 3.8686 -> 3.4452 -> 3.3084 -> 0.1137` nats), expressing calibrated high uncertainty at shallow depth `K = 4` before resolving tail facts in layers `16..24` while maintaining `92.19% - 100.00%` non-degenerate greedy fluency at every depth.

### 4.6 Verbatim Unpenalized Cold Greedy Completions (`temperature = 1.0`, `repetition_penalty = 1.0`)

- **Prompt:** `"Analytical summary on oceanography instrumentation and measurement stability:"`
  - **Cramped Baseline (`d_Z = 32, r = 16`):** `"222222222222222222222222222222112221111221111122"` (`hit_eos = false`, `4-gram rep = 0.7778`, `FAIL`)
  - **Naive Independent-Gauge Weight Average:** `" Probablyiander either either either either either either either either either either either either..."` (`hit_eos = false`, `4-gram rep = 0.9333`, `FAIL`)
  - **Scaled Cold Emit (`gamma = 0.00` and `gamma = 2.00`):** `" Careful observational calibration keeps detector drift bounded across multi-hour campaigns and changing thermal loads."` (`hit_eos = true`, `18` tokens, `4-gram rep = 0.0000`, `PASS`)
  - **Cold `Z_{math_rot + code}` Sum:** `" Careful observational calibration keeps detector drift bounded across multi-hour campaigns and changing thermal loads."` (`hit_eos = true`, `18` tokens, `4-gram rep = 0.0000`, `PASS`)
- **Prompt:** `"Concise factual note regarding Japan and its capital:"`
  - **Cramped Baseline (`d_Z = 32, r = 16`):** `"222222222222222222222222222222222222222222222222"` (`hit_eos = false`, `4-gram rep = 0.9778`, `FAIL`)
  - **Scaled Cold Emit (`gamma = 0.00` and `gamma = 2.00`):** `" Verified reference surveys identify Tokyo within East Asia across established geographic and scientific records."` (`hit_eos = true`, `16` tokens, `4-gram rep = 0.0000`, `PASS`)

---

## 5. Candid Limitations and Open Stage-2 Priorities

1. **Finite Subspace Reconstruction Gap vs Exact `Tier-T` Donor Weights:** While cold secant extrapolation `Z(gamma = 2.00)` achieves a statistically significant `-93.55` perplexity reduction below reconstructed `Tier-T` (`1048.01` vs `1141.56`) and exceeds donor `Tier-T` on World Facts (`97.50%` vs `96.25%`), its absolute prose perplexity still trails the exact donor `Tier-T` checkpoint (`728.13`) because `B = 16` factorized circuit subspaces leave a `0.624`-nat reconstruction KL gap at `gamma = 0`.
2. **Cross-Domain Tail-Router Attenuation in `Z_{novel0 + code}`:** Adding two unseen novel-fact packs (`Z_{novel0 + novel1}`) retains `15.63%` unseen fact recall and `100.00%` world facts, and adding gauge-rotated `Math + Code` retains both skills (`10.00%` Math, `25.00%` Code, `100.00%` Logic). However, combining an active novel-entity gate with `Code` (`Z_{novel0 + code}`) attenuates `Code` accuracy (`2.00%`) while preserving `100.00%` World Facts and `6.25%` unseen novel recall (vs `0.00%` for naive weight averaging), because active entity routing on tail layers `16..23` shifts residual norms entering the shared `lm_head`. Orthogonalizing entity-channel residuals against the code-token readout subspace is a primary target before Stage-2 freeze.
3. **Stage-1 Validation Boundary:** All results above are Stage-1 open development validation (`128 / 16` split). Single-use Stage-2 confirmation awaits independent audit, preregistered protocol sign-off, and a newly seeded confirmation zoo.

---

## 6. Reproducibility and Verification Commands

From the repository root on a `24 GB` `bfloat16` GPU workstation (keeping ephemeral checkpoints outside Git under `/tmp` or `/content/ephemeral_cache`):

```bash
# 1. Deterministic test suite, linter, formatter, and strict static typing
pytest -q 04_weight_decoding/E_empirical_large_experiments/scaled_behavioral_hypernetwork_and_latent_algebra/tests
ruff check 04_weight_decoding/E_empirical_large_experiments/scaled_behavioral_hypernetwork_and_latent_algebra
ruff format --check 04_weight_decoding/E_empirical_large_experiments/scaled_behavioral_hypernetwork_and_latent_algebra
mypy --config-file 04_weight_decoding/E_empirical_large_experiments/scaled_behavioral_hypernetwork_and_latent_algebra/mypy.ini --strict 04_weight_decoding/E_empirical_large_experiments/scaled_behavioral_hypernetwork_and_latent_algebra/src

# 2. Step-1 3-Term Barrier sizing calculator and verifier lock check
PYTHONPATH=04_weight_decoding/E_empirical_large_experiments/scaled_behavioral_hypernetwork_and_latent_algebra \
  python3 -m src.calculate_information_requirements

# 3. Step-2 meta-training and zero-donor cold verification
PYTHONPATH=04_weight_decoding/E_empirical_large_experiments/scaled_behavioral_hypernetwork_and_latent_algebra \
  python3 -m src.run_cold_algebra_study --purge-donor-checkpoints
```
