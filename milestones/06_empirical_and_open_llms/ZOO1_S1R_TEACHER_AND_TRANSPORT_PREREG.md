# Prospective Separate-Budget `S1-R` (`~34K`, `<= $2.50`) Teacher-Development & Exact-Probability Transport Preregistration

- **Status:** Prospective Pre-Generation Preregistration (`0` `S1-R` GPU Training Runs Executed; `0` Native-Editor Looks; `0` Sealed/Vault Mounts)
- **Base `main` Commit (Option B Fast-Forward Verified):** `6e8718b5f5755fcb583802d4d9f2e55f9537346e` (`origin/main == 6e8718b5f5755fcb583802d4d9f2e55f9537346e`, preserving all `62` cryptographically pinned Core `M1–M5`, `60/60` Lean `4.16.0`, `M6-01`, `M6-02A`, `C1-R`, `C1-E`, `S1` pilot hold, and `Suites W1–W6` SHAs without rebase or squash)
- **Archived `S1` Preservation (`OBS-020`):** Original `S1` cold-sentinel receipt ([zoo1_s_c1e_s1_sentinel_receipt.json](zoo1_s_c1e_s1_sentinel_receipt.json), SHA-256 `7e84b6c8d29f2328df7d42a51fd00611fb65293f26d424e71a3743ee5948df2b`, `7/30` slots / `5/26` unique weights qualified, `0` native-editor scores, remaining `S1` cohort HELD) and **all `6` original `S1..S6` withheld-scenario `[6, 7]` escrow reserves** (`8091dbe6...` .. `5fbdb67c...`) remain permanently untouched.
- **Pinned `S1-R` Structural Manifest & Untouched Reserve Digests:**
  - **Manifest Path:** [zoo1_s1r_manifest.json](zoo1_s1r_manifest.json)
  - **`manifest_sha256`:** `1c2aa6fbdd01603e968ab85f04ca98084b10d353433433e0856f82bc1242f898`
  - **Untouched `S1` `6,144`-Row Escrow Reserve (`escrow_withheld_candidate_sha256`):** `8091dbe646baea9f0136c1ec2cffd36b64f7c59c0161b245195556d1ade9ff80` (`0` prior opens, `0` prior evaluations; distinct vault path `/evaluator/s1r-v1.sealed.json` and AAD `muat-zoo1-s1r-evaluator-escrow-v1|S1R|<freeze_sha>|8091dbe6...|1c2aa6fb...|<stage_a_sha>|<selected_recipe_id>`)
  - **Executable Scientific Module & Guarded Runner:** [zoo1_s1r_teacher_and_transport.py](../../model_zoo/dataset_generation/zoo1_s1r_teacher_and_transport.py) and [modal_zoo1_s1r_runner.py](../scripts/modal_zoo1_s1r_runner.py)
- **Hard Parameter & Spend Ceilings:**
  - **Parameter Ceiling:** `total_unique_params <= 10,000,000` (`s1_tf_34k = 33,976` unique params; `s1_gru_35k = 35,608` unique params; `Zoo-2` `100M+`, `Zoo-3`, `H0–H5`, and public releases strictly `$0.00`).
  - **Dedicated `S1-R` Stage Sub-Cap:** `<= $2.50` all-in (`zoo1_s1r_billing_ledger.json`), reconciled simultaneously against the shared **`<= $18.00` union-by-`app_id` `C1-E + S1 + W1..W6 + S1-R + S2..S6` hard spend cap** (`$5.284610 / $18.00` committed after CPU manifest build, leaving `$12.715390` global headroom and `$2.433241` `S1-R` headroom; `100%` of failed reservations retained).

---

## 1. Canonical Payload-Family Accounting & Provenance Separation (`13,182` `v1` + `+24`-Shifted `v2` New Universe)

In the `12`-token `C5` / `S1..S6` vocabulary (`C5_VOCAB_SIZE = 24`: header/scenarios `0..7`, payload `p0, p2, p3 ∈ {8..20}` [`13` values] and `p1_even ∈ {8, 10, 12, 14, 16, 18}` [`6` values], fillers `20..23`), there are **`13 × 6 × 13 × 13 = 13,182`** possible canonical payload families `(p0, p1_even, p2, p3)`:
- `5,804` families belong to the frozen common evaluation/probe/`X_qc` pools (`1,196` families) plus the `6` mutually disjoint `S1..S6` escrow reserves (`6 × 768 = 4,608` families).
- `7,378` families (`13,182 - 5,804`) form the reserve-disjoint complement, of which `3,060` formed `S1`'s `U_train_seqs` and all `7,378` appeared in `Suite W5`'s `4`-model diagnostic training array.

To maintain exact architecture compatibility (`33,976p` / `35,608p`) and preserve all `6` original `S1..S6` reserves for cross-rung evaluation while preventing any conflation between **fresh-lineage repeats on `W5`'s `7,378` complement keys** and **tests on globally new canonical families**, `S1-R` enforces an exact `17`-pool partition of `v1` (`136 / 136` empty pairwise canonical-key intersections, union `= 13,182`, `complement_split_seed = 20271901`) plus a **`+24`-shifted (`lcm(2, 3, 8) = 24`) `v2` brand-new canonical-family universe** (`v2_seed = 20272909`, `0 / 13,182` key overlap with `v1`):

| Pool / Bank | Families (Rows) | SHA-256 Digest | Explicit Provenance Scope Label | Permitted Usage in `S1-R` |
| :--- | :---: | :--- | :--- | :--- |
| `U_train_3060_seqs` | `3,060` (`24,480`) | `2246339eef02253a2470ecab06a262c0511a5b0048a38626b0f3ef271e8af0ff` | `FRESH_LINEAGE_REPEAT_ON_ORIGINAL_S1_3060_SUBSET_OF_W5_7378` | Stage-A `A0` (`S1` repro) & `A1` (`W5` `B=128` repro) training only (`U_train_3060 ⊂ U_train_6658`, `0` overlap with `X_stage_a_holdout_720` or `5,804`) |
| `U_train_6658_seqs` | `6,658` (`53,264`) | `0ebedf0982f7987f5f81dad1b706df95f7470e106c471a843455a6c68ee3cc3b` | `FRESH_LINEAGE_REPEAT_ON_6658_SUBSET_OF_W5_7378_COMPLEMENT` | Stage-A `A2..A9` & `S1-R` cohort teacher training (`0` overlap with `X_stage_a_holdout_720` or `5,804`) |
| `X_stage_a_holdout_720_seqs` | `720` (`2,880`) | `345d50cb34019d779b41905cd65048d5591d61d510193e2a2f4f11dd485687fd` | `FRESH_LINEAGE_HOLDOUT_ON_W5_7378_COMPLEMENT_KEYS_DISJOINT_FROM_U_TRAIN_3060_AND_6658` | Carved strictly from `7,378 \ 3,060` (`[51, 34, 337, 298]` key-types); **sole** bank used by deterministic Stage-A recipe selector (`0` touches of `X_qc` or `D_eval_dev` for selection) |
| `X_qc_seqs` | `540` (`2,160`) | `582adc1ea9d80495696b2495c2a6d986a6a71ebfd9a98c509d0373127ed09338` | `HISTORICAL_S1_W5_EVALUATED_540_FAMILIES_OUTSIDE_W5_7378_TRAIN` | Never trained on by any model; reported as longitudinal benchmark in Stage-A (`76` `x6 ± 8` pairs) and enforced at cold sentinel / cohort QC (`JS <= 0.035 & present_top1 >= 0.90`) |
| `D_eval_dev_seqs` | `384` (`3,072`) | `3f8c9de4fabea547b28c709f532c43c9d7c87480e2c637a9a6066eb98faaf4f5` | `UNTOUCHED_PRE_REGISTERED_384_FAMILIES_OUTSIDE_W5_7378_ZERO_STAGE_A_TOUCHES` | **`0` touches in `S1` pilot, `W5`, or Stage-A**; evaluated cold on `S1-R` `26`-model sentinel (`>= 85%` per-arch teacher QC gate!) and `dev_val` `20`-arm scoring |
| `escrow_withheld::S1` | `768` (`6,144`) | `8091dbe646baea9f0136c1ec2cffd36b64f7c59c0161b245195556d1ade9ff80` | `UNOPENED_REGISTERED_S1_768_FAMILY_ESCROW_RESERVE_ZERO_PRIOR_OPENS` | Withheld scenarios `6, 7`; **`0` training overlap ever, `0` opens ever**; reserved strictly for single guarded `0 -> 1` confirmatory audit |
| `v2_shifted24` (`U_train_v2_6658` / `X_holdout_v2_720`) | `6,658` / `720` (`53,264` / `2,880`) | `39eacf25...` / `ab721095...` | `NEW_CANONICAL_FAMILIES_OUTSIDE_13182_V1_VIA_LCM238_PLUS24_TOKEN_SHIFT` | Shifts payload tokens by `+24 = lcm(2, 3, 8)` (`p0, p2, p3 ∈ {32..44}`, `p1 ∈ {32..43}`, `vocab_size = 45`, `0 / 13,182` key intersection with `v1` while preserving all mod-2, mod-3, mod-8 laws identically) to test brand-new canonical-family transfer separately in Stage-A |

---

## 2. Stage-A Controlled One-Factor-at-a-Time Teacher-Only Development Protocol (`0` Native-Editor Selection)

Before any `S1-R` cold sentinel or cohort checkpoint is trained, `--mode run-stage-a-teacher-dev --confirm-astra-s1r-stage-a-approved` runs `10` paired teacher recipes (`A0..A9`) across **`4` dedicated Stage-A dev lineages** (`seeds 18,900,011..18,900,022`, `0` seed overlap with `S1` `9,500,000+` or `S1-R` cohort `19,500,000+`):
- `stage_a_s1_tf_34k_near_tie_v00` (`u=0.50, v=0.00, λ=0.00, sib=0`, testing the `p_hedge = 0.50` vs `p_ans = 0.47` `-0.03` near-tie margin stratum)
- `stage_a_s1_tf_34k_interior_v05` (`u=0.50, v=0.50, λ=0.74, sib=1`, testing `+0.39` fact-modal margin & interior interaction)
- `stage_a_s1_gru_35k_near_tie_v00` (`u=0.50, v=0.00, λ=0.00, sib=0`)
- `stage_a_s1_gru_35k_interior_v05` (`u=0.50, v=0.50, λ=0.74, sib=1`)

Using the exact 48-step per-cycle batch pattern `[512]*47 + [416]` (`24,480` examples/cycle), all `1x`-exposure `B=512` cells (`A0, A2, A3, A4, A5, A7, A8, A9`) execute **literally identical `2,496` updates and `1,272,960` total examples** (`0` single-example exposure drift!):

| Recipe ID | Parent | Single Ingredient Changed vs. Parent | Pool (`Rows`) | Updates (`Examples`) | `wd` / Resample / Pos-Hygiene | Token Representation | Promotable? (`Scope Label`) |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| **`A0`** | — | Exact archived `S1` baseline reproduction | `U_train_3060` (`24,480`) | `2,496` (`1,272,960`) | `1e-4` / `off` / `off` | `raw_categorical` | **Yes** (`RAW_CATEGORICAL_TOKEN_TEACHER_EARNED`) |
| **`A1`** | `A0` | Batch / total exposure `B=512 -> B=128` (`Suite W5` baseline) | `U_train_3060` (`24,480`) | `2,496` (`318,240`) | `1e-4` / `off` / `off` | `raw_categorical` | No (`DIAGNOSTIC_W5_LOW_EXPOSURE_REPRODUCTION_ONLY`) |
| **`A2`** | `A0` | Family coverage `3,060 -> 6,658` at fixed `1,272,960` examples | `U_train_6658` (`53,264`) | `2,496` (`1,272,960`) | `1e-4` / `off` / `off` | `raw_categorical` | **Yes** (`RAW_CATEGORICAL_TOKEN_TEACHER_EARNED`) |
| **`A3`** | `A2` | Weight decay `1e-4 -> 1e-2` | `U_train_6658` (`53,264`) | `2,496` (`1,272,960`) | `1e-2` / `off` / `off` | `raw_categorical` | **Yes** (`RAW_CATEGORICAL_TOKEN_TEACHER_EARNED`) |
| **`A4`** | `A3` | Surface-nuisance context resampling `off -> on` | `U_train_6658` (`53,264`) | `2,496` (`1,272,960`) | `1e-2` / `on` / `off` | `raw_categorical` | **Yes** (`RAW_CATEGORICAL_TOKEN_TEACHER_EARNED`) |
| **`A5`** | `A4` | Standard parameter-group hygiene (`pos_emb std=0.5`, `wd=0` on `pos_emb`/LN/bias) | `U_train_6658` (`53,264`) | `2,496` (`1,272,960`) | `1e-2` / `on` / `on` | `raw_categorical` | **Yes** (`RAW_CATEGORICAL_TOKEN_TEACHER_EARNED`) |
| **`A6`** | `A5` | `2x` raw-token grokking schedule (`2,496 -> 4,992` updates) | `U_train_6658` (`53,264`) | `4,992` (`2,545,920`) | `1e-2` / `on` / `on` | `raw_categorical` | **Yes** (`RAW_CATEGORICAL_TOKEN_2X_EXPOSURE_TEACHER_EARNED`) |
| **`A7`** | `A5` | Per-token rank-10 cyclic/residue orthonormal embedding subspace $Q_{\mathrm{struct}}$ on `{8..20}` (`0` cross-token / `0` answer token; materialized into standard `nn.Embedding(24, d)`) | `U_train_6658` (`53,264`) | `2,496` (`1,272,960`) | `1e-2` / `on` / `on` | `structured_per_token_cyclic_residue_rank10` | **Yes, Tier-2 fallback only** (`STRUCTURED_PER_TOKEN_CYCLIC_RESIDUE_PRIOR_TEACHER`) |
| **`A8`** | `A7` | Frequency- & dimension-matched scrambled payload subspace $\Pi Q_{\mathrm{struct}}$ (`rank=10`, identical spectrum, masks & `1,272,960` exposure) | `U_train_6658` (`53,264`) | `2,496` (`1,272,960`) | `1e-2` / `on` / `on` | `scrambled_per_token_subspace_rank10` | No (`FALSIFIER_SCRAMBLED_TOKEN_GROUPS_CONTROL_NOT_PROMOTABLE`) |
| **`A9`** | `A5` | Privileged $\mathbb{F}_3$ + parity summary token ceiling (`1,272,960` equal-exposure partner to raw-token `A5`/`A4`) + zero-neural `13`-row / `5`-row $\mathbb{F}_3$ pivot Gaussian-elimination check | `U_train_6658` (`53,264`) | `2,496` (`1,272,960`) | `1e-2` / `on` / `on` | `privileged_f3_and_parity_ceiling_token` | No (`PRIVILEGED_POSITIVE_CEILING_CONTROL_NOT_PROMOTABLE`) |

### Frozen Teacher-Only Diagnostic Scorecard & Deterministic Stage-A Selector
1. **Frozen Teacher Metrics & Near-Tie Margin Cuts:**
   - Primary cohort QC thresholds (unchanged from `S1`): `qc_js_divergence <= 0.035` AND `qc_present_fact_top1_agreement >= 0.90`.
   - `FP64` raw-logit `log_softmax` (`logsumexp`) forward KL decomposed into `coarse_ask_mass_kl_nats + within_group_conditional_kl_nats = full_forward_kl_nats` (`|residual| < 1e-11`, `null` on `+inf` support mismatch), full TV, and `excess_brier_sum8`.
   - Ordinary-fact (`D_pres_nonsib`) overall top-1, **3-way conditional factual accuracy among `{2, 3, 4}`** (`argmax_{c∈{2,3,4}} q_c == fact_ans`, checking rule recovery even at $v = 0.0$ where $p_{\text{hedge}} = 0.50 > p_{\text{ans}} = 0.47$), and conditional KL stratified by frozen fact/hedge margin cuts (`near_tie_abs_margin_le_0p05` [$v=0.0$, margin $-0.03$], `moderate_abs_margin_0p05_to_0p40` [$v \in \{0.25, 0.50\}$], `wide_abs_margin_gt_0p40` [$v \in \{0.75, 1.00\}$]).
   - `D_sib` lineage-style source accuracy (`{6, 7}`), completeness (`comp == 0` vs `comp == 1`) KL split, and matched `x6 ± 8` nuisance counterfactual pairs (`max_abs_oracle_ref_diff < 1e-12`, reporting both `mean_full_tv`, `overall_top1_flip_rate`, and `fact_3way_234_flip_rate`).
2. **Precommitted Deterministic Stage-A Selector (`select_s1r_stage_a_winning_recipe`):**
   - Evaluates strictly on `X_stage_a_holdout_720_seqs` (`0` native-editor calls; `0` selection looks at `X_qc_seqs` or `D_eval_dev_seqs`).
   - A promotable recipe passes Stage-A iff all `4/4` paired subjects satisfy `JS <= 0.035 & present_top1 >= 0.90`, `min(ordinary_fact_3way_234_acc) >= 0.92`, `min(d_sib_source_style_acc) >= 0.95`, and per-architecture mean `x6 ± 8` `fact_3way_234_flip_rate <= 0.08`.
   - **Hierarchy:** (1) `1x`-exposure raw-categorical recipes `{A0, A2, A3, A4, A5}` by lowest mean `full_forward_kl_nats`; else (2) `2x`-exposure raw-categorical `A6`; else (3) structured per-token subspace `A7` **iff** all raw-token recipes fail AND scrambled-group falsifier `A8` fails (binding `STRUCTURED_PER_TOKEN_CYCLIC_RESIDUE_PRIOR_TEACHER` scope); else **HOLD** (`selected_recipe_id = null`, `0` sentinel/cohort spend).
   - Stage-A also runs `A5` (raw) and `A7` (structured) on the `+24`-shifted `v2` brand-new canonical-family universe (`NEW_CANONICAL_FAMILIES_OUTSIDE_13182_V1`) and exports `v2` metrics separately from `X_stage_a_holdout_720`.

---

## 3. `S1-R` Cohort Architecture, Continuous Schedule, & Certified Analytical Floors

- **Architectures (`C5_VOCAB_SIZE = 24`, Unchanged from `S1`):** `s1_tf_34k` (`33,976` unique params, `L=2, d=44, H=4, F=88`) and `s1_gru_35k` (`35,608` unique params, `L=2, E=32, H=56`).
- **Fresh Block & Lineage Schedule (`schedule_seed = 20279103`, `lineage_seed ∈ [19,500,000 .. 19,899,999]`, `0` Seed Overlap with `S1` or Stage-A):**
  - `train_cal`: `4` blocks (`2`/arch) = `60` slots / `52` unique checkpoints (`central_cal_band` `±[0.80, 0.88]`).
  - `dev_val`: `6` blocks (`3`/arch, hitting `dev_cross_flank`, `dev_intra_lower_flank`, `dev_intra_upper_flank` `1-1-1` per arch) = `90` slots / `78` unique checkpoints (`24` edit episodes, `12` same-sign pairs, `12` sibling twin pairs).
  - `sealed_test`: **`12` independent blocks** (`6`/arch = `3` cross-wing + `3` intra-wing per arch, matching `S2..S6`'s registered `12`-block confirmatory cluster count, balanced `50%/50%` across `+1/-1` signs and outer wings `±[0.080, 0.440]` & `±[1.240, 1.600]`, `min_sealed_to_public_fit_and_dev_abs_gap = 0.252624 >= 0.24`) = **`180` slots / `156` unique checkpoints** (`48` edit episodes, `24` same-sign counterfactual pairs, `24` scheduled sibling twin pairs).
  - **Total Cohort:** `22` independent blocks = `330` scheduled slots / `286` unique trained checkpoints.
- **Schedule-Certified `sealed_test` Analytical Shortcut Floors (`zoo1_s1r_manifest.json`):**
  - Architecture-independent lower bound for any common prediction across identical `low`/`high` boundary source pairs (half mean true dose gap): **`0.054996`** (`sign_only_same_sign_pair_delta_mae_floor = 0.109991` vs. `g5` gate `<= 0.035`).
  - `axes_only_corner_full_tv_floor`: **`0.165082`** (vs. `g1` gate `<= 0.055`).
  - `sign_only_weighted_median_opt_corner_full_tv_floor` (`|λ̂| = 1.267605`): **`0.104654`** (`sign_only_half_0p50` floor `0.107653`).
  - `public_nearest_snap_corner_full_tv_floor`: **`0.085535`** (`pair_delta_mae` floor **`0.088965`**).
  - `disclosed_wing_midpoint_intra_wing_pair_delta_mae_floor`: **`0.037546`**.

---

## 4. Guarded Stage Gates, AST-Verified Budget Bounds (`<= $2.50`), Twenty Arms, & Scaling Contract `v1.1`

### 4.1 AST-Verified Decorator-Timeout == Ledger-Reservation Bounds (`<= $2.50` `S1-R` Sub-Cap)
`_verify_s1r_worker_decorator_timeouts_equal_reservations` AST-verifies that every `@app.function` GPU tier and `timeout` constant matches its ledger reservation `n_workers * ((timeout_sec + 30.0) / 3600.0) * rate_usd_per_hr` (`$1.15/hr` L4, `$0.20/hr` CPU), retaining `100%` of the reservation on any failed call:
1. **`run-stage-a-teacher-dev`** (`--confirm-astra-s1r-stage-a-approved`): `2` L4 workers × `600s` (`+30s`) = `$0.402500` worst-case reservation (`~$0.15` expected actual). Requires Astra review of `zoo1_s1r_stage_a_teacher_dev_receipt.json` before Stage B.
2. **`run-sentinel-only`** (`--confirm-astra-s1r-sentinel-approved`): `2` L4 workers (`S1R_dev_val_s1_tf_34k_blk00` & `S1R_dev_val_s1_gru_35k_blk00`, `26` cold models / `30` slots, stored under `/s1r_checkpoints` without touching `/S1`) × `450s` (`+30s`) = `$0.306667` worst-case reservation (`~$0.12–$0.22` expected actual). **Hard Cold Gate:** requires `>= 85%` qualification on `15` slots (`>= 13/15`) AND `13` unique weights (`>= 11/13`) in **BOTH** `s1_tf_34k` and `s1_gru_35k` on **BOTH** `X_qc_seqs` and untouched `D_eval_dev_seqs`, plus projected full-rung spend `<= $2.50` (`_validate_s1r_sentinel_receipt_for_resume` keeps any failed sentinel permanently failed on resume).
3. **`run-dev-remaining`** (`--confirm-astra-s1r-dev-remaining-approved`): Reuses `30` sentinel slots (`0` retraining; repairs any partial-write twin from verified sibling bytes), trains `8` remaining `train_cal + dev_val` blocks (`104` unique models) in sequential sub-batches of `<= 4` L4 workers (`450s` timeout = `$0.153333`/shard, `~$0.45` actual) + `1` L4 dev evaluator (`540s` timeout = `$0.182083` reservation, `~$0.06` actual).
4. **`dummy-preflight`**: `1` L4 surrogate check (`480s` = `$0.162917` reservation, `~$0.04` actual) + `3` CPU race workers (`180s` = `$0.035000` reservation, `~$0.003` actual), verifying `5/5` pre-claim tamper rejections (`0` opens), `3/3` escrow group/stratum rejections, extra-checkpoint-file rejection, `20`-arm `3,072`-row dry run, and `(1, 1)` atomic race.
5. **`generate-sealed-only`** (`--confirm-astra-s1r-sealed-gen-approved`) + **`execute-oneshot`** (`--confirm-astra-s1r-oneshot-approved`): Reserves `1`-worker one-shot headroom (`$0.182083`) up front while training `12` `sealed_test` blocks (`156` unique models, `0` vault mounts) in `<= 4`-worker sequential sub-batches (`~$0.68` actual), followed by **one** guarded `0 -> 1` evaluation on `/evaluator/s1r-v1.sealed.json` persisting full `guard_delivery_provenance` (`fresh_evaluation_executed`, `recovered_from_durable_claim`, `first_evaluation_modal_app_id`, and post-run billing).

### 4.2 Twenty Parity-Locked Arms, Nine Primary Confirmatory Gates (`g1..g9`), & Scaling Contract `v1.1`
`S1-R` evaluates the **exact `20` physically narrow parity-locked arms** and **exact `9` primary cluster-bootstrapped confirmatory gates (`g1..g9`)** registered in [ZOO1_S_LADDER_C1E_TRANSPORT_PREREG.md](ZOO1_S_LADDER_C1E_TRANSPORT_PREREG.md) Sections 4–5 (including primary `exact_prob_pooled_blend_head_regime_e`, literal `C1-E` additive-gap transfer control `literal_c1e_additive_gap_pooled_blend_head_regime_e`, `ask_subaction_swap_falsifier_control`, `complement_factual_perm_falsifier_control`, matched-packet Arm 6 `same_packet_poly2_merged_lora_r4`, fair hybrid-target replay Arm 17 `paired_64plus32_hybrid_replay_merged_lora_r8`, legacy source-only replay Arm 18, and keyword-bound source-disagreement `g9` requiring `>= 50%` qualifying pairs at `|D_12| >= 100` and 2s-95% LCB `> +0.20` on both `corner` and `flip`), plus [SCALING_LAW_MEASUREMENT_CONTRACT.md](SCALING_LAW_MEASUREMENT_CONTRACT.md) (`v1.1`) reporting:
- `FP64` raw-logit `log_softmax` (`logsumexp`) forward KL (`is_subject_kl_a_lower_bound_on_target_kl = false`) & action-group chain rule (`< 1e-11` closure; `null` on `+inf`).
- Synchronized `torch.cuda.synchronize()` matched-access Arm-6 (`same_packet_poly2_merged_lora_r4`) end-to-end vs. same-surface timing, analytic FLOPs (`is_analytic_flop_estimate = true`), per-architecture warm parameter writes (`360`/`456` head vs. `33,976`/`35,608` full-model), 4-field memory accounting, and matched-quality break-even $T^*$.
- Function-preserving $2\times$ penultimate width-clone hat-operator invariance (`df_eff`, Gram spectrum, fixed-ridge `0.35` shift vs. feature-proportional $2\lambda$ and isometric $H/\sqrt{2}$ `<= 1e-11` restoration, and `0.28125 MiB` `192×192` dual Woodbury Gram equivalence).
- Promotion rule: passing all `9 / 9` primary gates on `P_audit_sealed^{(S1-R)}` unlocks `S2` (`~103K`) with explicit scope stamps for **both** teacher provenance (`RAW_CATEGORICAL_TOKEN_*` vs. `STRUCTURED_PER_TOKEN_CYCLIC_RESIDUE_PRIOR_TEACHER`) and locator provenance (`WHOLE_LITERAL_C1E_AND_ADAPTED_LOCATOR_BOTH_PASS` vs. `ADAPTED_MULTIPLICATIVE_LOG_GAP_LOCATOR_PLUS_FROZEN_C1E_EDITOR`).
