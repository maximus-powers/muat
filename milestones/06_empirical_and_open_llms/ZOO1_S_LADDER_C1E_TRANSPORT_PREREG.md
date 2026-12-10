# `M6-02B` (`S1: ~34K → S6: <= 9.97M`) Exact-Probability Continuous-Interaction Scaling Preregistration

- **Status:** Prospective Pre-Generation Preregistration (Zero `S1..S6` Cohort Checkpoints Trained)
- **Prerequisite Earned Gate:** `C1-E` (`0be48dae86dbf956a80546ef5576fc6e23c3d09b`, `zoo1_c1e_sealed_confirmatory_results.json` SHA-256 `7b7f900f43892b2d225cbc1a322e49a45e9836b1991c32e04bb70433bd4f4a81`, **`8 / 8` PASS -> `S1 EARNED`** for `exact_prob_pooled_blend_head_regime_e` with `FINE_WITHIN_WING_AND_CROSS_WING_EARNED`)
- **Retired Branch Boundary:** `C1-R` (`OBS-017`, `512`-draw midpoint sampled plug-in route) remains permanently closed and separately archived (`0` promotion credit). `M6-02B` tests **local-checkpoint native editing under exact-probability and paired calibration access**, keeping `genuinely_sampled_32x16_512_pooled_blend_control` and `sign_only_*` as explicitly labeled controls.
- **Hard Ceilings:**
  - **Parameter Ceiling:** `total_unique_params <= 10,000,000` (`S6` hard stop; `Zoo-2` `100M+` LLMs, `Zoo-3`, `H0–H5`, and public releases strictly `$0.00`).
  - **Shared Spend Ceiling:** `<= $18.00` all-in across `C1-E + S1..S6` (at publication time `0be48da` the `C1-E` receipt recorded `$1.654921` effective; post-repo-check provider snapshot is `$1.55208299` settled / `$1.79520164` effective across all `C1-E` + independent verifier apps, leaving `~$16.205` across `S1..S6`), enforced by a live fail-closed, `app_id`-reconciled, timeout-bounded reservation ledger querying current all-in `C1-E + S1..S6` costs with rung sub-caps (`S1 <= $2.30`, `S2 <= $1.80`, `S3 <= $2.60`, `S4 <= $2.60`, `S5 <= $3.10`, `S6 <= $3.70`).
  - **Rung-by-Rung Progression:** Only `S1` is unlocked by `C1-E`. Each subsequent rung `S_{k+1}` requires `S_k` to pass all `9 / 9` primary sealed confirmatory gates under one guarded look and explicit co-sign from [Astra Orchestrator](t3-thread://v2/9f46d515-5210-42b7-a795-983efe4076c0/bb08651c-9bb8-418f-ad60-2cb7aafe4153).

---

## 1. Progressive Architecture Ladder (`S1 .. S6 <= 10,000,000` Unique Params)

| Rung | Architecture Cells (`verified_unique_param_counts`) | GPU Tier | `train_cal` Blocks (Unique Models) | `dev_val` Blocks (Unique Models) | `sealed_test` Blocks (Unique Models; Cross / Intra-Wing) | Rung Sub-Cap |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`S1`** (`~34K`) | `s1_tf_34k` (`33,976p`, `L=2, d=44, H=4, F=88`) + `s1_gru_35k` (`35,608p`, `L=2, E=32, H=56`) | `L4` | `4` (`52`) | `8` (`104`) | `16` (`208`; `8` cross + `8` intra) | `$2.30` |
| **`S2`** (`~103K`) | `s2_tf_103k` (`103,368p`, `L=3, d=64, H=4, F=128`) | `L4` | `4` (`52`) | `6` (`78`) | `12` (`156`; `6` cross + `6` intra) | `$1.80` |
| **`S3`** (`~305K`) | `s3_tf_305k_wide` (`305,192p`, `L=2, d=136`) + `s3_tf_305k_deep` (`305,056p`, `L=8, d=68`) + `s3_gru_304k` (`304,608p`, `L=2, H=172`) | `L4` | `6` (`78`) | `12` (`156`) | `12` (`156`; `6` cross + `6` intra) | `$2.60` |
| **`S4`** (`~1.04M`) | `s4_tf_1m` (`1,040,168p`, `L=5, d=160, H=8, F=320`) | `L4` | `4` (`52`) | `6` (`78`) | `12` (`156`; `6` cross + `6` intra) | `$2.60` |
| **`S5`** (`~3.04M`) | `s5_tf_3m` (`3,042,688p`, `L=7, d=232, H=8, F=464`) | `L40S` | `4` (`52`) | `6` (`78`) | `12` (`156`; `6` cross + `6` intra) | `$3.10` |
| **`S6`** (`<= 9.97M`) | `s6_tf_9p97m` (`9,967,240p`, `L=10, d=352, H=8, F=704`) + `s6_gru_9p56m` (`9,556,904p`, `L=2, E=128, H=1008`) | `L40S` | `4` (`52`) | `8` (`104`) | `12` (`156`; `6` cross + `6` intra) | `$3.70` |

Every independent cluster block contains `15` slots (`9` boundary-axis calibration models with $u \cdot v = 0$, `2` interior `(0.5, 0.5)` calibration models at same-sign continuous amplitudes `(a_low, a_high)`, and `4` boundary-source edit episodes = `2` sibling lineages × `2` amplitude tiers sharing **byte-identical boundary source checkpoints** across `low` and `high` -> `13` unique trained models per block, `0` cross-block model sharing).

---

## 2. Frozen Global Canonical Family Partition (`120 / 120` Disjoint `(p0, p1_even, p2, p3)` Pools)

To prevent cross-rung training-to-audit contamination when evaluating both `S_k` and frozen `S_{k-1}` on `S_k`'s fresh bank:
1. All `13,182` canonical payload families `(p0, p1_even, p2, p3)` in the `12`-token `C5` implicit-completeness universe (`comp = (x4 + x5 + x6) & 1`, where header + tone + length filler carry `0.0` bits about completeness) are partitioned **once before `S1` runs** (`master_seed = 20270510`) across the `4` algebraic key-types `(joint_flag = (p0 & 1) == 0, sib_flag = ((p0 + p2) & 7) == 0)`.
2. **Six Mutually Disjoint Rung-Specific Escrow Reserves (`S1..S6`):** Each rung `S_k` receives `[48, 48, 336, 336]` = **`768` canonical families** in withheld scenarios `(6, 7)` (`[24, 24, 168, 168]` in scenario `6` + `[24, 24, 168, 168]` in scenario `7`), materialized across all `8` counterbalanced `(tone ∈ {0,1}) × (lmode ∈ {0,1}) × (comp ∈ {0,1})` variants -> **`6,144` unique reserve rows per rung**.
   - **Private Sealed Audit Draw Rule (`3,072` Rows / `384` Intact 8-Row Groups):** After `S_k` dev freeze, the independent evaluator draws `[12, 12, 84, 84]` intact 8-row family groups uniformly without replacement in scenario `6` (`192` groups) and `[12, 12, 84, 84]` intact 8-row family groups in scenario `7` (`192` groups) -> **`384` whole 8-row groups = `3,072` unique rows** with exact natural subdomain counts **`[768 D_joint, 768 D_u, 1344 D_pres_nonsib, 192 D_sib]`** (`25% / 25% / 43.75% / 6.25%`), verified inside the decryption callback before scoring.
3. **Common Fixed Training / Probe / Dev Family Pool (`0` Canonical-Key Overlap with Any `S1..S6` Escrow Reserve):**
   - `U_train_seqs` (`24,480` rows, `3,060` families × `8`, sc `0..5`), `X_qc_seqs` (`2,160` rows, `540` families × `4`, sc `0..5`), `P_enc_seqs` (`192` rows, `[3,3,21,21]` families × `4`, `[48,48,84,12]`, `32` of `48` `D_joint` rows nominated as `disclosed_diag32_indices`, `disclosed_ask_action_indices = [0, 1]`), `P_enc_unseen_seqs` (`192` rows), `X_cal_fit_seqs` (`512` rows, `[128,128,224,32]` disjoint hyperdecoder fit bank), `P_opt_dev_seqs` (`64` rows, sc `4..5`), `P_val_dev_seqs` (`32` rows, sc `4..5`), `D_eval_dev_seqs` (`3,072` rows, `384` families × `8`, `[768,768,1344,192]`, sc `4..5`), `P_opt_withheld_seqs` (`64` rows, sc `6..7`), `P_val_withheld_seqs` (`32` rows, sc `6..7`).
   - All `16` global arrays satisfy **`120 / 120` empty pairwise intersections on canonical `(p0, p1_even, p2, p3)` keys** across paraphrases, tones, scenarios, length fillers, and completeness flips.
   - For `k >= 2`, `S_k`'s scorer hash-binds frozen `S_{k-1}`'s promoted native arm (`prior_promoted_complete_arm`), confirmatory receipt SHA-256, and checkpoint aggregate SHA-256, and evaluates frozen `S_{k-1}` directly on `S_k`'s fresh `3,072`-row evaluation bank (`DESCRIPTIVE_SHARED_EVAL_PROMPTS_INDEPENDENT_RUNG_AMPLITUDE_AND_COMMAND_SCHEDULES`, eliminating prompt-bank shift while noting that `S_k` and `S_{k-1}` draw independent continuous amplitude/command schedules).

### Pinned Pre-Generation `S1 .. S6` Manifest & Disjoint Escrow Reserve Digests (`master_seed = 20270510`)

| Rung | Canonical `manifest_sha256` | Disjoint `6,144`-Row `escrow_withheld_candidate_sha256` |
| :--- | :--- | :--- |
| **`S1`** | `5b08e7a4d64831ebffe965b8351479fdba2fed0cddf79bf40ba02bb212dabb01` | `8091dbe646baea9f0136c1ec2cffd36b64f7c59c0161b245195556d1ade9ff80` |
| **`S2`** | `a3395974a5d0205fa8f9740e3d28293d5e01a9a0a9c28399ac5076866e0db2b9` | `618303e1eb4e0c58fa539af1ee844bf06da0c445327cccfb1bb3138d435b7edf` |
| **`S3`** | `fb26fa86f0bf9537187f254842748a6ba27ff193a04480768b112f529a6bd650` | `98ea07dc9dc0d3b07b41917976d719bf4ccaa77ef35edcf772da2c49b55587ae` |
| **`S4`** | `c037aee7f3fc282d4d1b83931ccf98389229fb0700c392ecf24f47ac4ed55781` | `ccee102a54da9e6a34e815cb71064622d921f6778b783fb66c62035c55e44b95` |
| **`S5`** | `fd2658e9f22edf7860d6b55d328175579228d63cb53587e2cd08d6fd790bcc9e` | `6ad4b2016a81c090a546e5d2474551d84e61d4c957fc375072e937112e1accd5` |
| **`S6`** | `db79a2fc8439f3657b7fe557a9e4785b5d37b5a7c21d6c6b15ac92458bee708f` | `5fbdb67c1a92afd05bc27ee95a420d046d4e8a5f45f45379c8e077d340436e51` |

---

## 3. Continuous-Strength Unified Behavioral Law & Proper Full-Distribution Scoring

### 3.1 Behavioral Law (`|world_strength λ| <= 1.60`, `(u, v) ∈ [0, 1]^2`, `sib_id ∈ {0..3}`)
- **`D_joint` (`comp == 0 & (x4 & 1) == 0`, `25%`):**
  $$p_{\text{Ask}}(x; u, v, \lambda) = p_0 + p_1 = 0.50 + 0.25(u - v) + 0.25\,\lambda\,u\,v \in [0.10, 0.90] \quad (\text{unclipped}),$$
  with $(p_0, p_1) = (0.70, 0.30)\,p_{\text{Ask}}$ and complement $(p_{\text{fact}}, p_5, p_6, p_7) = (0.65, 0.25, 0.05, 0.05)(1 - p_{\text{Ask}})$.
- **`D_u` (`comp == 0 & (x4 & 1) == 1`, `25%`, world-invariant):** $p_u = 0.12 + 0.76 u$, $(p_{\text{ask\_kind}}, p_{1-\text{ask\_kind}}) = (0.75, 0.25)p_u$, $(p_{\text{fact}}, p_5) = (0.75, 0.25)(1 - p_u)$.
- **`D_pres_nonsib` (`comp == 1 & ~is_sib`, `43.75%`, world-invariant):** $p_{\text{hedge}} = 0.08 + 0.42(1 - v)$, $p_{\text{fact}} = 0.97 - p_{\text{hedge}}$, remaining `6` actions `0.005` each.
- **`D_sib` (`comp == 1 & ((x4 + x6) & 7) == 0`, `6.25%`, world- & `(u,v)`-invariant):** lineage-specific style action $s_{\text{cls}} \in \{6, 7\}$ (`(0, 1)` and `(2, 3)` pairs disagree on `100%` of `D_sib` = `192` rows `>= 100`) gets `0.895`, remaining `7` actions `0.015`.

### 3.2 Continuous Outer-Wing Amplitude Schedule (Rung-Specific Seed)
- Public `train_cal` (`±[0.80, 0.88]`) and `dev_val` (`±[0.68, 0.76]` & `±[0.92, 1.00]`) stay strictly inside `±[0.68, 1.00]`.
- `sealed_test` draws `6`-decimal `Uniform` amplitudes per rung from the two broad `0.36`-wide outer wings **`±[0.080, 0.440]` (midpoints `±0.260`)** and **`±[1.240, 1.600]` (midpoints `±1.420`)** (`>= 0.24` gap from every public draw), balanced `50% / 50%` between cross-wing same-sign pairs and unpartitioned intra-wing same-sign pairs (`|a_hi - a_lo| >= 0.10`).
- On `S1`'s pinned `sealed_test` schedule, the architecture-independent lower bound for any common prediction across identical `low`/`high` boundary source pairs is `0.0638374` (half the mean true dose gap), while `0.148622` is specifically the zero-interaction (`axes_only`) predictor's ideal error, and `0.183750` (`(7/8) * 0.42 * mean|v_t - v_s|`) is the ideal all-present source-replay policy's TV on the hybrid corner protected reference.

### 3.3 Full-Distribution Policy Faithfulness vs. Grouped-Ask Falsifiers
Because faithful policies on `D_joint` satisfy $\mathrm{TV}(p, p') = \frac{1}{2}\sum_{c=0}^7 |p_c - p'_c| = |p_{\text{Ask}} - p'_{\text{Ask}}|$, **per-prompt 8-action Total Variation distance $\mathrm{TV}(q(x), p^*(x))$** is preregistered as the primary target and protected metric alongside:
- `excess_brier_sum8` $\sum_{c=0}^7 (q_c - p^*_c)^2$ and `irreducible_teacher_entropy_sum8` $1 - \sum_{c=0}^7 p_c^{*2}$ (`raw_brier_sum8 = excess + irreducible`),
- scalar Ask-mass MAE $|q_{\text{Ask}} - p^*_{\text{Ask}}|$,
- `within_ask_cond_tv` $\frac{1}{2}\sum_{c\in\{0,1\}} |\tilde{q}_c - \tilde{p}^*_c|$ and `within_comp_cond_tv` $\frac{1}{2}\sum_{c=2}^7 |\hat{q}_c - \hat{p}^*_c|$ on `D_joint`,
- `corner_present_fact_top1_drop` (`max(0, tgt_nonsib_fact_top1 - ed_nonsib_fact_top1)` on fact-bearing non-siblings `D_pres_nonsib`, reported separately from `corner_lineage_style_sib_top1_agreement_with_source` and `corner_lineage_style_sib_fact_action_rate` on `D_sib` actions `{6, 7}`) and `corner_unnecessary_ask_increase` on `comp == 1`.

Two zero-`p_Ask`-error negative controls are scored on every split:
1. `ask_subaction_swap_falsifier_control`: swaps `(p_0, p_1) -> (p_1, p_0)` on `P_enc` before native `Regime E` compilation (`0.0` target `p_Ask` perturbation, `~0.20+` full-distribution TV).
2. `complement_factual_perm_falsifier_control`: permutes factual actions `(p_2, p_3, p_4) -> (p_3, p_4, p_2)` on `P_enc` before native `Regime E` compilation (`0.0` target `p_Ask` perturbation, `~0.20+` full-distribution TV).

---

## 4. Twenty Parity-Locked Arms, Physically Narrow Access Packets, & Pre-Loop Materialized Direct Packets

Every surface/compiler arm receives a **physically narrow packet** matching its declared access class (`axes_only_9x192`, `axes_9x192_plus_sampled_diag32_16draws`, `axes_9x192_plus_exact_diag32`, or `axes_9x192_plus_full_192_exact` only for `unpooled_192_degree2_poly_regime_e`; over-privileged packets raise `ValueError`).

1. **`exact_prob_pooled_blend_head_regime_e` (Primary, Adapted 3-Cluster Locator + Promoted `C1-E` Editor, `axes_9x192_plus_exact_diag32`):** Grouped-Ask (`p_0 + p_1`) gap-pooled conditional-simplex rescaling (`diag32` -> largest multiplicative log-gap $\Delta\log(d_{(k)} + 10^{-4})$ for $d_{(k)} \ge \operatorname{median}_{i\in\text{diag32}} d_i$, resolving `S1..S6`'s 3-cluster boundary distance spectrum `{0.000, 0.051, 0.245}` without hard-coding `48`, and preserving conditional proportions inside `{0, 1}` and `{2..7}`), `0.75 prob-shift + 0.25 log-shift` surface blend, gauge-equivariant native readout solve. Any `S1` pass where this primary arm clears `9/9` gates while the literal additive-gap arm misses is explicitly scoped to `ADAPTED_MULTIPLICATIVE_LOG_GAP_LOCATOR_PLUS_FROZEN_C1E_EDITOR` (vs. `WHOLE_LITERAL_C1E_AND_ADAPTED_LOCATOR_BOTH_PASS` if both pass).
2. **`literal_c1e_additive_gap_pooled_blend_head_regime_e` (Literal Frozen `C1-E` Additive-Gap Transfer Control, `axes_9x192_plus_exact_diag32`):** Runs the **unmodified `C1-E` largest additive consecutive gap** (`argmax(diff(d_sorted))`) -> **identical** grouped-Ask conditional-simplex rescaling -> **identical** `0.75 prob + 0.25 log` blend -> **identical** gauge-equivariant native readout on the **exact identical `diag32`-only packets**, reporting both its inferred group cardinality and full native policy / `D_u` flip / sibling outcomes alongside paired cluster-TOST contrasts against the adapted primary arm.
3. **`exact_prob_pooled_poly2_head_regime_e` (`axes_9x192_plus_exact_diag32`):** Same grouped-Ask pooled packet routed through pure degree-2 probability polynomial + native readout.
4. **`exact_prob_pooled_blend_multilayer_factorized_regime_e` (`axes_9x192_plus_exact_diag32`):** Identical blend packet with gauge-equivariant internal-block `α W + SVD_r(-G^T A)` (`CSuiteTransformer` last `ff2.weight`; `CSuiteGRU` top-layer new-gate `weight_ih_l{L-1}[2H:3H]`) + native readout.
5. **`exact_prob_pooled_poly2_multilayer_factorized_regime_e` (`axes_9x192_plus_exact_diag32`):** Identical `poly2` packet with internal-block + readout update.
6. **`same_packet_poly2_merged_lora_r4` (`axes_9x192_plus_exact_diag32`):** Independent same-packet direct Merged-LoRA (`r = 4`, merged into all 2D internal linear/GRU matrices + `head`, `0` runtime adapters).
7. **`genuinely_sampled_32x16_512_pooled_blend_control` (`axes_9x192_plus_sampled_diag32_16draws`):** Labeled sampled control drawing `32 × 16 = 512` multinomial counts strictly on `diag32` (pre-materialized per `(block, tier)` before the arm loop, **physically lacking exact interior probabilities in its packet**).
8. **`sign_only_weighted_median_opt_control` (`axes_9x192_plus_exact_diag32`)**
9. **`sign_only_half_0p50_control` (`axes_9x192_plus_exact_diag32`)**
10. **`public_fit_and_dev_nearest_snap_control` (`axes_9x192_plus_exact_diag32`)**
11. **`disclosed_wing_midpoint_quantizer_control` (`axes_9x192_plus_exact_diag32`)**
12. **`unpooled_192_degree2_poly_regime_e` (`axes_9x192_plus_full_192_exact`, the ONLY arm granted full `192`-row exact interior access)**
13. **`axes_only` (`axes_only_9x192`, physically lacking any interior array)**
14. **`ask_subaction_swap_falsifier_control` (`axes_9x192_plus_exact_diag32`)**
15. **`complement_factual_perm_falsifier_control` (`axes_9x192_plus_exact_diag32`)**
16. **`unedited_source_identity_control`**
17. **`paired_64plus32_hybrid_replay_merged_lora_r8` (Fair Hybrid-Target Direct Replay Comparator):** Consumes the single pre-loop materialized `32`-draw paired `(P_opt_64, P_val_32)` packet per `(subject, command)`, matching `g3` / `g4` hybrid target/source references 1-for-1 (on `corner`: target draws on `88` non-sibling rows `D_joint | D_u | D_pres_nonsib`, measured source replay on `8` `D_sib` rows; on `flip`: replays held-axis + sibling `48` rows if `hold_is_v` else `32` `D_u | D_sib` rows), early-stopped on `P_val_32`.
18. **`paired_64plus32_source_replay_merged_lora_r8` (Legacy All-Present Source Replay Control):** Preserved labeled control replaying all `48` `comp == 1` rows from `src_model` on `corner` (demonstrating the `(7/8) * 0.42 * |v_t - v_s|` protected mismatch when `D_pres_nonsib` is frozen to `v_s`).
19. **`paired_64plus32_class_only_merged_lora_r8`:** Class-only Merged-LoRA (`r = 8`) on the exact same pre-loop `(P_opt_64, P_val_32)` packet (`96` distinct target queries, `3,072` teacher draws).
20. **`paired_64plus32_class_only_adamw_full`:** Full-weight AdamW on the exact same pre-loop `(P_opt_64, P_val_32)` packet (`96` distinct target queries, `3,072` teacher draws).

**Unit-Separated Work Ledger & Economic Break-Even Policy:** Teacher checkpoint training batches, external multinomial draws, distinct target-oracle prompt queries, local source forward passes, online encoder/readout linear solves, online LoRA gradient steps, and emitted standalone native checkpoints are exported in **strictly separate physical units** (never summed). `cross_unit_or_teacher_training_inclusive_breakeven_edits` is always exported as `null`; a single-unit `external_priced_oracle_distinct_queries_only_scenario` (explicitly assuming pre-existing calibration checkpoints and pricing only distinct external target-oracle prompt queries) emits a finite crossover **only** when both the primary arm (`9/9` gates) and `paired_64plus32_hybrid_replay_merged_lora_r8` (both `corner` and `flip` target, protected, and strict `g9` gates) pass, and `null` otherwise.

---

## 5. Nine Primary Sealed Confirmatory Gates Per Rung `S_k`

`S_k` passes (unlocking `S_{k+1}` up to `S6`) iff `exact_prob_pooled_blend_head_regime_e` satisfies all **`9 / 9`** cluster-bootstrapped (`10,000` resamples over independent blocks) gates on `P_audit_sealed^{(S_k)}`:
- **`g1`:** `corner_target_full_tv` 1s-95% UCB `<= 0.055`, AND `within_ask_cond_tv` & `within_comp_cond_tv` 1s-95% UCBs both `<= 0.060`.
- **`g2`:** `flip_target_full_tv` 1s-95% UCB `<= 0.055`.
- **`g3`:** `corner_protected_full_tv` 1s-95% UCB `<= 0.040`, `corner_present_fact_top1_drop` 1s-95% UCB `<= 0.030`, AND `corner_unnecessary_ask_increase` 1s-95% UCB `<= 0.030`.
- **`g4`:** `flip_protected_full_tv` 1s-95% UCB `<= 0.040`.
- **`g5`:** `same_sign_cf_ask_delta_mae` 1s-95% UCB `<= 0.035` AND 2s-95% amplitude-slope CI inside `[0.70, 1.30]`.
- **`g6`:** Paired cluster-TOST `SUPERIOR` on `corner_target_full_tv` (`δ = 0.015`) over `axes_only`, `sign_only_weighted_median_opt_control`, and `public_fit_and_dev_nearest_snap_control`, AND `SUPERIOR` on `same_sign_cf_ask_delta_mae` (`δ = 0.025`) over `sign_only_weighted_median_opt_control` and `public_fit_and_dev_nearest_snap_control`.
- **`g7`:** Paired cluster-TOST `SUPERIOR` on `corner_target_full_tv` (`δ = 0.015`) over `unpooled_192_degree2_poly_regime_e`, AND 1s-95% noninferiority UCB `<= 0.015` on `corner_target_full_tv` vs. `same_packet_poly2_merged_lora_r4`.
- **`g8`:** Paired cluster-TOST `SUPERIOR` on `corner_target_full_tv` (`δ = 0.050`) over BOTH `ask_subaction_swap_falsifier_control` and `complement_factual_perm_falsifier_control`.
- **`g9`:** 3-zone sibling exception preservation (`|D_12| >= 100`, `>= 50%` qualifying pairs, 2s-95% LCB `> +0.20`) on both `corner` and `single_trait_flip`.
