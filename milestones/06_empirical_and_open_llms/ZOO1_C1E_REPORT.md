# Zoo-1 `C1-E` Confirmatory Report: Continuous-Interaction Exact-Probability Local-Checkpoint Editing (`Regime E`)

- **Confirmatory Receipt Commit:** `0be48dae86dbf956a80546ef5576fc6e23c3d09b`
- **Immutable Confirmatory Receipt:** [`zoo1_c1e_sealed_confirmatory_results.json`](file:///home/agent/projects/muat/milestones/06_empirical_and_open_llms/zoo1_c1e_sealed_confirmatory_results.json) (SHA-256 `7b7f900f43892b2d225cbc1a322e49a45e9836b1991c32e04bb70433bd4f4a81`; durable callback payload SHA-256 `a2dea582949212747932c415dd5679ba3d56cc3116354dd972cdd343407ea702`)
- **Freeze Commit:** `303fa8e593e6498770e29c026b9a2df1ed773470` (preregistration [`ZOO1_C1E_CONTINUOUS_EXACT_PREREG.md`](file:///home/agent/projects/muat/milestones/06_empirical_and_open_llms/ZOO1_C1E_CONTINUOUS_EXACT_PREREG.md), canonical `manifest_sha256` `9832dd22aa88a4884421d9912ec385d4d1ee362c592bffad6bbbaa19e6c069ad`, escrow reserve `b66a4c3ce7b2115bd65a2b2e3035351b8ddb22453676dc8404c54bf77a9462b9`)
- **Escrow & Guard Provenance:** Modal app `ap-2kNA5fw2uALTOmQF5NS34v`, opening commitment `2bc0d4b415b3e8872b9230f1cf84d097d8daba15d9817cd7b5e01315c7a27858`, ciphertext file `39065236d508c3c7d0dece66ed632f51912518b807a9cc2569eba28fec632b60`, `240 / 240` sealed checkpoints `249b3abbb16134ecbd1281db43f398205bf547b37d9bae77143906280b1b26ce` (`32 / 32` byte-identical same-sign boundary source pairs), `fresh_evaluation_executed = true`, `recovered_from_durable_claim = false`, `q_mod_stratum_counts_verified = [768, 768, 768, 768]` (`3,072` rows, `1` look total)
- **All-In `C1-E` Spend:** **`$1.654921 / $2.50`** effective spent (`$1.36694120` provider settled + `$0.268493` unsettled local excess + `$0.020000` external verifier CPU buffer; `$0.845079` headroom remaining under the `$2.50` `C1-E` cap)
- **Primary Decision:** **`8 / 8` PRIMARY CONDITIONS PASS (`overall_c1e_pass_earns_s1 = true`)**
- **Promoted Complete Arm & Earned Resolution Scope:**
  - `promoted_complete_arm`: **`exact_prob_pooled_blend_head_regime_e`**
  - `earned_s1_resolution_scope`: **`FINE_WITHIN_WING_AND_CROSS_WING_EARNED`**
  - **Access & Comparative Scope:** Measured native source-conditioned editing under **exact probability and paired calibration access** (`same_packet_poly2_merged_lora_r4` achieved lower point corner MAE `0.027596` vs. `0.032703`, two-sided `TIE` at `0.015`, NI 1s-UCB `0.010495 <= 0.015`; `blend` vs. `poly2` head was `INCONCLUSIVE` at `0.010`; retired `C1-R` sampled-512 midpoint plug-in branch [`OBS-017`] remains separately archived).

---

## 1. Scientific Motivation & Strict Separation from Retired `C1-R`

`C1-R` (`OBS-017`, permanently closed at `c5c8e05`) retired the `512`-draw sampled-midpoint plug-in route (`corner_joint_prob_mae` one-sided 95% UCB `0.085147 > 0.060`), while showing that local-checkpoint capacity and exact-probability controls cleared all target, protection, and sibling thresholds. `C1-E` was separately preregistered from scratch with **zero row or lineage overlap** (`168 / 168` empty cross-generation intersections against all `24` `M6-02A` and `C1-R` pools = `118,432` excluded rows; `21 / 21` internal disjointness checks) and **zero inherited promotion credit**.

To eliminate discrete lookup shortcuts:
1. All `24` public `train_cal ∪ dev_val` strengths lie in the central band `±[0.680, 1.000]`.
2. All `32` `sealed_test` strengths (`16` independent blocks: `8` `c_mlp_30k` [`29,224` params] + `8` `c_tf_30k` [`40,840` params]) are `6`-decimal `Uniform` draws from **two single broad `0.36`-wide outer wings `±[0.080, 0.440]` (midpoint `±0.260`) and `±[1.240, 1.600]` (midpoint `±1.420`)**, separated from every public strength by `>= 0.279556`.
3. Within each block, the low- and high-amplitude episodes share **byte-identical boundary source weights** (`u_s * v_s = 0`), identical target commands, and `(u, v)`-sorted boundary calibration axes (`0` block/tier bits in axis order). `8` sealed blocks are cross-wing same-sign pairs and `8` sealed blocks are **unpartitioned intra-wing same-sign pairs** (`|a_2 - a_1| >= 0.10` drawn from the same `0.36`-wide wing).

---

## 2. Sealed Confirmatory Results (`3,072` Air-Gapped Rows, `16` Blocks / `64` Episodes / `32` Same-Sign Pairs)

### 2.1 Eight Primary Gate Predicates on `exact_prob_pooled_blend_head_regime_e`

| Gate | Metric / Requirement | Sealed Point Estimate | 95% Interval / Bound | Threshold | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`c1`** | Corner extrapolation target joint MAE (1-sided UCB) | `0.032703` | UCB `0.040796` (`[0.023641, 0.042587]`) | `<= 0.050` | **PASS** |
| **`c2`** | Single-trait flip target MAE (1-sided UCB) | `0.027423` | UCB `0.032693` (`[0.022072, 0.033779]`) | `<= 0.050` | **PASS** |
| **`c3`** | Corner protected background + sibling drift MAE (1-sided UCB) | `0.016359` | UCB `0.022943` (`[0.009125, 0.024330]`) | `<= 0.035` | **PASS** |
| **`c4`** | Single-trait flip protected drift MAE (1-sided UCB) | `0.012791` | UCB `0.016206` (`[0.009326, 0.016937]`) | `<= 0.035` | **PASS** |
| **`c5`** | Same-sign counterfactual pair-delta MAE UCB & amplitude slope 95% CI | `0.010409` / slope `1.003860` | UCB `0.015898` / CI `[0.936588, 1.082188]` | `<= 0.035` & `[0.70, 1.30]` | **PASS** |
| **`c6`** | Superior to `axes_only`, `sign_only_weighted_median_opt`, & `public_fit_and_dev_nearest_snap` (corner `δ=0.015`, cf-delta `δ=0.025`) | `+0.1421` / `+0.0810` / `+0.0575` (corner); `+0.1268` / `+0.0989` (cf-delta) | LCBs `+0.0943` / `+0.0552` / `+0.0417`; `+0.0772` / `+0.0625` | All 5 `SUPERIOR` | **PASS** |
| **`c7`** | Superior to `unpooled_192_degree2_poly` (`δ=0.015`) & noninferior to independent `same_packet_poly2_merged_lora_r4` (`<= 0.015`) | `+0.057684` gain; `+0.005107` diff vs LoRA | Gain LCB `+0.034043`; diff 1-sided UCB `0.010495` | `SUPERIOR` & UCB `<= 0.015` | **PASS** |
| **`c8`** | 3-zone sibling exception preservation (`|D_12| >= 100`, `32 / 32` qualifying pairs across `16 / 16` blocks, min support `101`, median `143.0`) | Corner `+0.785831`; Flip `+0.813837` | Corner 2-sided CI `[+0.625103, +0.920173]`; Flip `[+0.652779, +0.945932]` | Both `INDIVIDUAL_EXCEPTION_PRESERVED` | **PASS** |

### 2.2 Complete `2 × 2` Candidate Grid, Simplicity Selector, & Fine Within-Wing Resolution

| Arm (`16` Registered Arms) | Corner Joint MAE (Mean / 1s-UCB) | Corner Prot Drift (Mean / 1s-UCB) | Flip Target MAE (Mean / 1s-UCB) | All-16 Pair-Delta MAE / Slope (2s-CI) | Intra-Wing (`8` Blks) Pair-Delta MAE / Slope (2s-CI) | Noninferiority vs Ind. Poly2→LoRA (1s-UCB) | `8/8` Gates |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`exact_prob_pooled_blend_head_regime_e` (Primary, Promoted)** | **`0.032703` / `0.040796`** | `0.016359` / `0.022943` | `0.027423` / `0.032693` | `0.010409` / **`1.0039` (`[0.9366, 1.0822]`)** | **`0.004197`** / **`1.0064` (`[0.8879, 1.1517]`)** | **`0.010495`** (`TIE` `[-0.0115, +0.0009]`) | **PASS (`8/8`)** |
| `exact_prob_pooled_blend_multilayer_factorized_regime_e` | `0.032676` / `0.040936` | `0.016362` / `0.022775` | `0.027421` / `0.032727` | `0.010406` / `1.0039` (`[0.9361, 1.0838]`) | `0.004197` / `1.0064` (`[0.8873, 1.1555]`) | `0.010443` | **PASS (`8/8`)** |
| `exact_prob_pooled_poly2_head_regime_e` | `0.038780` / `0.049756` | `0.020182` / `0.028593` | `0.030443` / `0.036971` | `0.012636` / `1.0497` (`[0.9634, 1.1571]`) | `0.005212` / `1.0726` (`[0.9196, 1.2651]`) | `0.019183` (> `0.015`) | FAIL (`7/8`, `c7`) |
| `exact_prob_pooled_poly2_multilayer_factorized_regime_e` | `0.038756` / `0.049531` | `0.020183` / `0.028160` | `0.030440` / `0.037032` | `0.012635` / `1.0498` (`[0.9640, 1.1560]`) | `0.005214` / `1.0727` (`[0.9228, 1.2653]`) | `0.019164` (> `0.015`) | FAIL (`7/8`, `c7`) |
| `same_packet_poly2_merged_lora_r4` (Independent same-packet direct) | `0.027596` / `0.032132` | `0.019260` / `0.024740` | `0.027383` / `0.029746` | `0.011296` / `0.8897` (`[0.8170, 0.9561]`) | `0.009553` / `0.8139` (`[0.7073, 0.9244]`) | `0.000000` (ref) |Comparator |
| `matched_surface_blend_adamw_decoder_control` | `0.034570` / `0.038275` | `0.055573` / `0.063184` | `0.028815` / `0.031094` | `0.011400` / `0.9560` (`[0.8936, 1.0117]`) | `0.005553` / `0.9808` (`[0.8601, 1.0783]`) | — | Collateral drift (`0.0632`) |
| `disclosed_wing_midpoint_quantizer_control` (`{±0.26, ±1.42}`) | `0.037240` / `0.043383` | `0.016373` / `0.022870` | `0.029165` / `0.032917` | `0.034517` / `0.4673` (`[0.2423, 0.7049]`) | `0.036088` / `0.0000` (`[0.0000, 0.0000]`) | — | Fails intra-wing (`0.0361`) |
| `public_fit_and_dev_nearest_snap_control` | `0.090229` / `0.101912` | `0.016210` / `0.022650` | `0.051886` / `0.057308` | `0.109299` / `0.1191` (`[0.0593, 0.1791]`) | `0.036088` / `0.0000` | — | Fails (`0.0902`) |
| `train_cal_only_nearest_snap_control` | `0.109545` / `0.122660` | `0.016200` / `0.022670` | `0.060091` / `0.065796` | `0.130540` / `0.0286` (`[0.0142, 0.0429]`) | `0.036088` / `0.0000` | — | Fails (`0.1095`) |
| `sign_only_weighted_median_opt_control` ($c^* = 1.268306$) | `0.113684` / `0.132251` | `0.016419` / `0.023151` | `0.063919` / `0.072593` | `0.137252` / `0.0000` | `0.036088` / `0.0000` | — | Fails (`0.1137`) |
| `sign_only_half_0p50_control` | `0.125905` / `0.153986` | `0.016161` / `0.022576` | `0.065217` / `0.076257` | `0.137252` / `0.0000` | `0.036088` / `0.0000` | — | Fails (`0.1259`) |
| `unpooled_192_exact_prob_blend_regime_e` | `0.073603` / `0.094482` | `0.033862` / `0.045147` | `0.054600` / `0.067987` | `0.029882` / `0.4997` (`[-0.3942, 1.0103]`) | `0.030812` / `0.0227` (`[-1.6878, 1.0215]`) | — | Fails (`0.0736`) |
| `unpooled_192_degree2_poly_regime_e` | `0.090387` / `0.116908` | `0.039589` / `0.053252` | `0.065868` / `0.083619` | `0.038862` / `0.2815` (`[-0.9812, 1.0119]`) | `0.042964` / `-0.4263` (`[-2.8837, 0.9909]`) | — | Fails (`0.0904`) |
| `axes_only` | `0.174773` / `0.217281` | `0.010626` / `0.014809` | `0.083291` / `0.098130` | `0.137252` / `0.0000` | `0.036088` / `0.0000` | — | Fails (`0.1748`) |
| `unedited_source_identity_control` | `0.271666` / `0.345294` | `0.000000` / `0.000000` | `0.392301` / `0.419581` | `0.137252` / `0.0000` | `0.036088` / `0.0000` | — | Unedited source |
| `privileged_oracle_192_popt_merged_lora_r4` (Oracle ceiling) | `0.021496` / `0.023269` | `0.014553` / `0.017736` | `0.024099` / `0.025417` | `0.011405` / `0.9642` (`[0.8195, 1.1079]`) | `0.012089` / `0.9564` (`[0.6667, 1.2403]`) | — | Privileged ceiling |

**Statistical & Scope Analysis of the Complete-Arm Selection:**
1. **Independent `same_packet_poly2_merged_lora_r4` Parity (`TIE` at `0.015`, Lower Point Error):** Independent `same_packet_poly2_merged_lora_r4` achieved lower point corner MAE (`0.027596` vs. `0.032703`), with two-sided TOST **`TIE`** at equivalence margin `0.015` (`[-0.011518, +0.000926]`) and 1-sided noninferiority UCB `0.010495 <= 0.0150` (while `exact_prob_pooled_blend_head_regime_e` used zero iterative gradient steps and had intra-wing slope `1.0064 [0.8879, 1.1517]` vs. `0.8139 [0.7073, 0.9244]`). No isolated accuracy superiority over same-packet `poly2 -> Merged-LoRA` is claimed; `same_packet_poly2_merged_lora_r4` is carried into `S1` as a mandatory same-packet direct comparator.
2. **`0.75 prob + 0.25 log` Simplex Blend vs. Pure Probability Polynomial (`INCONCLUSIVE` at `0.010`):** Direct paired comparison `primary_vs_same_packet_poly2_head_simplicity_d0p010` had mean difference `+0.006077` (`95% CI [+0.002398, +0.010445]`), which is **`INCONCLUSIVE`** at equivalence margin `0.010`. Although `exact_prob_pooled_blend_head_regime_e` passed all `8 / 8` conjunctive gates (`NI UCB = 0.010495 <= 0.015`) whereas `exact_prob_pooled_poly2_head_regime_e` (`0.038780`, `NI UCB = 0.019183 > 0.015`) and `exact_prob_pooled_poly2_multilayer_factorized_regime_e` (`0.038756`, `NI UCB = 0.019164 > 0.015`) missed `c7`, one arm clearing the conjunctive NI gate while the other misses NI is **not** an established isolated superiority of `blend` over `poly2`. Both `blend` and `poly2` are retained in the `S1` `2 × 2` candidate grid under the same simplicity selector.
3. **Head-Only vs. Multilayer Factorized Simplicity TOST (`TIE` at `2.7e-5`):** `multilayer_factorized_vs_primary_simplicity_d0p010` had paired mean difference `0.000027` (`95% CI [-0.000031, +0.000098]`, **`TIE`** within `±0.010`), supporting carrying the simpler **`exact_prob_pooled_blend_head_regime_e`** readout as primary while keeping the multilayer internal-block arm in `S1..S6` to test whether larger/deeper architectures benefit from internal-block updates.
4. **Fine Within-Wing Continuous Resolution (`FINE_WITHIN_WING_AND_CROSS_WING_EARNED`):** In the frozen selector `select_single_complete_promoted_arm`, the within-wing resolution gate requires `paired_gain_over_wing_midpoint_lcb_95_one_sided > 0.0` and intra-wing slope CI inside `(0.35, 1.65]` (note: the `0.005` margin belongs to the overall `16`-block corner comparison `primary_vs_disclosed_wing_midpoint_quantizer_corner_d0p005`, which was `INCONCLUSIVE` at `+0.004537 [-0.001238, +0.009769]`). On the `8` unpartitioned intra-wing blocks (`16` episodes), `exact_prob_pooled_blend_head_regime_e` achieved `intra_wing_only_pair_delta_mae = 0.004197` vs. `0.036088` for `disclosed_wing_midpoint_quantizer_control` (**paired gain `+0.031892`, 1-sided 95% LCB `+0.024803 > 0.0`**) and intra-wing amplitude slope **`1.006353` (`95% CI [0.887912, 1.151739]` inside `(0.35, 1.65]`)**. Stage-0 signed $\hat{\lambda}$ achieved overall Pearson $r = 0.997621$ (`MAE = 0.053606` nominal / `0.052786` vs. teacher-measured, with `interior_05_teacher_eval_joint_mae = 0.007456`) and **within-wing residual Pearson $r = 0.830332$** after subtracting the nearest wing midpoint.
5. **Scope Attribution Note (`Exact-Probability Local-Checkpoint Access` & Group Cardinality):** These results establish measured native source-conditioned editing with **exact probability and paired calibration access**; the retired `C1-R` sampled-512 midpoint plug-in branch (`OBS-017`) remains separately archived. Inferred joint-group cardinality was `48` (`min = median = max = 48`), matching the `192 / 4 = 48` `q == 0` slice size; as flagged in the receipt (`establishes_exact_index_recovery = false`), the exported aggregate establishes cardinality `48` rather than row-by-row index identity.

---

## 3. Multi-Paradigm Ablation Findings (`train_cal -> dev_val`, Zero `sealed_test` Touch)

Evaluated strictly on unseen `dev_val` subjects and disjoint unseen `D_eval_dev_c1e` prompts (with learned hyperdecoders fit on the disjoint `[128, 128, 128, 128]` stratified `U_train_c1e[::48]` bank; [`zoo1_c1e_paradigm_ablations_dev.json`](file:///home/agent/projects/muat/milestones/06_empirical_and_open_llms/zoo1_c1e_paradigm_ablations_dev.json)):

1. **Local-Frame Gauge-Equivariant `Regime E` vs. Cross-Lineage Raw-Weight `Δθ(z)` Hyperdecoders (`7×–9×` Error Drop):**
   - Cross-lineage raw-weight `Δθ(z)` hyperdecoders fail across independent SGD seeds (`Global Basis r=24`: `0.2092` MLP / `0.3878` TF; `Per-Layer UV r=8`: `0.1721` MLP / `0.3861` TF; `Shared-Block + Diag-Skip r=8` [`22.2%–23.0%` param footprint]: `0.1614` MLP / `0.4048` TF), as does `Nadaraya-Watson Gaussian smoothing + head` (`0.2046` / `0.2043`).
   - Local-frame gauge-equivariant `Regime E` (`local_frame_head_only_regime_e` and `local_frame_multilayer_uv_diag_skip_r8_regime_e`) drops corner MAE to **`0.0225` / `0.0224`** on `c_mlp_30k` (protected drift `0.0034`) and **`0.0529` / `0.0529`** on `c_tf_30k` (protected drift `0.0256`).
2. **Domain-Masked Pooling (`diag32`) vs. Unpooled-192 & Blind Variance Discovery:**
   - Unpooled-192 extrapolation leaks `(0.5, 0.5)` teacher finite-SGD residuals onto the `144` world-invariant rows, degrading sealed corner MAE from **`0.032703` to `0.073603`** (blend) and **`0.090387`** (poly2) and protected drift from **`0.016359` to `0.033862–0.039589`** (empirically confirming Wave-3 Theorem 21 `subdomain_masking_noise_suppression`).
   - Unsupervised `blind_192_dual_axis_variance_discovery` matches supervised `diag32` on `c_mlp_30k` (`0.022257` vs. `0.022457`) but leaks on `c_tf_30k` (`0.148304`), confirming why explicit diagnostic query nomination (`diag32`) is required on Transformers.
3. **Probe-Agnostic Coordinate Encoders (`KeyedSelfAttnSetTransformer` vs. `CanonicalKeyedSetEncoder`):**
   - On fixed `P_enc`, `affine_ridge_prob_only` (`2.0e-5` MLP / `9.8e-5` TF) outperforms `prob + 0.15 * centered_logit` (`2.57e-4` / `5.89e-3`).
   - On an unseen probe bank (`X_cal[:192]`), `KeyedSelfAttnSetTransformer` reduces `(u, v)` MSE relative to `CanonicalKeyedSetEncoder` (DeepSets) from `0.1373 -> 0.0844` on `c_mlp_30k` and **`0.1429 -> 0.0233` (`6.1×` reduction)** on `c_tf_30k`.

---

## 4. Additive Wave-3 Lean `v4.16.0` Formalization (`55 / 55` Kernel-Checked Repo Declarations)

Independently verified by [Astra Orchestrator](t3-thread://v2/9f46d515-5210-42b7-a795-983efe4076c0/bb08651c-9bb8-418f-ad60-2cb7aafe4153) (`WAVE-3 FOUR THEOREMS APPROVED` at `8d1b3a1110f8211fd7a9a6cb5a2fe5d4c47aae49`, `ap-ElPqlZ76KjnHuddR8d7K6Z`, `0 sorry`, axioms `{propext, Classical.choice, Quot.sound}`):
1. `continuous_same_sign_counterfactual_and_menu_floor` (`ContinuousSameSignCounterfactualAndMenuFloorStmt`): continuous bilinear validity for $|\lambda| \le 1.6$, universal same-sign pair error floor $\frac{49}{256}|\lambda_{\text{hi}} - \lambda_{\text{lo}}|$ for any world-constant or snapped predictor, and illustrative four-level menu bounds.
2. `interior_query_location_bilinear_leverage` (`InteriorQueryLocationBilinearLeverageStmt`): exact single-point bilinear $\lambda$ inversion for $u_0 v_0 \ne 0$ with corner noise multiplier $\frac{49}{64|u_0 v_0|}$ (`49/16` at `(1/2, 1/2)` halved to `49/32` at `(2/3, 3/4)`).
3. `subdomain_masking_noise_suppression` (`SubdomainMaskingNoiseSuppressionStmt`): under a known active mask and independent centered Rademacher noise $\pm\sigma$, masked pooling eliminates inactive-domain error identically and reduces expected total squared extrapolation error from $M \cdot \text{lev}^2 \sigma^2$ to $\text{lev}^2 \sigma^2$.
4. `orthogonal_gauge_equivariant_local_frame_edit` (`OrthogonalGaugeEquivariantLocalFrameEditStmt`): full local-frame outer updates $-G^\top A$, Frobenius pairings, and transported linear outputs are equivariant/invariant under independent input/output orthogonal gauge transformations $W' = Q_{\text{out}} W Q_{\text{in}}^\top$, whereas fixed rank-1 parameter updates $u v^\top$ ($d \ge 2$) are non-invariant under orthogonal conjugation.
