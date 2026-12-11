# Prospective Preregistration (`v1.1` Pre-GPU Remediation): Lane-B Multi-Scale `B = 1..10` Behavioral Complexity Sweep (`<= 34,000` Controlled Anchor $\to$ `1M–5M` $\to$ `5M–10M` Real-HF)

- **Version & Gate Status:** **`v1.1` (Pre-GPU Remediation Spec Freeze + Two-Run Deterministic Modal CPU Falsifiers Only · `0` GPU Runs Dispatched · GPU Execution Gated on Independent Fresh-Context `gemini-4-neon` Audit via `--confirm-neon-lane-b-spec-v1-1-approved`)**
- **Lane-B Companion Artifacts (`v1.1` Active + `v1.0` Frozen Byte-for-Byte Untouched):**
  - Frozen Manifest (`v1.1`): [multiscale_b10_complexity_manifest_v1_1.json](multiscale_b10_complexity_manifest_v1_1.json)
  - Modal CPU Falsifier & Two-Run Replay Receipt (`v1.1`): [multiscale_b10_cpu_falsifier_receipt_v1_1.json](multiscale_b10_cpu_falsifier_receipt_v1_1.json)
  - Preserved Frozen Manifest (`v1.0`, Untouched): [multiscale_b10_complexity_manifest_v1.json](multiscale_b10_complexity_manifest_v1.json) · **SHA-256:** `391fdda77968805af7c2a3bd668ed745249a239e81c083c961ec81832fd27828`
  - Preserved Modal CPU Receipt (`v1.0`, Untouched): [multiscale_b10_cpu_falsifier_receipt_v1.json](multiscale_b10_cpu_falsifier_receipt_v1.json) · **SHA-256:** `b61815120668540332a710ba619529328a7442efd9461356b0fa4e1364d7faf8`
  - Implementation Module: [multiscale_b10_sweep.py](../../model_zoo/muat_lib/multiscale_b10_sweep.py)
  - Unit Tests & Tamper Falsifiers: [test_multiscale_b10_sweep.py](../../model_zoo/muat_lib/tests/test_multiscale_b10_sweep.py)
  - Modal Driver (`modal.App("muat-lane-b-multiscale-b10")`, `0` Volume Mounts): [modal_lane_b_multiscale_b10.py](../scripts/modal_lane_b_multiscale_b10.py)
- **Immutable Bound Upstream Artifacts (Untouched):**
  - Base Real-HF Census (`v1.0`): [real_hf_zoo_100k_10m_census.json](real_hf_zoo_100k_10m_census.json) · **SHA-256:** `ffd63f5dc67ebbe277d73a3c2c60266e4abadfe498f740b9dbb311c9fe90bf30`
  - CPU Eligibility Sidecar (`v1.1`): [real_hf_zoo_100k_10m_eligibility_sidecar_v1_1.json](real_hf_zoo_100k_10m_eligibility_sidecar_v1_1.json) · **SHA-256:** `f5399064c75aa4204f875bc72112b759dfd6e9456db25b793ba08e8b20fb166f`
  - Stage-2 Co-Signed Pre-Score (`v1.2.3`): [real_hf_zoo_pilot_prescore_v1_2_3.json](real_hf_zoo_pilot_prescore_v1_2_3.json) · **SHA-256:** `9456e26345c9a84d569ef707a9f376180e2767ac985bdc2bf72fa31dbb13306b`
- **Metered Compute & Single-Writer Billing Discipline:**
  - **Study ID & Sub-Cap:** `lane_b_b10_multiscale` (`$2.50` total sub-cap inside the `$50.00` all-time global cap; Carbon's main thread is the sole writer of `milestones/shared_project_billing_registry.json`).
  - **`v1.1` CPU Falsifier Envelope:** Strictly `--mode cpu-preflight` (`cpu = 4.0`, `timeout = 720s`, `rate = $0.40/hr`, worst-case reservation `(720 + 30) * 1 * 0.40 / 3600 = $0.083333 < $0.10`, **`0` GPU dispatches**).
  - **Post-Neon Bounded L4 GPU Sweep Envelope (Locked Behind `--confirm-neon-lane-b-spec-v1-1-approved`, `default = False`):** `--mode run-approved-multiscale-sweep` dispatches `2` parallel L4 workers (`vision` + `text_and_scale1`, `timeout = 900s`, `rate = $1.15/hr`, AST-verified worst-case reservation `(900 + 30) * 2 * 1.15 / 3600 = $0.594167 << $2.25` remaining inside Lane B's `$2.50` sub-cap after `$0.115583` `v1.0` CPU + `v1.1` CPU preflight).

---

## 1. Three-Scale Subject Ladder (`unique_params_by_data_ptr <= 10,000,000`, `0` Sealed Looks)

Every subject root across all three scales is audited with `count_unique_params_by_data_ptr` (`untyped_storage().data_ptr()` deduplication over `named_parameters(remove_duplicate=False)`), counting all token/positional embeddings, norms, trunk weights, and the complete output classification head.

| Scale Rung | Subject ID / Repository (`pinned_revision`) | Modality & Task (`K`) | Macro Family | Verified `unique_params_by_data_ptr` | Hooked `d_act` | Statistical Role |
|---|---|---|---:|---:|---:|---|
| **Scale 1 (`<= 34K`)** | `scale1_tf_34k_101way` (`Scale1ControlledTransformer101`, `seed=20261211`) | Sequence Tokens (`101`-way synthetic relational) | `T_controlled_preln_transformer_2L_4H` | **`33,917`** (`<= 34,000`, `0` buffers) | `40` | Controlled synthetic anchor |
| **Scale 2 (`1M–5M`)** | `Saeid/mobilevit-x-small-finetuned-lora-food101` (`59a9eac80d`) | Vision `ethz/food101` (`101`-way) | `V_hybrid_conv_vit` | **`1,971,733`** | `384` | Independent author (`saeid`) |
| **Scale 2 (`1M–5M`)** | `rajkr/mobilenet-v2-food101` (`0dea82e70d`) | Vision `ethz/food101` (`101`-way) | `V_mbconv_mobilenet` | **`2,353,253`** | `1280` | Independent author (`rajkr`) |
| **Scale 2 (`1M–5M`)** | `gokuls/bert_uncased_L-4_H-128_A-2_massive` (`0162e37f3d`) | Text `SetFit/amazon_massive_intent_en-US` (`60`-way) | `T_bi_encoder_bert` | **`4,790,204`** | `128` | Same-author descriptive series (`gokuls`) |
| **Scale 3 (`5M–10M`)** | `Tr13/my_awesome_food_model` (`f5e60c68b3`) | Vision `ethz/food101` (`101`-way) | `V_hybrid_conv_vit` | **`5,002,373`** | `640` | Independent author (`tr13`) |
| **Scale 3 (`5M–10M`)** | `gabrielganan/efficientnet_b1-food101` (`43641fcf5d`) | Vision `ethz/food101` (`101`-way) | `V_mbconv_mobilenet` | **`6,642,565`** | `1280` | Independent author (`gabrielganan`) |
| **Scale 3 (`5M–10M`)** | `gokuls/bert_uncased_L-6_H-128_A-2_massive` (`79ea75f805`) | Text `SetFit/amazon_massive_intent_en-US` (`60`-way) | `T_bi_encoder_bert` | **`5,186,748`** | `128` | Same-author depth series (`gokuls`, `H=128`) |
| **Scale 3 (`5M–10M`)** | `gokuls/bert_uncased_L-8_H-128_A-2_massive` (`8b498dc8d6`) | Text `SetFit/amazon_massive_intent_en-US` (`60`-way) | `T_bi_encoder_bert` | **`5,583,292`** | `128` | Same-author depth series (`gokuls`, `H=128`) |
| **Scale 3 (`5M–10M`)** | `gokuls/bert_uncased_L-2_H-256_A-4_massive` (`1d65f55692`) | Text `SetFit/amazon_massive_intent_en-US` (`60`-way) | `T_bi_encoder_bert` | **`9,606,460`** | `256` | Same-author width/depth contrast (`gokuls`, `H=256`) |

> [!NOTE]
> For `gokuls/bert_uncased_L-4_H-128_A-2_massive`, the instantiated `BertForSequenceClassification` module has **`4,790,204`** unique parameters by `data_ptr()` (`3,972,864` embeddings + `793,088` 4-layer encoder + `16,512` pooler + `7,740` 60-way classifier; whereas `4,837,756` corresponds to adding `7,744` to the `BertForPreTraining` parent's `4,830,012` without subtracting the parent's `47,548` replaced MLM/NSP pretraining heads).

### 1.1 Scale 1 (`<= 34,000`) Layer-by-Layer Storage Audit & `s1_gru_35k` Exclusion Proof

1. **Exact `33,917 <= 34,000` Unique-Storage Architecture (`Scale1ControlledTransformer101`, `0` Buffers):**
   - Hyperparameters: `vocab_size = 32`, `seq_len = 16`, `d_model = 40`, `n_heads = 4` (`head_dim = 10`), `n_layers = 2`, `d_ff = 88`, `num_classes = 101` (`0` tied tensors, `0` floating-point or integer buffers; `d_act = 40 > 32` so every fixed-root rank `d_sub in {8, 12, 16, 24, 32}` operates without clamping).
   - Layer-by-layer unique storage count:
     * `tok_emb.weight` (`32 x 40`) = `1,280`; `pos_emb` (`1 x 16 x 40`) = `640` (**embeddings subtotal = `1,920`**).
     * Per Pre-LN block (`b in {0, 1}`): `ln1` (`40 + 40 = 80`) + `qkv` (`120 x 40 + 120 = 4,920`) + `proj` (`40 x 40 + 40 = 1,640`) + `ln2` (`40 + 40 = 80`) + `ff1` (`88 x 40 + 88 = 3,608`) + `ff2` (`40 x 88 + 40 = 3,560`) = `13,888` (**2 blocks subtotal = `27,776`**).
     * `ln_f` (`40 + 40`) = `80`.
     * `head` (`nn.Linear(40, 101)`: `101 x 40 + 101`) = **`4,141`**.
     * **Complete Unique Storage Parameters:** `1,920 + 27,776 + 80 + 4,141 = 33,917 <= 34,000` (`83` parameters strictly below `34,000`).
2. **Explicit Exclusion of `s1_gru_35k` and Unadjusted `d_model = 44` `s1_tf_34k`:**
   - **`s1_gru_35k` (`CSuiteGRU(vocab_size=24, emb_dim=32, hidden_dim=56, num_layers=2)`):** Contains **`35,608 > 34,000`** unique storage parameters even with an `8`-class head (`768` embedding + `15,120` GRU layer 0 + `19,152` GRU layer 1 + `112` LayerNorm + `456` head), and reaches **`40,909 > 34,000`** when equipped with a `101`-class readout head (`nn.Linear(56, 101)` = `5,757`). Excluded under the strict `<= 34,000` Scale-1 ceiling.
   - **Unadjusted `s1_tf_34k` (`d_model = 44, d_ff = 88`):** Fits `<= 34,000` only with an `8`-class head (`33,976` params, `head = 360`); replacing `nn.Linear(44, 8)` with `nn.Linear(44, 101)` (`4,545` params) increases total unique storage to **`38,161 > 34,000`**. Setting `d_model = 40` (`vocab_size = 32, seq_len = 16, d_ff = 88`) satisfies `33,917 <= 34,000` with the full `101`-class head attached.
3. **Deterministic Synthetic `101`-Class Relational Sequence Task & `>= 98.5%` Disjoint `D_anchor_val` Gate:**
   - Each sequence $x \in \{0..31\}^{16}$ carries symmetric jittered left (`positions 0..7`) and right (`positions 8..15`) relational clauses embedded in uniform background distractor tokens `{24..31}`:
     * **Active Behavior Groups $G_0 \dots G_9$ (`60` classes $y = 6g + c$, $g \in \{0..9\}$, $c \in \{0..5\}$):** Group motif token $m_g = 2 + g \in \{2..11\}$ followed by relational argument tokens $(12 + u, 18 + v)$ satisfying $(\sigma_g(u) + v) \bmod 6 = c$ under `10` pairwise-distinct frozen group bijections $\sigma_g$ (`0.0` marginal mutual information between either individual argument token and within-group class $c$).
     * **External Protected Panel $C_{\text{prot},41}$ (`41` classes $y \in \{60..100\}$):** Header motif token $0$ or $1$ followed by base-6 digit tokens $(12 + q_1, 18 + q_0)$ encoding $y - 60 \in \{0..40\}$.
   - Base anchor $W_0$ is trained single-threaded (`torch.set_num_threads(1)` save/restore, `torch.use_deterministic_algorithms(True, warn_only=True)`, explicit `torch.Generator(device="cpu")` for both weight initialization and mini-batch permutations) strictly on `D_base_train` (`14,544` rows, `0` hash intersection with `D_anchor_val` or any downstream P2 bank) and must pass a fail-closed **`>= 98.5%` (`>= 0.985`) held-out `101`-class accuracy gate** on dedicated disjoint `D_anchor_val` (`202` rows, `2/class`) and separately on `D_construct[:192]`.

### 1.2 Escrow Firewall & Explicit Taxonomic Separation of Comparisons

1. **Zero Sealed Escrow or Quarantine Violations:**
   - Fail-closed `assert_repo_allowed_in_stage2` blocks all `FORBIDDEN_SEALED_OR_SKIPPED_SUB1M_REPOS` (`gokuls/bert_uncased_L-12_H-128_A-2_massive`, `google/bert_uncased_L-12_H-128_A-2`, `gokuls/bert_uncased_L-12_H-128_A-2_emotion`, `facebook/convnextv2-pico-1k-224`, `matthieulel/convnextv2-pico-1k-224-galaxy10-decals-full-v2`, `apple/mobilevit-xx-small`, `roneneldan/TinyStories-8M`, `google/t5-efficient-tiny`) and Option-1 quarantined `anhleHGF/tiny-electra-sst2-distilled` / `bsu-slim/electra-tiny` (`0` downloads, `0` forwards, `0` sealed looks).
   - All `41` `5M_to_10M` entries in `real_hf_zoo_100k_10m_eligibility_sidecar_v1_1.json` are explicitly classified in `multiscale_b10_complexity_manifest_v1_1.json` (`5` pinned active `>= 60`-way roots, `7` sealed Stage-4 escrow exclusions, `1` Option-1 parent-load quarantine, `26` `< 60`-class roots lacking `10 x 6` active group support, and `2` undeclared non-Food101/non-MASSIVE label sets).
2. **Strict Separation of Comparison Axes:**
   - **Within-Task Cross-Scale (`1M–5M` vs `5M–10M` on Identical Tasks & Frozen Bank Digests):**
     * *Vision `Food-101` (`101`-way, 4 author-disjoint lineages):* `{Saeid 1.97M, rajkr 2.35M}` (`1M–5M`) vs `{Tr13 5.00M, gabrielganan 6.64M}` (`5M–10M`), providing matched-topology cross-scale pairs in both `V_hybrid_conv_vit` (`MobileViT-XS` vs `MobileViT-Small`) and `V_mbconv_mobilenet` at matched native width `d_act = 1280` (`MobileNetV2-1.0` vs `EfficientNet-B1`).
     * *Text `MASSIVE` (`60`-way, same-author `gokuls` descriptive series):* Fixed-width `H = d_act = 128` depth progression `L-4` (`4.79M`, `1M–5M`) $\to$ `L-6` (`5.19M`, `5M–10M`) $\to$ `L-8` (`5.58M`, `5M–10M`), plus joint depth/width contrast `L-2_H-256` (`9.61M`, `5M–10M`, `d_act = 256`), strictly reported as a same-author descriptive series and never bootstrapped as independent lineages.
   - **Cross-Domain Contrasts:** `<= 34,000` controlled sequence Transformer vs `1M–10M` Real-HF Vision/Text roots are analyzed as cross-domain mechanism contrasts and never pooled into a single cross-domain regression slope.
   - **Fixed-Root `d_sub in {8, 12, 16, 24, 32}` vs Confounded Native `d_act`:** Within-root subspace rank sweeps (`UNCONFOUNDED_FIXED_ROOT_DSUB_SWEEP`) are strictly separated from cross-architecture native width comparisons (`ARCHITECTURE_CONFOUNDED_NATIVE_WIDTH_CONTRAST`).

---

## 2. Shared Target Law, 4-Role Disjoint Bank Isolation, & Principle-7 Readouts

### 2.1 Shared `y_true`-Routed Convex Target Law & Frozen `D_qual` Gate Thresholds (`50` Functions Across `B in {1, 2, 4, 6, 8, 10}`)

1. **Frozen Subset / Target-Function / Seed Schedule (`build_p2_combination_rows`):**
   - `B = 1` (`train_cal_sparse_basis`): `10` active subsets $\times$ `2` signs = **`20` distinct target functions** (`seeds 20261201..20261220`).
   - `B in {2, 4, 6, 8}` (`dev_val_heldout_dense`): **`6` distinct subsets, `6` distinct target functions, `6` runs** per $B$ (`24` functions, `seeds 20261221..20261244`).
   - `B = 10` (`dev_val_heldout_dense_single_subset`): **`1` unique active subset $S = \{0..9\}$** $\times$ **`6` truncated order-12 Hadamard sign strings** (`B10_HADAMARD12_SIGN_STRINGS`, `max |dot|/10 = 0.2`, `seeds 20261281..20261286`), explicitly flagged as conditional on the single `10`-group subset.
2. **Ground-Truth-Routed Convex Distribution (`compute_ytrue_routed_convex_target_distribution`):**
   - For active group $g = \lfloor y_{\text{true}} / 6 \rfloor \in S$ ($y_{\text{true}} < 60$), target class $t = \pi_{g, s_g}(y_{\text{true}})$ applies pairwise swap (`offset ^ 1`) for $s_g = +1$ and cyclic shift (`(offset + 2) mod 6`) for $s_g = -1$, yielding $p^*(x) = 0.25\,p_0(x) + 0.75\,e_t$; off-slice and external protected examples ($y_{\text{true}} \in \{60..100\}$) retain $p^*(x) = p_0(x)$.
   - **Predeclared Changed vs Collision Accounting:** Examples with $t \ne \arg\max p_0(x)$ form the changed subset (guaranteeing target probability gain $0.75(1 - p_{0,t}(x)) \ge 0.375$, $\arg\max p^*(x) = t$, and **`0%` (`0.0`) unedited identity $W_0$ changed-case agreement**). Base-error collisions $t = \arg\max p_0(x)$ are recorded separately without substitute classes.
3. **Exact `D_qual` Gate Thresholds & `UNASSESSABLE` Rule:**
   - **Primary `D_qual` Gate (`passed_d_qual`):**
     * `min_per_active_behavior_agreement >= 0.70` across every required active group $g \in S$,
     * `min_per_active_behavior_tv_shift >= 0.25` across every required active group $g \in S$,
     * `off_slice_top1_retention >= 0.90` on off-slice + external protected rows,
     * `off_slice_tv_vs_root <= 0.06` on off-slice + external protected rows.
   - **Strict Secondary Diagnostic Gate (`passed_strict_prereg_80_92_d_qual`):** `min_per_active_behavior_agreement >= 0.80`, `min_per_active_behavior_tv_shift >= 0.25`, `off_slice_top1_retention >= 0.92`, and `off_slice_tv_vs_root <= 0.05`.
   - **`UNASSESSABLE` Rule:** If any required active group $g \in S$ has `0` on-slice or `0` changed-case examples in `D_qual`, the checkpoint is marked **`UNASSESSABLE_MISSING_REQUIRED_ACTIVE_GROUP`** (`passed_d_qual = false`, never dropped or passed). Both all-scheduled and `qualified_only` realized-$B$ curves are exported.

### 2.2 Strict 4-Role Disjoint Bank Isolation & Full Phase-A Tamper Coverage

- **Pairwise-Disjoint Stratified Banks (`0` Sealed Looks):**
  0. `D_anchor_val` (Scale 1 only: `202` rows, `2/class` across `0..100`, **`0` hash overlap with `D_base_train` or any of the 6 P2 banks**) — Scale-1 base anchor $W_0$ `>= 98.5%` separation gate only.
  1. `D_construct` (`1,200` rows: `10 x 84 + 360` on `101`-way; `1,200` balanced on `60`-way) — checkpoint construction (with internal stratified `82%/18%` split) and `d_sub` subspace basis only.
  2. `D_prot_fit` (`64` rows, **`0` `D_eval_dev` rows**) — protected nullspace SVD fitting (`r_prot = 8` on `D_prot_fit[:8]`) only.
  3. `P_enc` / `P_probe` (`320` rows, **`"label"` physically stripped**; fail-closed `RuntimeError` if `"label"` key is present) — unlabeled student signature and behavioral chart extraction only.
  4. `P_val` / `D_qual` (`192 = 10 x 15 + 42` covering **`41/41` external classes** on `101`-way; `192` balanced on `60`-way) — pre-codec qualification gate only.
  5. `D_eval_dev` (`384 = 10 x 30 + 84` covering **`41/41` external classes** on `101`-way; `384` balanced on `60`-way) — held-out Phase-B scoring only.
  6. `D_patch_parents` (`96` rows $\to$ `48` `50/50` conflict inputs: half-sequence clause concatenation on Scale 1, horizontal `112|112` image concatenation on Vision, `;`-joined utterance concatenation on Text) — Phase-B conflict composition scoring only.
- **Full Phase-A SHA-256 Tamper Coverage (`compute_fitted_multiscale_b10_packet_sha256`):** Phase A physically receives zero `D_eval_dev` or `D_patch_parents` tensors and hashes scalar metadata, every checkpoint's `(dw, db)` and `(passed_d_qual, passed_strict_prereg_80_92_d_qual, unassessable, d_qual_status)`, `theta_b1`, `vh_theta`, `(h_prb64, z0_prb64, p0_prb)`, `w_sig_to_coeff_by_pcnt`, `u_sub_by_dsub`, and `fitted_dsub_updates`. Phase B verifies `fitted_packet_sha256` equality both before and after evaluation, failing closed with `ValueError` on any mutation.

### 2.3 Unified Principle-7 Latent-Geometry Atlas Readouts (Across All 3 Scales)

1. **`d_z(95%)` Effective Latent Dimension, `max_b1_basis_rank = 20` Clamping Flag, & Fixed-Root `d_sub in (8, 12, 16, 24, 32)` Nullspace Ladder:**
   - Evaluated across **`d_z in {2, 4, 6, 8, 10, 12, 16, 20, 32}`** at **fixed crowded `P = 160`** vs **scaled `P = min(320, max(32, 32 * B))`**, explicitly flagging `d_z = 32` with `max_b1_basis_rank = 20` (`CLAMPED_AT_MAX_B1_BASIS_RANK_20` because the sparse `B = 1` basis spans `20` single-behavior checkpoints).
   - Within each frozen root (`d_act >= 40 > 32`), evaluates homogeneous bias-free (`db_sub = 0`, `0` unprojected `ck_ref["db"]` bias reuse) AlphaEdit nullspace updates across **`d_sub in (8, 12, 16, 24, 32)`** on **all `20` `B = 1` combinations and all `6` combinations per `B >= 2` (`n_combos_evaluated` recorded)**: `d_sub = 8 == r_prot = 8` serves as the Theorem `#74` zero-nullspace boundary control (`THEOREM_74_ZERO_NULLSPACE_BOUNDARY_CONTROL_DSUB_EQ_RPROT`, `||dw_sub_null||_F == 0.0`, `0.0` edit shift TV vs root), while `d_sub in {12, 16, 24, 32}` provide `4` positive-capacity rungs (`d_sub - r_prot in {4, 8, 16, 24}`).
2. **Parent-Centered Behavioral Principal Angles & Signed Cosines:**
   - In the `B = 1` whitened behavioral chart fit on unlabeled `P_probe[:160]`, reports **both** unsigned principal angles $\arccos(|\cos_{ij}|) \in [0^\circ, 90^\circ]$ **and** signed cosines $\cos_{ij} \in [-1, 1]$ / signed angles $\arccos(\cos_{ij}) \in [0^\circ, 180^\circ]$ across **distinct-group pairs (`180` pairs)**, **same-group opposite-sign pairs (`10` pairs)**, and an **isotropic Gaussian null (`190` pairs)**, each with `2,000`-resample `95%` bootstrap CIs.
3. **Explicit-FP64 Self- & Exact-Alias-Removed Behavioral `k`-NN Group/Subset Purity (`k in {1, 3, 5}`):**
   - Explicitly casts `dz_all`, `theta_all`, and `sigs_all` to `torch.float64`, removes self ($j = i$) and any exact weight or signature alias ($\ell_\infty \le 10^{-8}$), breaks cosine ties deterministically by ascending candidate index, and reports Jaccard purity, min-size-normalized overlap, signed-behavior cosine purity, and random-permutation chance baselines overall and per $B$.
4. **`50/50` Patch-Conflict Non-Additivity Residual TV vs Zero-Shot MUAT Composition:**
   - Evaluates **all `6` dense combinations per `B in {2, 4, 6, 8, 10}` (`30` dense checkpoints total)** on `48` `50/50` conflict inputs, comparing $\mathrm{TV}(p_{W_{S,s}}(x_{\text{conflict}}), p_{\text{logit-sum}}(x_{\text{conflict}}))$ against zero-shot unlabeled-probe MUAT compiled composition $\mathrm{TV}(p_{W_{S,s}}(x_{\text{conflict}}), p_{\text{MUAT}}(x_{\text{conflict}}))$.

---

## 3. `v1.1` Pre-GPU Audit Remediation Log (`gemini-4-neon` Audit `ap-6BHep5GWvR4hQ2wf8FL9XF` $\to$ `v1.1`)

All **4 Blocking Defects** and **5 Non-Blocking Observations** identified by the independent fresh-context `gemini-4-neon` audit of `v1.0` (`5ce6e6c30360d89508c5bce40aa72c3234a643fd`) are remediated in `v1.1` while preserving `v1.0` JSON artifacts byte-for-byte untouched:

1. **`[Blocking #1]` 100% Deterministic Scale-1 Base Anchor (`>= 0.985` on Disjoint `D_anchor_val`, Two-Run Bit-Identical Replay):**
   - `Scale1ControlledTransformer101` (`33,917 <= 34,000` unique params, `0` buffers) now initializes all parameter tensors from an isolated `torch.Generator(device="cpu")` with balanced token/positional embedding scale (`std = 0.20`) and explicit deterministic scaled dot-product attention (`matmul + softmax + matmul`).
   - `train_scale1_controlled_anchor_w0` saves/restores ambient thread count and deterministic-algorithm flags around `torch.set_num_threads(1)` and `torch.use_deterministic_algorithms(True, warn_only=True)`, uses an isolated CPU generator for mini-batch permutations, evaluates on a dedicated disjoint `D_anchor_val` split (`202` rows, `2/class`, hash-disjoint from `D_base_train` and all 6 P2 banks) plus `D_construct[:192]` with fail-closed threshold **`>= 0.985`**, and proves two-run from-scratch bit-identical replay (`anchor_acc_run1 == anchor_acc_run2 >= 0.985`, `w0_state_sha256_run1 == w0_state_sha256_run2`, `packet_sha_run1 == packet_sha_run2`) in `cpu-preflight`.
2. **`[Blocking #2]` Elimination of `B = 4, 6, 8, 10` `D_qual` Collapse via Logit-Transport Baseline Scoring on Stratified `D_construct` Inner-Val:**
   - `_construct_single_checkpoint_head_update` stratifies the `82%/18%` inner split of `D_construct[sub_idx]` across all 10 active groups + external protected classes (`0` `D_qual` and `0` `D_eval_dev` access), initializes `best_score` with closed-form logit-transport `(dw_perm, db_perm)` so `dw_perm` is never overwritten by an overfit candidate, removes high-lr `AdamW(lr=0.045)`, and evaluates convex-scaled $\gamma \cdot \Delta W_{\text{perm}}$, off-slice nullspace-projected and off-slice-gated (`h_on -> dw_perm @ h_on + db_perm`, `h_off -> 0`) logit-transport, and safe-floored zero-sum / shift-invariant log-space feature-norm-scaled (`lam_rel * mean_h_sq`) dual-Gram ridge candidates subject to conditional inner-val preservation guards when `dw_perm` passes inner-val `D_qual`. Verified in `cpu-preflight` on Scale-1 (`<= 34K`) and Phase-A-only Real-HF `Food-101` and `MASSIVE` constructors (`0` `D_eval_dev` queries).
3. **`[Blocking #3]` Complete Phase-A Packet SHA-256 Tamper Coverage:**
   - `compute_fitted_multiscale_b10_packet_sha256` hashes `theta_b1`, `u_sub_by_dsub`, `(h_prb64, z0_prb64, p0_prb)`, and every checkpoint's `(passed_d_qual, passed_strict_prereg_80_92_d_qual, unassessable, d_qual_status)` alongside `(dw, db)`, `vh_theta`, `w_sig_to_coeff_by_pcnt`, and `fitted_dsub_updates`. Unit tests mutate each of the 4 previously uncovered field families in-place and assert `score_multiscale_b10_phase_b` raises `ValueError`.
4. **`[Blocking #4]` Fixed-Root `d_sub in (8, 12, 16, 24, 32)` Nullspace Ladder Without Unprojected `ck_ref["db"]` Bias Reuse:**
   - Unprojected `ck_ref["db"]` injection is removed (`db_sub = 0` homogeneous nullspace updates inside `ker(H_prot @ U_sub)`), `d_sub = 8 == r_prot = 8` is explicitly labeled `THEOREM_74_ZERO_NULLSPACE_BOUNDARY_CONTROL_DSUB_EQ_RPROT` (asserting `||dw_sub_null||_F == 0.0` and `0.0` edit shift TV vs root), and `FIXED_ROOT_DSUB_GRID` is expanded to `(8, 12, 16, 24, 32)` providing `4` positive-capacity Theorem `#74` rungs (`d_sub - r_prot in {4, 8, 16, 24}`).
5. **`[Non-Blocking #1–#5]` Precision, Rank-Clamping Disclosure, Full-Combo Coverage, Vision/Text Pre-Eval Alignment, & Bounded L4 Sweep Readiness:**
   - Explicit `torch.float64` casting + `1e-8` boundary/tie unit test in `compute_self_alias_removed_behavioral_knn_purity`; explicit `max_b1_basis_rank = 20` (`CLAMPED_AT_MAX_B1_BASIS_RANK_20`) disclosure at `d_z = 32`; exact `D_qual` thresholds, all `6` combinations per `B >= 2` evaluated (`n_combos_evaluated` exported), and both unsigned principal angles and signed cosines reported; non-eval `P_probe[:2]` hook parity + `D_construct[:64]` alignment audited across all `8` Vision & Text Real-HF roots in `cpu-preflight` (`>= 0.50` strict 60-intent bijection on all `4` `MASSIVE` roots, and fail-closed finite non-constant alignment audit on all `4` `Food-101` roots classifying `OBSERVED_BROAD_OR_FULL_CLASS_SUPPORT`, `OBSERVED_LIMITED_CLASS_SUPPORT_ABOVE_CHANCE`, and `OBSERVED_NON_CONSTANT_SUB_CHANCE_ON_64SLICE_FLAGGED`; `0` `D_eval_dev` / `0` `sealed_test` queries); and AST-verified 2-worker L4 GPU mode (`timeout = 900s`, `$0.594167` reservation) + `harness.report_gen` programmatic renderer ready behind `--confirm-neon-lane-b-spec-v1-1-approved`.
