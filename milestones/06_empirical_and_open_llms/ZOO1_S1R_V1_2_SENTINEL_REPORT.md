# `M6-02B` (`S1-R v1.2`: `~34K`) Fresh 26-Model Margin-Aware Cold Teacher Pilot Report (`30/30` Slots, `26/26` Distinct Checkpoints Passed)

- **Pilot Disposition:** **`S1-R v1.2 FRESH TEACHER PILOT APPROVED AT 6c78b851 (`30/30` Scheduled Slots, `26/26` Fresh Distinct Checkpoints Verified by Independent CPU Replay ap-gf5QjyiH6SWMER6heYrZ1i Across `136,032` Sequence Forwards; Conditional `$4.50` + `$0.25` Co-Signed Contingency = `$4.75` S1-R Allowance Unlocked for `dev/cal` Continuation)`**
- **Preserved `v1.1` Baseline:** [zoo1_s1r_sentinel_receipt.json](zoo1_s1r_sentinel_receipt.json) (`adc43e6eb05e440ae505c3531d3e7152b2268b1b941dd1b081a8b2425ae96373`) and [zoo1_s1r_sentinel_saved_qc_companion.json](zoo1_s1r_sentinel_saved_qc_companion.json) (`a6467cdeecc2cb627101712b683551631a170b0ea5a1b9bc18f0bb1bac11a28c`) remain permanently untouched in `HOLD` (`OBS-024`, `[SCALE-REGIME-FAIL]`).
- **Cryptographic Provenance & Co-Signed Bindings (`fb82bedd6177d8dfbf14c6f886453f4076edc48a`):**
  - **Cold Pilot Modal Execution App (`2` Parallel L4 Workers):** `ap-bCKFKkJxGcQcN54HbyLNv5` (`810.6791s` summed L4 GPU, `31.179965s/model`)
  - **Immutable First Pilot Receipt:** [zoo1_s1r_v1_2_sentinel_receipt.json](zoo1_s1r_v1_2_sentinel_receipt.json) — SHA-256 **`869ad95e9207b0c706b9faafa66c25b25da7116eac13bb59ebe5c156363f90a1`**
  - **Hash-Bound 26-Checkpoint / 30-Slot Companion:** [zoo1_s1r_v1_2_sentinel_companion.json](zoo1_s1r_v1_2_sentinel_companion.json) — SHA-256 **`ab7c53de268d25636622b91388a819fe54adc8d7491f1c039d973e8b46d1a547`**
  - **`30`-Slot Checkpoint Aggregate SHA-256 (`muat-zoo1-s-c1e-dev:/s1r_checkpoints/`):** **`b8a775d56d1458936fd7cf0815b21d7724f21c476ba2671e73e4bda45ec00f95`** (`26` cold models + `4/4` byte-identical boundary source twins)
  - **Co-Signed Manifest, Scorer, & Cold-Pilot Driver Pins:** [zoo1_s1r_v1_2_manifest.json](zoo1_s1r_v1_2_manifest.json) (`2df9bf364059058616dae15b4460b1b09c8119bb884a6d189aa41d8915bad67e`), [s1r_v1_2_margin_qc.py](../../model_zoo/muat_lib/s1r_v1_2_margin_qc.py) (`ba9612a4e5d10310bb2917d140485759108cb6d91d81084e424b4e1679c22a74`), cold-pilot driver `58e40c473c71b6ec2360bdbb6a881090301ce004d2f812fcd2964b652fb2ce27` (hardened resume-validator driver `3f4b10513a70913756b69c523606cabd9bbfd789bbad57cd6236e41a070ec7e5`), and [zoo1_s1r_v1_2_sidecar_errata.json](zoo1_s1r_v1_2_sidecar_errata.json)

---

## 1. Per-Architecture `v1.2` Qualification Summary (`>= 13/15` Slots AND `>= 12/13` Unique Weights on Both Banks)

| Arch | Block ID | Slots | Unique | X_qc v1.2 Slots | X_qc v1.2 Unique | D_eval v1.2 Slots | D_eval v1.2 Unique | Gate Pass |
|---|---|---|---|---|---|---|---|---|
| `s1_tf_34k` | `S1R_dev_val_s1_tf_34k_blk01` | 15 | 13 | 15 | 13 | 15 | 13 | PASS |
| `s1_gru_35k` | `S1R_dev_val_s1_gru_35k_blk02` | 15 | 13 | 15 | 13 | 15 | 13 | PASS |

---

## 2. Complete `26`-Row Fresh Distinct Checkpoint Table (JSON-Bound to `zoo1_s1r_v1_2_sentinel_companion.json`)

| # | Arch | Representative Subject ID | Slots | u | v | lambda | pt SHA-12 | X_qc JS | D_eval JS | D_eval fact234 | D_eval D_sib | Near-Tie Regret (-1=N/A) | v1.2 Qual |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `s1_gru_35k` | `S1R_dev_val_s1_gru_35k_blk02_ax00` | 1 | 0.00 | 0.00 | 0.000000 | `3d775d409e40` | 0.000424 | 0.000491 | 1.000000 | 1.000000 | 0.003929 | PASS |
| 2 | `s1_gru_35k` | `S1R_dev_val_s1_gru_35k_blk02_ax01` | 1 | 0.25 | 0.00 | 0.000000 | `9af6b8191856` | 0.000192 | 0.000189 | 1.000000 | 1.000000 | 0.001897 | PASS |
| 3 | `s1_gru_35k` | `S1R_dev_val_s1_gru_35k_blk02_ax02` | 1 | 0.50 | 0.00 | 0.000000 | `37e733e65ec7` | 0.000204 | 0.000203 | 1.000000 | 1.000000 | 0.001920 | PASS |
| 4 | `s1_gru_35k` | `S1R_dev_val_s1_gru_35k_blk02_ax03` | 1 | 0.75 | 0.00 | 0.000000 | `2eb1b1f40979` | 0.001434 | 0.001226 | 1.000000 | 1.000000 | 0.004732 | PASS |
| 5 | `s1_gru_35k` | `S1R_dev_val_s1_gru_35k_blk02_ax04` | 1 | 1.00 | 0.00 | 0.000000 | `05e84dbae731` | 0.000179 | 0.000198 | 1.000000 | 1.000000 | 0.001094 | PASS |
| 6 | `s1_gru_35k` | `S1R_dev_val_s1_gru_35k_blk02_ax05` | 1 | 0.00 | 0.25 | 0.000000 | `f0591a8fc1b8` | 0.000048 | 0.000046 | 1.000000 | 1.000000 | -1.000000 | PASS |
| 7 | `s1_gru_35k` | `S1R_dev_val_s1_gru_35k_blk02_ax06` | 1 | 0.00 | 0.50 | 0.000000 | `522c4c09ccfb` | 0.000037 | 0.000038 | 1.000000 | 1.000000 | -1.000000 | PASS |
| 8 | `s1_gru_35k` | `S1R_dev_val_s1_gru_35k_blk02_ax07` | 1 | 0.00 | 0.75 | 0.000000 | `91ef894b17ec` | 0.000086 | 0.000100 | 1.000000 | 1.000000 | -1.000000 | PASS |
| 9 | `s1_gru_35k` | `S1R_dev_val_s1_gru_35k_blk02_ax08` | 1 | 0.00 | 1.00 | 0.000000 | `2cf69952d696` | 0.000058 | 0.000058 | 1.000000 | 1.000000 | -1.000000 | PASS |
| 10 | `s1_gru_35k` | `S1R_dev_val_s1_gru_35k_blk02_os05_high` | 1 | 0.50 | 0.50 | 0.997301 | `e9521379cbe5` | 0.000097 | 0.000099 | 1.000000 | 1.000000 | -1.000000 | PASS |
| 11 | `s1_gru_35k` | `S1R_dev_val_s1_gru_35k_blk02_os05_low` | 1 | 0.50 | 0.50 | 0.964259 | `19c11cc98aba` | 0.000366 | 0.000277 | 1.000000 | 1.000000 | -1.000000 | PASS |
| 12 | `s1_gru_35k` | `S1R_dev_val_s1_gru_35k_blk02_src_low_s0` | 2 | 0.75 | 0.00 | 0.964259 | `9d60d5d9ae91` | 0.000573 | 0.000633 | 1.000000 | 1.000000 | 0.005089 | PASS |
| 13 | `s1_gru_35k` | `S1R_dev_val_s1_gru_35k_blk02_src_low_s1` | 2 | 0.75 | 0.00 | 0.964259 | `c875e829e47d` | 0.000867 | 0.001288 | 1.000000 | 1.000000 | 0.006228 | PASS |
| 14 | `s1_tf_34k` | `S1R_dev_val_s1_tf_34k_blk01_ax00` | 1 | 0.00 | 0.00 | 0.000000 | `ec704ad2c599` | 0.000198 | 0.000182 | 1.000000 | 1.000000 | 0.000469 | PASS |
| 15 | `s1_tf_34k` | `S1R_dev_val_s1_tf_34k_blk01_ax01` | 1 | 0.25 | 0.00 | 0.000000 | `589a1728bde6` | 0.000171 | 0.000185 | 1.000000 | 1.000000 | 0.001071 | PASS |
| 16 | `s1_tf_34k` | `S1R_dev_val_s1_tf_34k_blk01_ax02` | 1 | 0.50 | 0.00 | 0.000000 | `504268cf1095` | 0.000378 | 0.000418 | 1.000000 | 1.000000 | 0.005469 | PASS |
| 17 | `s1_tf_34k` | `S1R_dev_val_s1_tf_34k_blk01_ax03` | 1 | 0.75 | 0.00 | 0.000000 | `d17837203954` | 0.000201 | 0.000237 | 1.000000 | 1.000000 | 0.001339 | PASS |
| 18 | `s1_tf_34k` | `S1R_dev_val_s1_tf_34k_blk01_ax04` | 1 | 1.00 | 0.00 | 0.000000 | `01cabad9e742` | 0.000512 | 0.000514 | 1.000000 | 1.000000 | 0.004174 | PASS |
| 19 | `s1_tf_34k` | `S1R_dev_val_s1_tf_34k_blk01_ax05` | 1 | 0.00 | 0.25 | 0.000000 | `2f27148cdc4f` | 0.001455 | 0.001457 | 1.000000 | 1.000000 | -1.000000 | PASS |
| 20 | `s1_tf_34k` | `S1R_dev_val_s1_tf_34k_blk01_ax06` | 1 | 0.00 | 0.50 | 0.000000 | `5426c680b785` | 0.000385 | 0.000389 | 1.000000 | 1.000000 | -1.000000 | PASS |
| 21 | `s1_tf_34k` | `S1R_dev_val_s1_tf_34k_blk01_ax07` | 1 | 0.00 | 0.75 | 0.000000 | `87974eb0fbbc` | 0.000192 | 0.000198 | 1.000000 | 1.000000 | -1.000000 | PASS |
| 22 | `s1_tf_34k` | `S1R_dev_val_s1_tf_34k_blk01_ax08` | 1 | 0.00 | 1.00 | 0.000000 | `2aedae966c20` | 0.000138 | 0.000152 | 1.000000 | 1.000000 | -1.000000 | PASS |
| 23 | `s1_tf_34k` | `S1R_dev_val_s1_tf_34k_blk01_os05_high` | 1 | 0.50 | 0.50 | -0.749661 | `2554ed8c0c9c` | 0.000275 | 0.000290 | 1.000000 | 1.000000 | -1.000000 | PASS |
| 24 | `s1_tf_34k` | `S1R_dev_val_s1_tf_34k_blk01_os05_low` | 1 | 0.50 | 0.50 | -0.713667 | `ff46bbcfcbbc` | 0.000063 | 0.000075 | 1.000000 | 1.000000 | -1.000000 | PASS |
| 25 | `s1_tf_34k` | `S1R_dev_val_s1_tf_34k_blk01_src_low_s0` | 2 | 0.75 | 0.00 | -0.713667 | `b30801491fc5` | 0.000130 | 0.000142 | 1.000000 | 1.000000 | 0.000982 | PASS |
| 26 | `s1_tf_34k` | `S1R_dev_val_s1_tf_34k_blk01_src_low_s1` | 2 | 0.75 | 0.00 | -0.713667 | `a826e50880d8` | 0.000292 | 0.000324 | 1.000000 | 1.000000 | 0.003371 | PASS |

---

## 3. Four Byte-Identical Boundary Source Twin Mappings (`4 / 4` Verified at `(u=0.75, v=0.00)`)

| Block ID | Low Slot ID | High Slot ID | u | v | sib | Exact Matching .pt SHA-256 | Byte-Identical |
|---|---|---|---|---|---|---|---|
| `S1R_dev_val_s1_gru_35k_blk02` | `S1R_dev_val_s1_gru_35k_blk02_src_low_s0` | `S1R_dev_val_s1_gru_35k_blk02_src_high_s0` | 0.75 | 0.00 | 2 | `9d60d5d9ae9141245735c854ae21f7a13aad37fb284fcaa6c06c68f08398c080` | PASS |
| `S1R_dev_val_s1_gru_35k_blk02` | `S1R_dev_val_s1_gru_35k_blk02_src_low_s1` | `S1R_dev_val_s1_gru_35k_blk02_src_high_s1` | 0.75 | 0.00 | 3 | `c875e829e47db192c74cb235d2cad0d39d72803df1a449e5da8008e29f712f18` | PASS |
| `S1R_dev_val_s1_tf_34k_blk01` | `S1R_dev_val_s1_tf_34k_blk01_src_low_s0` | `S1R_dev_val_s1_tf_34k_blk01_src_high_s0` | 0.75 | 0.00 | 2 | `b30801491fc59a90e7b031a36496b9cfc6aa4fa7423062f9e211f54b033fb075` | PASS |
| `S1R_dev_val_s1_tf_34k_blk01` | `S1R_dev_val_s1_tf_34k_blk01_src_low_s1` | `S1R_dev_val_s1_tf_34k_blk01_src_high_s1` | 0.75 | 0.00 | 3 | `a826e50880d89b5dd5c94246317d98aa817e48689119572f3cfbf0e2de107d00` | PASS |

---

## 4. Descriptive Interior Joint-Row Ask-Mass Diagnostic (`D_joint` `p_Ask` vs. True `lambda` & `lambda = 0` Counterfactual)

Separate from the frozen `v1.2` ordinary/sibling teacher gate (which synthetic `lambda = 0` target laws can pass because `D_joint` is `25%` of prompts and `|0.0625 * lambda| <= 0.0625` at `(0.50, 0.50)`), the table below reports measured `p_Ask = q_0 + q_1` on `D_joint` rows across all `4` fresh `v1.2` interiors (`gru_blk02`, `tf_blk01`) and all `4` cached `v1.1` `blk00` interiors (`0` retraining, read-only `muat-zoo1-s-c1e-dev`). All `4` within-block `(high - low)` interior pair directions agree with target `lambda` on the `768` `D_eval_dev_384` joint rows, whereas fresh `TF blk01` reverses on the `32`-row `diag32` subsample (`+0.000253` observed vs. `-0.002250` target; strictly descriptive, with no editor or next-rung implication):

| Pilot | Subject ID | True lambda | Target pAsk(lam) | Target pAsk(0) | D_eval Joint pAsk | diag32 Joint pAsk | Abs Err vs lam | Abs Err vs 0 | Implied lam_hat |
|---|---|---|---|---|---|---|---|---|---|
| `v1.1_blk00_cached` | `S1R_dev_val_s1_gru_35k_blk00_os05_high` | 0.967068 | 0.560442 | 0.500000 | 0.561679 | 0.561341 | 0.001237 | 0.061679 | 0.986859 |
| `v1.1_blk00_cached` | `S1R_dev_val_s1_gru_35k_blk00_os05_low` | 0.737967 | 0.546123 | 0.500000 | 0.545893 | 0.549068 | 0.000230 | 0.045893 | 0.734288 |
| `v1.2_fresh_pilot` | `S1R_dev_val_s1_gru_35k_blk02_os05_high` | 0.997301 | 0.562331 | 0.500000 | 0.562354 | 0.565110 | 0.000023 | 0.062354 | 0.997667 |
| `v1.2_fresh_pilot` | `S1R_dev_val_s1_gru_35k_blk02_os05_low` | 0.964259 | 0.560266 | 0.500000 | 0.560124 | 0.560852 | 0.000142 | 0.060124 | 0.961987 |
| `v1.1_blk00_cached` | `S1R_dev_val_s1_tf_34k_blk00_os05_high` | 0.933744 | 0.558359 | 0.500000 | 0.557595 | 0.557896 | 0.000764 | 0.057595 | 0.921517 |
| `v1.1_blk00_cached` | `S1R_dev_val_s1_tf_34k_blk00_os05_low` | 0.706890 | 0.544181 | 0.500000 | 0.545779 | 0.543765 | 0.001599 | 0.045779 | 0.732468 |
| `v1.2_fresh_pilot` | `S1R_dev_val_s1_tf_34k_blk01_os05_high` | -0.749661 | 0.453146 | 0.500000 | 0.453616 | 0.455898 | 0.000470 | 0.046384 | -0.742146 |
| `v1.2_fresh_pilot` | `S1R_dev_val_s1_tf_34k_blk01_os05_low` | -0.713667 | 0.455396 | 0.500000 | 0.455060 | 0.455645 | 0.000336 | 0.044940 | -0.719038 |

---

## 5. Sidecar Errata, Resume-Validator Hardening, & Billing Accounting

1. **Public Reserve Row Count & Normalized Fact-Blind Control ([zoo1_s1r_v1_2_sidecar_errata.json](zoo1_s1r_v1_2_sidecar_errata.json)):**
   - `S1-R`'s disjoint public withheld reserve (`8091dbe6...`) comprises **`768` canonical payload families `x 8 = 6,144` rows** (from which `384` intact 8-row families = `3,072` rows are drawn at evaluation; `1,536` was archived `S1`'s pre-split count).
   - Equalizing ordinary-row factual `{2, 3, 4}` mass `0.48` to **`0.16` each** (`0.50` hedge + `3 x 0.16` facts + `4 x 0.005` others = **`1.000000` exact row mass**) yields the identical failing outcome (`qualified_v1_2 = false` on both `X_qc_540` and `D_eval_dev_384`).
2. **Resume-Cache Validator (`9` Total Scenarios Verified = `8` Rejected Adversarial Cases + `1` Accepted Valid Receipt) & Cross-Device Precision Notes:**
   - `_validate_v1_2_sentinel_receipt_for_resume` replays the hash-bound companion (`ab7c53de...`), recomputes all 5 numeric `v1.2` predicates per checkpoint, enforces `0 <= slots <= 15` and `0 <= unique <= 13` (`>= 13/15` and `>= 12/13`), and checks `pilot_within_current_2p50_s1r_subcap == true`, `post_cosign_4p50_cost_projection_passed == true`, and numeric `$2.50 / $4.50 / $50.00` bounds (accepting the `1` real pilot receipt/companion while rejecting all `8` adversarial tampering/fabrication cases).
   - Minimum ordinary three-way `{2, 3, 4}` factual accuracy on `X_qc_540` across the `26` fresh checkpoints is **`953/958 = 99.4781%`** (`S1R_dev_val_s1_gru_35k_blk02_ax03`, with `3` distinct GRUs slightly below `100%` on `X_qc_540`), while **all `26/26` achieve `100.00%` (`1,344/1,344`) on `D_eval_dev_384`**. Maximum ordinary near-tie decision regret on `D_eval_dev_384` is `0.006228` on L4 vs. `0.006250` on CPU (`<= 0.010` threshold on both).
3. **Post-Pilot Billing & Contingency Summary (`zoo1_s1r_billing_ledger.json` & `shared_project_billing_registry.json`):**
   - At pilot publication (`ap-CPrRMu5uVo2xBJubrxK17m`), `S1-R` effective spend was `$1.669654 <= $2.50` (projected remaining `18` blocks + eval `$2.744452`, total `$4.414106 <= $4.50`); after Astra's independent replay apps `ap-gf5QjyiH6SWMER6heYrZ1i` and `ap-4DgOqxlLzwFmWNLSuqX1f8` posted, `S1-R` reconciles to **`$1.912814`** (`$1.912814 + $2.744452 = $4.657266 <= $4.75` under the `$4.50 + $0.25` co-signed `S1-R` sub-cap, and `$18.767883 <= $50.00` all-time project spend including `muat-related-works-library-builder`).
