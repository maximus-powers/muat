# Zoo-1 `C1-R` (`~30K` Zero-Overlap Independent-Block Replication) — Final Confirmatory Report

- **Status:** **`C1-R CONFIRMATORY RECEIPT APPROVED · S1 NOT EARNED`** (Independently replayed and verified by [Astra Orchestrator](t3-thread://v2/9f46d515-5210-42b7-a795-983efe4076c0/bb08651c-9bb8-418f-ad60-2cb7aafe4153) at `ef6c8977fa658149a881038d1ba1d197d4be2a3b`, `2026-12-10T11:07:17Z`).
- **Immutable Confirmatory Receipt:** [zoo1_c1r_sealed_confirmatory_results.json](zoo1_c1r_sealed_confirmatory_results.json) (`30,710` bytes, SHA-256 `2ce6b4d49c22c2743418b4705d914ae24248469996b63f17a23d25717c5ccd1a`; `1` fresh evaluation, `61.908s`, `0` retries).
- **Frozen Pre-Open & Pre-Claim Pins:**
  - `freeze_commit_sha`: `2071be6eb20f482e39b4faceb1ada0f0052ebb69`
  - `manifest_sha256` ([zoo1_c1r_manifest.json](zoo1_c1r_manifest.json)): `702d87bcb4a45e04d3b397447ac33ae021909e2042f0f14523821361643ccc7d` (`360` slots: `8` `dev_val` + `16` `sealed_test` independent blocks, `0 / 108` row overlap across all `18` named `M6-02A` `C12` pools including the entire `12,288`-row `M6-02A` escrow reserve)
  - `reserve_sha256_verified`: `6368c91c11fe17842b33c360448ad1681a30b69f1fa306253cf7dc295244966e` (`32,768` untouched rows; `768` uniform distinct rows drawn once per `q_mod` bucket = `3,072` private audit rows)
  - `commitment_sha256`: `7e324bb8d8b81c39effd77aa10eb25b2cbd065e50ff8bbf92d0bb19da698ee62` · `ciphertext_file_sha256_verified`: `7e07d4a21965c0fe58eb7198785c65c5c54b83b8541e3158d7020a84d1b3e90c`
  - `sealed_240_checkpoints_json_sha256` ([zoo1_c1r_sealed_checkpoints_receipt.json](zoo1_c1r_sealed_checkpoints_receipt.json)): `b48fda02eec5ea5fd71a6f3d0c9c6a6320686b08746885e95fb830626150f929` (`239 / 240` [`99.58%`] qualified across `208` cold trainings; `1` failed teacher `c1r_sealed_test_c_tf_30k_blk04_axes_02` retained under intent-to-test; `32 / 32` paired `W+/W-` boundary source digests byte-identical)
  - `runner_script_sha256_verified`: `3a19742e2baa72832d16773c4b80793783d417b66f54bbc6c4de20d464540c13`
- **All-In Metered Modal Spend:** `$0.97226827` settled across `*c1r*` apps (`muat-zoo1-c1r-replication-runner` + `muat-zoo1-c1r-independent-review`) + `$0.0100` prior shared-review CPU buffer = **`$0.98226827 / $1.20` hard cap**.

---

## 1. One-Look Confirmatory Aggregates (`16` Independent `sealed_test` Blocks, `64` Source Episodes)

Cluster bootstrap (`10,000` draws, seed `20270333`) resamples whole `cluster_block_id` blocks (`16` independent `(world-packet × 512-draw × source-lineage)` blocks: `8` `c_mlp_30k` [`27,992` params] + `8` `c_tf_30k` [`39,128` params], with zero cross-block sharing of teachers, calibration packets, or multinomial draws).

| Arm | Role | Corner Target MAE (Mean / 1-Sided 95% UCB, Gate `<= 0.060`) | Corner Protected Drift (Mean / 1-Sided UCB, Gate `<= 0.040`) | Flip Target MAE (Mean / 1-Sided UCB, Gate `<= 0.060`) | Flip Protected Drift (Mean / 1-Sided UCB, Gate `<= 0.040`) | 3-Zone Sibling Own−Swapped (`24 / 32` Qualifying Pairs, `12 / 16` Blocks; 2-Sided 95% LCB `>= +0.15`) |
|---|---|---:|---:|---:|---:|---:|
| **`sampled512_conditional_simplex_pooled`** | **`PRIMARY`** | `0.065754` / **`0.085147` (`FAIL`)** | `0.017974` / **`0.025595` (`PASS`)** | `0.038402` / **`0.044995` (`PASS`)** | `0.010996` / **`0.012904` (`PASS`)** | Corner `+0.7599` (**LCB `+0.5734`**) · Flip `+0.7764` (**LCB `+0.5965`**) (`PASS`) |
| `exact_logit_conditional_simplex_pooled` | `EXACT_LOGIT_POOLED_CONTROL` | `0.027342` / **`0.032424`** | `0.017815` / **`0.025392`** | `0.023687` / **`0.026610`** | `0.010844` / **`0.012790`** | Corner `+0.7481` (**LCB `+0.5551`**) · Flip `+0.7676` (**LCB `+0.5805`**) |
| `unpooled_joint_1shot_sampled512` | `PRIOR_UNPOOLED_512_CONTROL` | `0.138853` / `0.149095` | `0.027726` / `0.035252` | `0.101616` / `0.106826` | `0.042813` / `0.049281` | Corner `+0.7225` (LCB `+0.5302`) · Flip `+0.7309` (LCB `+0.5408`) |
| `unpooled_joint_1shot_exact_logits` | `PRIOR_UNPOOLED_EXACT_CONTROL` | `0.081991` / `0.108458` | `0.035854` / `0.047517` | `0.057941` / `0.073111` | `0.033080` / `0.041483` | Corner `+0.5631` (LCB `+0.3866`) · Flip `+0.6079` (LCB `+0.4349`) |
| `degree2_tensor_poly_1shot` | `DEGREE2_POLY_CONTROL` | `0.097804` / `0.129589` | `0.041952` / `0.055723` | `0.069401` / `0.088085` | `0.039593` / `0.050561` | Corner `+0.5358` (LCB `+0.3511`) · Flip `+0.5913` (LCB `+0.4083`) |
| `axes_only` | `BOUNDARY_FLOOR_CONTROL` | `0.191461` / `0.208011` | `0.012268` / `0.018512` | `0.092920` / `0.097393` | `0.016917` / `0.019952` | Corner `+0.7402` (LCB `+0.5225`) · Flip `+0.7559` (LCB `+0.5446`) |
| `unedited_source_identity_control` | `NO_OP_IDENTITY_CONTROL` | `0.250509` / `0.269579` | `0.000000` / `0.000000` | `0.379446` / `0.379956` | `0.000000` / `0.000000` | Corner `+1.0000` (LCB `+1.0000`) · Flip `+1.0000` (LCB `+1.0000`) |
| `direct_192_source_preserving_merged_lora_r4` | `DIRECT_192_LORA_CONTROL` | `0.019840` / **`0.021264`** | `0.013833` / **`0.015860`** | `0.022410` / **`0.023908`** | `0.006767` / **`0.007496`** | Corner `+0.8286` (**LCB `+0.6786`**) · Flip `+0.8521` (**LCB `+0.7068`**) |
| `direct_192_source_preserving_adamw` | `DIRECT_192_ADAMW_CONTROL` | `0.023847` / `0.025173` | `0.051816` / `0.055726` | `0.024176` / `0.025181` | `0.014321` / `0.015360` | Corner `+0.7084` (LCB `+0.5426`) · Flip `+0.7179` (LCB `+0.5578`) |

### Exported Paired `TOST` Comparisons (`δ = 0.02`, All Operands Paired Against `sampled512_conditional_simplex_pooled` on Corner Target MAE)
- **`sampled512_conditional_simplex_pooled` vs. `axes_only`:** **`SUPERIOR`** (`+0.125708`, 95% CI `[+0.106563, +0.142596]`; note `axes_only` `0.191461` matches the `49/256 = 0.19140625` theoretical 4-corner floor within `0.000055`).
- **`sampled512_conditional_simplex_pooled` vs. `unpooled_joint_1shot_sampled512`:** **`SUPERIOR`** (`+0.073099`, 95% CI `[+0.042669, +0.097981]`).
- **`sampled512_conditional_simplex_pooled` vs. `degree2_tensor_poly_1shot`:** **`INCONCLUSIVE`** (`+0.032050`, 95% CI `[-0.000453, +0.066117]`).
- **`sampled512_conditional_simplex_pooled` vs. `exact_logit_conditional_simplex_pooled`:** **`INFERIOR`** (`-0.038412`, 95% CI `[-0.061292, -0.020353]`).

### Scope & Measurement Boundaries
1. **Sibling Support Denominators:** Across the `32` scheduled source twin pairs (`2` pairs × `16` blocks), **`24` pairs from `12 / 16` blocks** met the registered `>= 100` learned source-disagreement support floor (`median = 125.0`, `min_qualifying_disagreement_rows = 125`); the remaining `8` pairs across `4 / 16` blocks had `< 100` disagreement rows.
2. **Inferred Group Cardinality vs. Index Recovery:** Unhardcoded largest-gap thresholding (`tau`) selected an inferred group size of **`48`** across all episodes (`min = 48, median = 48.0, max = 48`), and pooled `512`-draw sign identification succeeded on **`32 / 32`** world packets. Because the aggregate receipt records only group cardinality (`48`) and not per-row membership indices, it does **not** establish exact row-index recovery.
3. **TOST Scope for Controls:** All four exported `TOST` records compare `sampled512_conditional_simplex_pooled` against a baseline. `exact_logit_conditional_simplex_pooled` and `direct_192_source_preserving_merged_lora_r4` meet all four absolute target/protection bounds and both 3-zone sibling preservation decisions, while their own separate `TOST` comparisons against `axes_only` were not emitted in the aggregate receipt.
4. **Unrestricted Plug-In Leverage vs. Known-Menu Bayes Error:** Under bilinear extrapolation from `(1/2, 1/2)` (`u_0 v_0 = 1/4`) to the 4 target corners (`mean u v = 49/64`), the average corner leverage factor is **`49/16 = 3.0625`** (`4.0` at `(1, 1)`). For a common `p = 9/16` and `512` iid draws, **`0.0535445`** is the **ideal unrestricted plug-in estimator's expected average 4-corner MAE** — it is **not** a minimax lower bound over all estimators, since a known two-world `±` menu has optimal `512`-draw sign error `0.00226854` and expected 4-corner MAE `0.0008684`.

---

## 2. Disposition & Registered `~30K` Adaptive Alternatives (`S1 NOT EARNED`)

- **Closed Branch (`OBS-017`):** Because `sampled512_conditional_simplex_pooled` missed `corner target UCB <= 0.060` (`0.085147 > 0.060`, `overall_c1r_pass_earns_s1 = false`) while `direct_192_source_preserving_merged_lora_r4` met all four absolute bounds and both sibling decisions, **the registered `512`-draw midpoint `(1/2, 1/2)` unrestricted plug-in route is retired for `M6-02B` scaling**, and **`S1–S6` training remains closed (`$0` spend) on this branch**. All `51/51` verified `0-sorry` Lean `4.16.0` declarations (`33` Core `M1–M5` + `9` Wave-1 + `9` Wave-2) and constructive `M6-01` / `M6-02A` results are retained.
- **Two Separately Preregistered `~30K` Alternatives Before Re-Opening Size Scaling (Neither Inherits `C1-R` Promotion):**
  1. **Local Checkpoints with Exact-Probability / Logit Access (First Choice):** Run a **separately preregistered `~30K` exact-probability editing benchmark on continuously varying, held-out interaction strengths** (beyond a discrete two-world sign menu), evaluated against **same-access simple regression and direct native editing controls**.
  2. **Sample-Only Access at Fixed `512` Draws (Interior Query-Location Design):** Run a **fresh `~30K` design comparing alternative interior query locations at the same `512` draws**, **counting the full setup cost of all calibration teachers**. For bilinear interaction extrapolation to the 4 target corners (`mean u v = 49/64`), the average corner noise-amplification coefficient drops `2.0x` from **`49/16 = 3.0625`** at `(1/2, 1/2)` to **`49/32 = 1.53125`** at `(2/3, 3/4)` (`u_0 v_0 = 1/2`), whereas testing or resolving a **mixed-cubic ambiguity** (`MixedCubicAdaptiveStressAndConditioningStmt`, `68/3` three-point amplification) requires purchasing **a second interior query location**.
