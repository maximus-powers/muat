# Flagship 1 Stage-1B (`v1.10`) Scientific Limitations, Claim Corrections, & Execution Provenance

> **IMPORTANT — Mandatory Scientific Interpretation & Claim Corrections (Read Alongside `FLAGSHIP1_STAGE1_REPORT.md`):**
> The three assembled numerical artifacts in this directory (`FLAGSHIP1_STAGE1_REPORT.md`, `flagship1_stage1_results_v1_10.json`, and `muat_hf_atlas.json`) are preserved byte-for-byte from `ap-AZ39LPlmfIlkvEnWUVc4FU` (`543 / 543` report cells independently reproduced and `8,064` coding verdicts matched to saved judge receipts). All interpretation of those tables is governed by the four scientific scope and claim corrections in **Section 1** below.

- **Canonical Run Directory:** `milestones/06_empirical_and_open_llms/stage1b_runs/stage1b_v1_10_f168eb80_20261212T1719Z`
- **Pinned `v1.10` Dispatch Manifest SHA-256:** `f168eb80d3a820d1d50c98d65d964c249f61c11335ae86e3ced6453b101228c7`
- **Pinned `v1.10` CPU Preflight Receipt SHA-256:** `d0c9dc486777a6d209575e97d8a04cb51cdb9db66e96ceabfcbec00472f84b4c`
- **Sealed Pre-Eval Freeze SHA-256:** `6c35c145b455a63517dd3e7f62f0216d83aac21806b012cb23fd42a6f3704718`
- **Live Fit-Bank SHA-256:** `96b8bc540e943fecbd85a7141b853166b392386eded2b520d63137bc1e8398ef`
- **Selected Weights & Frozen Readouts SHA-256:** `e4bdb5db814ecf8455744e559d31b148daf1aaa03f292c77e91d11037610112c`
- **Pinned One-Way Quarantine Exclusion Index SHA-256 (Exact 64-Hex):** `e6a1cb9fb9bd2447edb69dbda442edc76f482ccdcb1f6eb39f4500c34022806d`

---

## 1. Scientific Limitations & Claim Corrections

### 1.1 Vision Panel Is a Sampling Diagnostic Only (Generalization / Advantage Claim Withdrawn)
- Because the Stage-1B dataset builder uses a sequential prefix sampler paired with a strictly training-derived readout vocabulary (`train_y`), the 3-domain Vision panel in Section 6 of `FLAGSHIP1_STAGE1_REPORT.md` functions **only as a pipeline sampling diagnostic and NOT as evidence of multi-domain vision generalization or a `Hyper-TANGENT` advantage** (any Vision generalization or advantage claim is explicitly withdrawn):
  1. **EuroSAT (`V2 Aerial Texture`):** Only `1` class label appears across `128 / 128` fit rows and `256 / 256` evaluation rows, so all `14` evaluated arms trivially score `256 / 256` (`1.0000`).
  2. **Oxford-Flowers (`V1 Fine-Grained`):** Only `4` class labels appear in `train_y` and `219 / 256` evaluation rows fall outside that training vocabulary, so all `7` Regime-A composition rows saturate the exact `37 / 256` (`0.1445`) attainable ceiling.
  3. **CIFAR-100 (`V3 Clean` & `15 Generated Corruptions`):** `75` class labels appear in `train_y`, leaving `53 / 256` evaluation rows outside the fitted readout vocabulary. The entire `+0.000521` pooled 3-domain composite difference between `Hyper-TANGENT Joint Multi-Modal` (`0.5080`) and unedited `Origin` (`0.5075`) comes from `+2` clean CIFAR-100 images (`0.4414` vs `0.4336`), whereas the mean across the **15 generated corruptions** (programmatically generated image transformations rather than external CIFAR-100-C files) is lower than `Origin` (`0.3174` vs `0.3221`).

### 1.2 Regime A (`Ablation 1` Objective, Null Paired CIs vs `Origin`, `1.5B`-Only Merge Scope, & Non-Causal Angle Interpretation)
- **`Ablation 1` Objective:** `Ablation 1` in `hyper_tangent_flagship1.py` (lines `13688–13711`) trains with **raw-factor MSE only and no KL term** (not MSE + KL).
- **No Improvement Over Unedited `Origin`:**
  - The paired hierarchical bootstrap difference for `Ablation 1` vs unedited `Origin` is **`+0.011719` (`95% CI [-0.001953, +0.027344]`) at `1.5B`** (`0.2435` vs `0.2318`) and **`+0.008464` (`95% CI [-0.008464, +0.026042]`) at `0.5B`** (`0.1172` vs `0.1087`). Both 95% confidence intervals span zero; neither establishes a statistically significant improvement over unedited `Origin`.
  - The primary **`Hyper-TANGENT BF16 Standalone` decoder loses to unedited `Origin` at both model sizes** (`0.1361` vs `0.2318` at `1.5B`; `0.0176` vs `0.1087` at `0.5B`).
- **Merge Comparator Scope (`1.5B` Only):** The four linear parameter-merging comparators (`Task Arithmetic = 0.0098`, `TIES-Merging = 0.0098`, `DARE-TIES = 0.0078`, `Naive Factor Averaging = 0.0098`) are evaluated **only on the `1.5B` `Qwen2.5-1.5B-Instruct` quartet** (where `1.5B` `Hyper-TANGENT` variants score `0.1348–0.1497`); the `0.5B` panel evaluates `Origin`, `Coder Specialist`, `Hyper-TANGENT`, and `Ablations 1–3` without separate linear merge arms.
- **Descriptive Scope of Section 3 Angles & Ablation Gaps:** Section 3 principal and signed angles measure **10-D behavioral `z`-space shifts** across checkpoints, not weight-space parameter vectors. No causal claim is made that those 10-D behavioral angles explain parameter-space merge failure or that M2 factor attenuation causally explains the `Hyper-TANGENT` vs `Ablation 1` gap.

### 1.3 Spectrum Rank (`193 × 256` vs `193 × 10`), QR Subpacket Transfer Limits, & Lineage vs Family-LOFO Partitioning
- **Two Distinct Matrices & Ranks:** `d_z(95%) = 33` (`B_eff = 32.7903`) is the 95% energy rank of the **centered `193 × 256` raw probe-response matrix**, whereas the **projected `193 × 10` `MUAT-Atlas z` matrix has 95% energy rank `3`**.
- **QR Subpacket Leverage vs Real-Model Transfer:** Column-pivoted QR improves design `logdet(G)` and condition number $\kappa_2$ over uniform random probe selection at all four budgets `P_sub in {16, 32, 64, 128}` and edges random on real-model subpacket transfer at `P_sub = 16` (`R^2 = +0.2955` vs `+0.2210`), **but loses to random on real-model transfer at `P_sub = 32` (`-0.0939` vs `+0.1199`) and `P_sub = 64` (`-1.3167` vs `-0.4813`), and both QR and random yield negative transfer `R^2` at `P_sub = 128` (`-7.5003` vs `-8.6530`)**.
- **Lineage Folds vs Family-Label LOFO:** The "`0` cross-fold parent->child edges" invariant applies specifically to the **`67`-component Union-Find lineage folds used for QR subpacket transfer**. By contrast, **Section 1 Leave-One-Family-Out (`LOFO`) partitions by declared `family` label and splits a `Qwen2.5` -> `DeepSeek-R1-Distill-Qwen` parent-child lineage across family labels**.
- **Section 1 LOFO Comparator Ordering:** In family-label LOFO, `MUAT-Atlas z (10-D)` (`MAE = 0.1095`, `R^2 = -1.1130`) **loses to training-fold mean (`MAE = 0.0776`, `R^2 = -0.0748`) and `log10(N_params)` scale-only (`MAE = 0.0783`, `R^2 = -0.0942`)**, while achieving lower error than `ProbeX Spectral SVD (16-D)` (`MAE = 0.1768`, `R^2 = -6.4002`), `DSProbe Neuron Moments (16-D)` (`MAE = 0.3608`, `R^2 = -49.7304`), and the `ProbeX + DSProbe Combined (32-D)` comparator (`MAE = 0.6524`, `R^2 = -140.3722`).

### 1.4 Exact Quarantine Exclusion Index (`e6a1cb9f...806d`), 8-Gram Coding Trigger, & Judge #1 Re-Execution
- **Exact One-Way Exclusion SHA-256:** The full SHA-256 of `quarantine_fingerprints_only.json` is **`e6a1cb9fb9bd2447edb69dbda442edc76f482ccdcb1f6eb39f4500c34022806d`**.
- **Exact Quarantine Trigger:** In the quarantined prior attempt (`ap-IteSNFeIIYQizkRDCf615L`), `TextContaminationFirewall` triggered on **8-gram matches in coding training indices `4` and `6`, with `0` exact prompt matches** (removing the earlier erroneous GSM8K/ARC attribution). The rebuilt replacement fit bank (`fit_bank_sha256 = 96b8bc540e943fecbd85a7141b853166b392386eded2b520d63137bc1e8398ef`) passed all **`192 / 192`** fit-bank text prompts across four axes (`32` train + `16` validation per axis) cleanly (`0` exact and `0` 8-gram overlaps).
- **Judge #1 Re-Execution:** During `ap-AZ39LPlmfIlkvEnWUVc4FU`, **Judge #1 (`Shard 4`, `2,880` coding jobs) was re-executed from scratch on the exact same frozen `shard4_eval.json` inputs** because its earlier in-memory return during `ap-sUaM064XyMUFG2IhggN6Tf` was unpersisted when Judge #2 aborted at container input setup.

---

## 2. Assembled Output Artifacts & Verbatim SHA-256 Digests

| Artifact | Relative Path | Bytes | SHA-256 |
|---|---|---|---|
| Stage-1B Empirical Report (`543` cells verified) | `milestones/06_empirical_and_open_llms/stage1b_runs/stage1b_v1_10_f168eb80_20261212T1719Z/FLAGSHIP1_STAGE1_REPORT.md` | `14,377` | `4eda75e3c5a1295334651eb59caa2757068f1ba8abffe0e6335b30420cd6000e` |
| Stage-1B Results Bundle | `milestones/06_empirical_and_open_llms/stage1b_runs/stage1b_v1_10_f168eb80_20261212T1719Z/flagship1_stage1_results_v1_10.json` | `33,686,014` | `7a673568be246336ebf21a4c8729c95020c2f2b418766892bd5ded4c40eeb695` |
| MUAT Hugging Face Behavioral Atlas (`238` nodes: `193` measured Stage-1 + `45` Stage-2 metadata slots) | `milestones/06_empirical_and_open_llms/stage1b_runs/stage1b_v1_10_f168eb80_20261212T1719Z/muat_hf_atlas.json` | `28,149,244` | `b617cd12877f6248917971890c15fd00a272941e4c8b326476d38126cc102b81` |

Both isolated CPU code judge receipts are persisted on private Modal Volume `muat-flagship1-hyper-decoder` at `stage1b_runs/stage1b_v1_10_f168eb80_20261212T1719Z/judge_1.json` and `stage1b_runs/stage1b_v1_10_f168eb80_20261212T1719Z/judge_2.json` (`0` public Hugging Face uploads).

---

## 3. Full Stage-1B Execution Chain & Post-Freeze Single-Look Integrity

1. **Prior Quarantined Attempt (`ap-IteSNFeIIYQizkRDCf615L`):**
   - `TextContaminationFirewall` aborted at Wave-3 startup on `8`-gram matches in coding training indices `4` and `6` (`0` exact prompt matches) before any held-out model forward pass or score was computed (`0` held-out scores).
   - The entire prior directory (`fit_splits.pt`, trained weights, and selected `z*`) was quarantined; only the pinned one-way SHA-256 exclusion digest index (`e6a1cb9fb9bd2447edb69dbda442edc76f482ccdcb1f6eb39f4500c34022806d`, containing hashes only and zero prompt/answer strings) was carried forward to rebuild disjoint `fit_splits.pt` (`96b8bc54...`, `192 / 192` fit-bank text prompts across four axes [`32` train + `16` validation per axis] clean) from scratch.
2. **Primary Fit, Freeze, & Wave-3 Pass-1 Run (`ap-PExCR89JcqPQyfpuWnjn13`, Commit `a6c79e2d7d0e5c148545891be428ffcbe1faa216`):**
   - Completed Wave 1 (`Shards 0, 1, 2`) and Wave 2 (`Shard 3`) cleanly from scratch (`193 / 199` Stage-1 nodes sensed, `0` mandatory failures), sealing `pre_eval_freeze_manifest.json` (`6c35c145...`) at `2026-12-12 18:24:56 UTC` with `held_out_eval_items_scored_at_freeze_time = 0`.
   - Wave 3 (`Shards 4, 5, 6`) verified `TextContaminationFirewall` (`txt_overlaps = 0, vis_overlaps = 0, p_enc_overlaps = 0`), committed `eval_only/eval_splits.pt`, and persisted `48 / 56` (`85.7%`) 6-digest-bound arm receipts (`14 / 14` Vision arms in `eval_results/` and `34 / 42` LLM 640-prompt arms in `eval_candidates/`) before hitting the `2400s` worker timeout at `19:05:06 UTC`. Partial interrupted generation times on the `3` uncached boundary arms at timeout are unknown and labeled `unknown_interrupted_at_2400s_timeout` in Section 7 of `FLAGSHIP1_STAGE1_REPORT.md`. Wave-1/Wave-2 durations reflect logged stdout for Shard 2 (`3292.2s`) and Volume mtime deltas (`2319.0s`, `402.0s`, `666.0s`) for Shards 0, 1, and 3, with unlogged pre-timeout memory marked `unknown_pre_timeout_ap-PExCR89JcqPQyfpuWnjn13`.
3. **Wave-3 Post-Freeze Continuation Pass 2 (`ap-sUaM064XyMUFG2IhggN6Tf`, Commit `3ebf9872cf355dc342165117a636ce9886d7f67e`):**
   - Executed with `--wave3-post-freeze-only` (`0` Wave-1 or Wave-2 dispatches; `pre_eval_freeze_manifest.json` verified immutable).
   - Verified all `48` persisted receipts via 6-digest checks, completed the remaining `8` deterministic (`do_sample=False`) LLM arms (`443.1959s` on Shard 4, `1377.3500s` on Shard 5, `917.3913s` on Shard 6) to reach `56 / 56` (`14 / 14` Vision + `42 / 42` LLM), and committed `shard4_eval.json`, `shard5_eval.json`, and `shard6_eval.json`.
   - Passed `validate_wave3_cross_shard_pairing_and_roster`, completed Judge #1 (`Shard 4`, `2,880` coding jobs) in memory without persisting `judge_1.json`, and stopped before Judge #2 executed Python code when Modal's `> 2 MiB` input serializer attempted external CloudFront `blob_download` under `block_network=True`.
4. **CPU-Only Isolated Judges & Report Assembly (`ap-AZ39LPlmfIlkvEnWUVc4FU`, Commit `d58b291bcf1ef45cc194962355d79bbb435b8df9`):**
   - Executed with `--wave3-judges-only` (`0` GPUs; read-only verification of `6c35c145...` freeze, `14 + 42` receipts, `0` prior `judge_{1,2}.json`, and all `shard{4,5,6}_eval.json` arm digests).
   - Re-executed Judge #1 from scratch on the same frozen `shard4_eval.json` inputs (`2,880` coding jobs, `196.6776s`, as its earlier `ap-sUaM064XyMUFG2IhggN6Tf` return was unpersisted) and executed Judge #2 (`5,184` coding jobs + 1,000-draw hierarchical `0.25 x 4` paired bootstrap + LOFO + Atlas and `543`-cell verified report assembly, `440.4339s`) via LZMA/Queue pure-gRPC input and 64 KiB streaming output under `gpu=None, block_network=True, secrets=[], volumes={}`.
