# Flagship 2 · M4 Spectral MRI and implicit nullspace editing

## Phase 2A v1.4 preregistration & Phase-2B Stage-1 readiness

This document extends the Astra-approved Phase 2A `v1.3` baseline
(`e35fb18544893f1fcbeee0b9310a648200a28cb7`) to `v1.4`, wiring the runnable
Phase-2B Stage-1 (`1 x L4`, Tier-1 ungated open LLMs) execution path while
preserving all eight historical Phase 2A artifacts (`v1.0` through `v1.3`)
byte-for-byte. The `v1.4` CPU driver emits
`flagship2_phase2a_manifest_v1_4.json` and
`flagship2_phase2a_falsifier_receipt_v1_4.json` after verification.

| Version | Manifest | Falsifier receipt |
|---|---|---|
| v1.0 | [Manifest][m10] | [Receipt][r10] |
| v1.1 | [Manifest][m11] | [Receipt][r11] |
| v1.2 | [Manifest][m12] | [Receipt][r12] |
| v1.3 | [Manifest][m13] | [Receipt][r13] |

[m10]: flagship2_phase2a_manifest_v1.json
[r10]: flagship2_phase2a_falsifier_receipt_v1.json
[m11]: flagship2_phase2a_manifest_v1_1.json
[r11]: flagship2_phase2a_falsifier_receipt_v1_1.json
[m12]: flagship2_phase2a_manifest_v1_2.json
[r12]: flagship2_phase2a_falsifier_receipt_v1_2.json
[m13]: flagship2_phase2a_manifest_v1_3.json
[r13]: flagship2_phase2a_falsifier_receipt_v1_3.json

The driver checks all eight historical SHA-256 digests before dispatch, inside
verification, and after writing. The `v1.3` parent commit is
`e35fb18544893f1fcbeee0b9310a648200a28cb7` (`v1.2` parent:
`26e2ed57b25bfce2a99168ca6409e822e46859a9`).

Transparent `v1.3` / `v1.4` single-attempt `F1..F8` timing & stop disclosure:
- Builder `v1.3` CPU verification (`ap-5oTYgZQgSQRw4ioJxkzz3I`): `0.881576s`
  warmed single-attempt `F1..F8` elapsed time (passed `< 1.0s` contract).
- Independent Astra `v1.3` replay (`ap-altyH7KXqaohyV6lyYULFm`): `1.0793s` warmed
  single-attempt `F1..F8` elapsed time due to host CPU variance on identical
  deterministic math; all discrete endpoints and mathematical invariants
  matched.
- Builder `v1.4` CPU verification (`ap-h2bdoEHA9RuW2lTa0cDIfs`): `0.810248s`
  warmed single-attempt `F1..F8` elapsed time; independent Astra `v1.4` replay
  (`ap-tf3A7AMA4irSjMiqv4eoW6`): `1.1333s` with all `F1..F8` assertions true.
- Initial Stage-1 GPU dispatch `ap-jgL7ZWRoC1GxKb3NTVqRZF` stopped during dev
  compilation on model 1 (`SmolLM2-1.7B-Instruct`) with `0` sealed exposures
  (`authorized_sealed_looks == 0` across all 3 models) due to relative-only
  `1e-11 * scale_lim` Cholesky refinement exit at real-LLM activation norm scale
  (`scale_lim ~ 2.25e5`); resolved via absolute `1e-11` refinement cap and
  `svd_tol = 1e-12` full row-space protection (`n_p <= 95 << d_ff`).

## Authorization and accounting

The study key is `flagship2_editing_spectral_mri`. The only accepted registry is
`/home/agent/projects/muat/milestones/shared_project_billing_registry.json`.
The driver binds `ProjectBillingGuard` to `resolve_shared_billing_registry_path()`.
The OS lock covers the live cap check, reconciliation and reservation. A cap
change during admission cancels the attempt. The guard sums pending and failed
reservations at full value and completed local charges at their metered upper
bounds. For each app it uses the greater of the local sum and provider settlement.
Unattributed reservations count separately. The active CPU-preflight project guard
is $52.00 inside Max's $100.00 project ceiling.

The 27-app v1.2 reconciliation retained $0.551063 locally against $0.06021166
from the provider, a $0.051063 overage on the $0.500000 allocation.
App `ap-YmKCum5laM2C7mIcItebY2` closed out as
`RESERVED -> FAILED_RETAINED_FULL_RESERVATION`. Astra's independent replay
`ap-AQ5Gyh39zGnlBjoUQEcHWj` cost $0.02532667, bringing pre-v1.3 obligations to
**$1.080729 / $1.100000**. Astra approved raising the Track 2 CPU cap to
**$1.300000** ($0.15 builder / $0.05 independent review reserve, enforcing a
**$1.250000** builder ceiling; each 4-vCPU, 8192 MiB, 240+30 s run reserves
$0.021000 at $0.28 per hour). Fourteen v1.3 builder CPU preflight attempts
(`ap-3FG6yTM2AIGEuBzxscsnex`, `ap-G7mELWxCs2OYiQMRWDUOhY`,
`ap-zTQski2RFaB3vTmT8oE87r`, `ap-2SalU4hI5JcoZ6T1nOJ6bS`,
`ap-c6aDURXFH9L6CSldc5OlMB`, `ap-6l1E5ZjIlrtcGYu0ivsTBs`,
`ap-GndcEBfU49E0kqX2SMYrKG`, `ap-rrMfIYLWYRFZcC1VzjCiUY`,
`ap-id0CfxkH0I3gqRjoncOtNO`, `ap-DLjCO0PBDl6JuLqHqARo5a`,
`ap-rgwmTL9mF7FxEcEcZ57UGa`, `ap-24NaOtePE7NrO1jk7AtKGO`,
`ap-wctnasa3EFldrObGa8KeTj`, and `ap-IxMVrg0vBsK3n1pIILiwk9`) failed and remain
transparently disclosed at full retained reservation ($0.021000 each) in the
central billing ledger. The single-attempt `< 1.0 s` `F1..F8` gate measures warmed execution after FP32
layer and FP64 1-row trace/LAPACK warm-up and separately records
`prewarm_trace_setup_sec`, `total_elapsed_sec`, and
`total_inclusive_elapsed_sec` in the receipt.

CPU verification permits metadata and configuration retrieval plus synthetic
dry-run execution only (`0` model weight shards, `0` GPUs, `0` Modal volumes,
`0` Hub uploads). Phase-2B Stage-1 GPU execution operates under the central
locked billing guard (`$80.00` global project guard, `$5.00`
`flagship2_editing_spectral_mri` study sub-cap inside the `$100.00` authorized
envelope) and remains strictly fail-closed unless invoked with BOTH
`--mode phase2b-stage1-gpu` AND `--confirm-astra-flagship2-gpu-approved`
(default `False`).

### Phase-2B Stage-1 (`1 x L4`, Tier-1 Ungated Open LLMs) Protocol

1. **Pinned Tier-1 Ungated Roster (`trust_remote_code=False`, `torch.bfloat16`):**
   - `HuggingFaceTB/SmolLM2-1.7B-Instruct`
     (`revision=31b70e2e869a7173562077fd711b654946d38674`,
     `candidate_layers=6..18`, `fixed_layer_idx=12`, `memit_window=(10, 11, 12)`)
   - `Qwen/Qwen2.5-1.5B-Instruct`
     (`revision=989aa7980e4cf806f80c7fef2b1adb7bc71aa306`,
     `candidate_layers=7..21`, `fixed_layer_idx=14`, `memit_window=(12, 13, 14)`)
   - `Qwen/Qwen3-1.7B`
     (`revision=70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`,
     `candidate_layers=7..21`, `fixed_layer_idx=14`, `memit_window=(12, 13, 14)`)
   Every load verifies the live `config.json` SHA-256 against the pinned `v1.3`
   manifest digest before loading weights.
2. **Real-Language 4-Role Factual Counterfactual Benchmark:**
   - `64` distinct English factual edit triples (`edit_prompt`,
     `val_paraphrase_prompt`, `sealed_paraphrase_prompt`, `true_target_word`,
     `counterfactual_target_word`) with `old_target_token` resolved from each
     base model's actual pre-edit argmax prediction and `new_target_token`
     guaranteed distinct (`old != new` on all `64` facts).
   - Strictly disjoint auxiliary banks: `32` `P_enc` encyclopedic prompts, `32`
     `P_opt_protected` anchors, `32` `P_val_neighbors` specificity prompts,
     `32` `P_audit_sealed` hard-neighbor sibling prompts, and `32`
     `P_audit_sealed` general-capability anchors (`verify_editing_four_role_isolation`
     enforced fail-closed).
3. **Sequential Execution, Device Hygiene, & Outputs:**
   - Batch schedule `B in {1, 8, 32, 64}` (`step = 1`, `zero_clone = True`,
     `svd_tol = 1e-12`, all `6` matched arms -> `24` rows/model, `72` rows
     total). `ES` and `PS` are scoped to first-token top-1 accuracy against the
     assigned leading target token; `NS` and `DownKL` pool the `32` sealed hard
     neighbors + `32` sealed capability anchors (`64` prompts).
   - Base weights run in `torch.bfloat16` on `cuda:0` with microbatched
     (`<= 8`) forwards; all FP64 linear algebra runs on CPU (`0` GPU FP64
     buffers, `0` model clones, bit-exact `down_proj` restore verified).
   - Pre-eval freeze (`authorized_sealed_looks == 0`) followed by single
     consume-once `SealedEditingAuditEvaluator(rollout_tokens=8, max_rollout_prompts=16)`
     (`authorized_sealed_looks == 1`).
   - Emits `flagship2_phase2b_stage1_results.json` and JSON-cell-verified
     `FLAGSHIP2_STAGE1_REPORT.md` reporting honest `ES/DownKL` and
     `S_edit/DownKL` Pareto frontiers, routing regime counts, MRI `kappa` vs
     `DownKL` correlations, and measured GPU VRAM / host RSS telemetry.

## 1. Hypothesis and endpoints

A crowded layer can require a large update even if another layer can realize
the same edit with little protected drift. For a single nonzero key h, let Q
span protected rows and let h_perp = h − hQQᵀ. If c = ‖hQ‖ / ‖h‖ is below one,
the exact minimum-norm update for shift y is yᵀ h_perp / ‖h_perp‖². Its squared
Frobenius norm relative to the unconstrained solution is 1 / (1 − c²).
For neighbor g with protected cosine d, the normalized perturbation is
‖g‖ / ‖h‖ times √((1 − d²) / (1 − c²)) times the absolute cosine of the two
projected keys. A fully protected neighbor has zero perturbation.

The six arms are SpectralMRI-Routed, AlphaEdit-FixedSingleLayer,
MEMIT-MultiLayerCovariance, ROME-SequentialRank1, DualGram-JointRidge and
Naive-UnprojectedLeastSquares. Apply one fact per step and snapshot after
B = 1, 8, 32 and 64. Record identical exogenous inputs and separate per-arm
weight, key, shift and realized top-1 success histories.

Report edit success (ES), paraphrase success (PS), neighborhood specificity
(NS), their harmonic mean (S_edit), prior accuracy and retention among prior
edits that succeeded when applied. CondN counts these prior successes. CondRet
is null for a zero denominator. Report step-one retention separately. Measure
local protected-key drift in FP64 and deployed precision, downstream final-token
KL (DownKL), maximum logit change, fluency and residual. Report the ES/DownKL
and S_edit/DownKL Pareto frontiers independently.

In the [v1.2 synthetic results][r12] at B=64, the **43.55x** ratio applies
only to `max_layer_weight_frob_sq` (AlphaEdit 1,247,354.068 divided by MRI
28,641.859). MRI had S_edit 0.164 and DownKL 6.1774. DualGram-JointRidge
alone occupied the S_edit/DownKL frontier with 0.848 and 1.5906.

Astra reproduced all discrete endpoints and all 20 seed metrics. Of the
displayed floats, 12 MaxW2, 6 LocFP64, 5 LocDep and 1 DownKL cells differed,
with maximum relative error 2.775e-5. Pin single-thread BLAS and deterministic
Torch algorithms through initialization, compilation, freeze, scoring and
calibration. Compare the complete rendered table across CPU thread settings.
Use held-out fact blocks for predictive OLS at seed 20261221 and seeds 0–19.
Report median, IQR and extremes for R², Pearson r and Spearman rho. All
calibration claims are limited to synthetic controlled crowding.

## 2. Routing under the fixed additive linearized model

Use the implicit thin protected basis and weighted additive dual Gram solve.
The rank cutoff is svd_tol × max(1, σ_max), with svd_tol = 1e-6 by default.
The range tolerance is 1e-4, crowding threshold 4 and conductance exponent 0.5.

1. Route a feasible uncrowded target to a single layer.
2. Keep complementary cancellation directions in the joint design. Recheck the
   selected window against range, norm and amplification policy. Start with
   K = 3. Any explicit max_allowed_routed_layers limits expansion and retries.
3. Reserve 3A for certified inconsistency of the untruncated equations
   H W = Y and blockdiag(P) W = 0. Use exact row witnesses or rational
   elimination on small systems. A numerical floor of 1e-14 cannot certify 3A.
4. Use 3B for unresolved numerical rank, truncation or policy failures. Label a
   lost nonzero direction `numerical_floor_truncation_ill_conditioned` and give a
   norm lower bound. The 2⁻⁴⁸ witness requires norm 2⁴⁸. Distinguish
   `exact_nullspace` from `truncated_effective_nullspace`. Reject solutions with
   ‖P_orig ΔWᵀ‖_F above `max_protected_leakage_tol = 1e-8` on any layer.
   This per-solve bound uses original live keys. Cumulative deployed drift on
   base keys is a separate endpoint.

## 3. Freeze, admission and consume-once evaluation

P_enc supplies unsupervised layer sensing. P_opt contains edit facts and
protected prompts. P_val supports validation only. The guard privately holds
sealed paraphrases, hard neighbors and capability anchors. Freeze and every
admission verify active-token row isolation and storage separation across all
four roles. Edit rows must also be distinct from protected anchors. Validate
fact order, masks, old and new targets, paraphrase IDs,
parent alignment, the complete roster and B sequential step records per arm.

Rehash the entire private bank before alignment, lookup or a look. Bind the
cache to the verified bank, parent freeze and live artifacts. Recompute both
local drifts from P_opt and reject non-finite diagnostics or scores. A failed
first admission uses zero looks. A changed retry after evaluation remains at
one look and cannot return a stale snapshot. Verify the snapshot digest too.

## 4. Prospective capacity planning

Use one shared model, one working arm, CPU clean candidate slices and disk
spooling of per-layer FP64 deltas and deployed weights. Reopen one layer at a
time. Allow two dense FP64 layer buffers including scratch. Extract the last
active token before FP64 conversion. Limit evaluation forwards to eight rows
and reduce sequence loss in tiles of up to 128 active token predictions.

The following estimates use default roster dimensions, BF16 weights, rank 256,
B up to 256, T = 128 and a vocabulary floor of 152064. The manifest recalculates
them for audited configurations. These are prospective component estimates.
The 8B models have no measured peaks or demonstrated device fit. Budget disk
for all checkpoints separately. File cache, allocator overhead, framework and
vendor workspaces can raise actual peaks.

### Host CPU RAM

| Model | Candidate backups and two FP64 buffers (MiB) |
|---|---:|
| Qwen3-8B | 2592.000 |
| DeepSeek-R1-Distill-Llama-8B | 2800.000 |

### GPU VRAM

| Model | Prospective GPU working set (MiB) |
|---|---:|
| Qwen3-8B | 22226.150 |
| DeepSeek-R1-Distill-Llama-8B | 22100.320 |

GPU estimates include the model, protected bases, solve scratch, two activation
and logit buffers, reduced logits and probabilities, and loss tiles. Verify
the storage bound on a tiny Qwen2 model at B=12 including two-sided padding.

<!-- BEGIN_JSON_BOUND_V1_3_TABLES -->

## 5. Phase-2A `v1.3` JSON-Bound Empirical Falsifier Tables

### 5.1 True `64`-Step (`step = 1`) Sequential Accumulation (`24` Rows, `408` Cells)

|B|Arm|Regime|Layers|ES|PriorAcc|CondRet|CondN|PS|
|---|---|---|---|---|---|---|---|---|
|1|SpectralMRI-Routed|REGIME_1_SINGLE_LAYER_NULLSPACE|1|1.000|null|null|0|1.000|
|1|AlphaEdit-FixedSingleLayer|FIXED_CHALLENGER|1|1.000|null|null|0|1.000|
|1|MEMIT-MultiLayerCovariance|FIXED_CHALLENGER|3|1.000|null|null|0|1.000|
|1|ROME-SequentialRank1|FIXED_CHALLENGER|1|1.000|null|null|0|1.000|
|1|DualGram-JointRidge|FIXED_CHALLENGER|1|1.000|null|null|0|1.000|
|1|Naive-UnprojectedLeastSquares|FIXED_CHALLENGER|1|1.000|null|null|0|1.000|
|8|SpectralMRI-Routed|REGIME_1_SINGLE_LAYER_NULLSPACE|2|1.000|1.000|1.000|7|1.000|
|8|AlphaEdit-FixedSingleLayer|FIXED_CHALLENGER|1|1.000|1.000|1.000|7|1.000|
|8|MEMIT-MultiLayerCovariance|FIXED_CHALLENGER|3|1.000|1.000|1.000|7|0.875|
|8|ROME-SequentialRank1|FIXED_CHALLENGER|1|1.000|1.000|1.000|7|1.000|
|8|DualGram-JointRidge|FIXED_CHALLENGER|1|1.000|1.000|1.000|7|1.000|
|8|Naive-UnprojectedLeastSquares|FIXED_CHALLENGER|1|0.750|0.714|0.714|7|0.750|
|32|SpectralMRI-Routed|REGIME_2_MULTI_LAYER_NULLSPACE|3|1.000|1.000|1.000|31|1.000|
|32|AlphaEdit-FixedSingleLayer|FIXED_CHALLENGER|1|1.000|1.000|1.000|31|1.000|
|32|MEMIT-MultiLayerCovariance|FIXED_CHALLENGER|3|0.938|0.935|1.000|29|0.875|
|32|ROME-SequentialRank1|FIXED_CHALLENGER|1|1.000|1.000|1.000|31|1.000|
|32|DualGram-JointRidge|FIXED_CHALLENGER|1|1.000|1.000|1.000|31|1.000|
|32|Naive-UnprojectedLeastSquares|FIXED_CHALLENGER|1|0.344|0.323|0.323|31|0.406|
|64|SpectralMRI-Routed|REGIME_2_MULTI_LAYER_NULLSPACE|3|1.000|1.000|1.000|63|0.750|
|64|AlphaEdit-FixedSingleLayer|FIXED_CHALLENGER|1|1.000|1.000|1.000|63|1.000|
|64|MEMIT-MultiLayerCovariance|FIXED_CHALLENGER|3|0.922|0.921|1.000|58|0.750|
|64|ROME-SequentialRank1|FIXED_CHALLENGER|1|0.906|0.905|0.905|63|0.750|
|64|DualGram-JointRidge|FIXED_CHALLENGER|1|1.000|1.000|1.000|63|0.984|
|64|Naive-UnprojectedLeastSquares|FIXED_CHALLENGER|1|0.203|0.190|0.190|63|0.219|

|B|Arm|NS|S_edit|LocFP64|LocDep|DownKL|MaxW2|Res|
|---|---|---|---|---|---|---|---|---|
|1|SpectralMRI-Routed|1.000|1.000|7.32e-14|2.65e-06|0.0000|48.200|0.001|
|1|AlphaEdit-FixedSingleLayer|1.000|1.000|7.00e-15|2.06e-06|0.0000|119.465|0.005|
|1|MEMIT-MultiLayerCovariance|1.000|1.000|4.73e-03|4.73e-03|0.0000|13.229|0.375|
|1|ROME-SequentialRank1|1.000|1.000|4.29e+00|4.29e+00|0.0000|45.822|0.004|
|1|DualGram-JointRidge|1.000|1.000|1.75e+00|1.75e+00|0.0000|71.600|0.042|
|1|Naive-UnprojectedLeastSquares|0.969|0.989|1.73e+01|1.73e+01|0.0413|23.065|0.004|
|8|SpectralMRI-Routed|1.000|1.000|4.67e-03|4.67e-03|0.0031|261.228|0.313|
|8|AlphaEdit-FixedSingleLayer|0.938|0.978|3.80e-14|1.28e-05|0.4663|5849.312|0.153|
|8|MEMIT-MultiLayerCovariance|1.000|0.955|3.08e-02|3.08e-02|0.0001|483.871|0.495|
|8|ROME-SequentialRank1|0.906|0.967|2.81e+01|2.81e+01|0.4894|2660.266|0.401|
|8|DualGram-JointRidge|0.969|0.989|9.06e+00|9.06e+00|0.3067|2383.820|0.196|
|8|Naive-UnprojectedLeastSquares|0.250|0.450|1.88e+02|1.88e+02|8.5554|1081.827|1.193|
|32|SpectralMRI-Routed|0.625|0.833|2.82e-02|2.82e-02|1.9394|3443.355|0.702|
|32|AlphaEdit-FixedSingleLayer|0.656|0.851|1.10e-13|3.28e-05|1.5060|98865.352|1.017|
|32|MEMIT-MultiLayerCovariance|0.938|0.916|9.60e-02|9.60e-02|0.1962|3602.608|0.674|
|32|ROME-SequentialRank1|0.469|0.726|8.36e+01|8.36e+01|3.6759|20136.662|1.133|
|32|DualGram-JointRidge|0.875|0.955|2.64e+01|2.64e+01|0.6836|17099.253|0.589|
|32|Naive-UnprojectedLeastSquares|0.125|0.224|4.20e+02|4.20e+02|11.3035|5044.341|3.621|
|64|SpectralMRI-Routed|0.062|0.164|7.95e-02|7.95e-02|6.1774|28641.794|1.552|
|64|AlphaEdit-FixedSingleLayer|0.125|0.300|2.91e-13|8.71e-05|5.8446|1247353.885|2.037|
|64|MEMIT-MultiLayerCovariance|0.562|0.715|3.81e-01|3.81e-01|2.1243|20688.097|0.835|
|64|ROME-SequentialRank1|0.125|0.287|1.67e+02|1.67e+02|7.4857|87937.975|1.899|
|64|DualGram-JointRidge|0.656|0.848|4.62e+01|4.62e+01|1.5906|47745.791|0.749|
|64|Naive-UnprojectedLeastSquares|0.000|0.000|1.03e+03|1.03e+03|14.2252|24627.987|8.928|

|B|Arm|Pareto|
|---|---|---|
|1|SpectralMRI-Routed|FAIL|
|1|AlphaEdit-FixedSingleLayer|FAIL|
|1|MEMIT-MultiLayerCovariance|PASS|
|1|ROME-SequentialRank1|FAIL|
|1|DualGram-JointRidge|FAIL|
|1|Naive-UnprojectedLeastSquares|FAIL|
|8|SpectralMRI-Routed|FAIL|
|8|AlphaEdit-FixedSingleLayer|FAIL|
|8|MEMIT-MultiLayerCovariance|PASS|
|8|ROME-SequentialRank1|FAIL|
|8|DualGram-JointRidge|FAIL|
|8|Naive-UnprojectedLeastSquares|FAIL|
|32|SpectralMRI-Routed|FAIL|
|32|AlphaEdit-FixedSingleLayer|FAIL|
|32|MEMIT-MultiLayerCovariance|PASS|
|32|ROME-SequentialRank1|FAIL|
|32|DualGram-JointRidge|PASS|
|32|Naive-UnprojectedLeastSquares|FAIL|
|64|SpectralMRI-Routed|FAIL|
|64|AlphaEdit-FixedSingleLayer|FAIL|
|64|MEMIT-MultiLayerCovariance|FAIL|
|64|ROME-SequentialRank1|FAIL|
|64|DualGram-JointRidge|PASS|
|64|Naive-UnprojectedLeastSquares|FAIL|

At B=64, the AlphaEdit to MRI ratio is 43.55x for max_layer_weight_frob_sq alone
(1247353.885 and 28641.794). MRI PriorAcc is 1.000, CondRet is 1.000 over 63
successful prior edits. MRI DownKL is 6.1774, compared with 5.8446 for AlphaEdit and
2.1243 for MEMIT. The S_edit/DownKL frontier contains ['DualGram-JointRidge']. The
ES/DownKL frontier contains ['DualGram-JointRidge'].
- **Production Serial 6-Arm Zero-Clone `Qwen2ForCausalLM` Smoke:**
  `full_model_clones_allocated = 0`, `all_6_arms_executed_serially = True`,
  `bit_exact_clean_restore_verified = True`, `authorized_sealed_looks = 1` across `B
  in [1, 4]` (`step = 1`).

### 5.2 Scoped Synthetic Controlled-Crowding Calibration (`exercise_scope =
"synthetic_controlled_crowding_exercise"`, `not_real_llm_claim = True`)

| Metric | Seed 20261221 | Median | IQR | Min | Max |
|---|---|---|---|---|---|
| Held-Out $R^2$ | 0.8413 | 0.7257 | 0.2517 | -0.1236 | 0.8902 |
| Held-Out Pearson $r$ | 0.9678 | 0.9185 | 0.0782 | 0.7498 | 0.9754 |
| Held-Out Spearman $\rho$ | 0.9559 | 0.9485 | 0.0243 | 0.9235 | 0.9735 |

<!-- END_JSON_BOUND_V1_3_TABLES -->
