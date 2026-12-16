# Full-weight behavioral decoding of dense Qwen2.5-1.5B fine-tunes

Can responses to a fixed set of probes predict the weight changes behind
a model's behavior? This experiment uses public, dense fine-tunes of
`Qwen2.5-1.5B` from the Hugging Face Hub. The decoder operates on dense
trunk deltas and retains the anchor embeddings. Header checks establish dense
storage without adapter sidecars or quantization. A checkpoint can still
contain an adapter merged before upload.

Two questions are tested side by side with published baselines:

* **Capability prediction and weight reconstruction (Study A).** On
  checkpoints whose whole lineage is held out, how well do behavioral probe
  coordinates predict capability and reconstruct the dense weight delta,
  compared with weight-norm and metadata features, weight statistics, a
  ProbeX single-layer probe and the training mean?
* **Generalist synthesis (Study B).** Decode one standalone BF16 checkpoint
  from a routed target behavior and compare it with the anchor, the
  specialists, full-rank Task Arithmetic, TIES, DARE-TIES and RegMean, and
  with hull controls built from the same convex weights.

The analysis plan, gates and statistics are fixed in [PROTOCOL.md](PROTOCOL.md).

## Empirical Results

**No decoder passed the gate for Study B.** The unit-target fits more than
doubled directional alignment on the six reused development lineages.
At fixed ridge penalties, normalizing by each target's global action norm
improved development alignment but reduced it in training folds. Calibrating
scale eliminated most of the excess error. The calibrated unit fits still
scored slightly worse than leaving the anchor unchanged. The 640-item
confirmatory panel remains sealed for evaluation.

### 0.1.0 · Screening and Study A

Run `qwen15b_fullweight_7a661398` used commit
`7a661398c4c9afafbcc0a9b77a0a2dfc0f335975`. Of 45 admitted dense
repositories, 34 used a compatible chat interface. Removing the anchor
left 33 candidates. The layer-14 screen excluded three `low_rank_delta`
checkpoints whose top 64 singular values captured over 99.9% of delta
energy in each of seven matrices.

* `abr-6024/indian-address-parser-1.5B`
* `ak2311581/hana-pskit-1.5b`
* `conanWinner/vku-schedule-qwen2.5-1.5b`

The **30 retained full-weight dense checkpoints** comprised 19 training
checkpoints from 14 lineages, six validation checkpoints from six lineages
and five held-out test checkpoints from five lineages. The screen measures
the stored deltas. Training history before upload remains unknown.

Study A predicted capabilities for the five held-out **checkpoints**.
The runner reserved 32 development items per benchmark and scored the first
eight per benchmark for labels (`n_tune = 8`, 80 items across ten benchmarks).
No Study B test item entered a label, model prompt or score. The separate
640-item **benchmark panel** was reserved for Study B.

The table reports `capability_study`. Reconstruction Mᵢᵢ is the mean
covariance-weighted cosine between each predicted delta and its own target.
A dash indicates an unreported reconstruction. Constant predictions have
undefined rank correlation.

| Features | R² | MAE | Spearman ρ | Reconstruction Mᵢᵢ |
| --- | ---: | ---: | ---: | ---: |
| `train_mean` | -2.1924 | 0.04092 | undefined | — |
| `weight_norm_metadata` | -0.8525 | 0.03018 | +0.3000 | +0.08130 |
| `weight_statistics` | -1.7085 | 0.03771 | +0.4000 | — |
| `probex` | -2.0923 | 0.04036 | +0.4104 | — |
| `behavioral` | -7.0018 | 0.05375 | -0.1000 | +0.01373 |
| `behavioral_qr` | -2.4730 | 0.04014 | -0.3000 | +0.00131 |
| `hybrid` | -1.4584 | 0.03520 | -0.3000 | +0.01540 |

All seven capability predictors had negative R². The norm features had the
lowest MAE and highest reported reconstruction cosine. With five held-out
lineages these comparisons are descriptive.

### 0.1.0 · Reconstruction gates

`action_error` is squared action error divided by target action energy.
The no-op scores 1.0000. With unnormalized targets, the training-mean edit
scored 3298.92 on train and 900.35 on validation. The gate requires error
below both controls and a lineage permutation p < 0.01, among other checks.
Train columns below are in-sample. Validation uses all 720 permutations
of six lineages.

| Decoder | Train Mᵢᵢ | Train p | Train error | Val Mᵢᵢ | Val p | Val error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `decoded_dense` | +0.9999 | 0.0001 | 0.000152 | +0.0049 | 0.1278 | 42.590097 |
| `decoded_protected_tau0.5` | +0.7689 | 0.0001 | 0.393419 | +0.0040 | 0.1889 | 25.385861 |
| `decoded_teachers_dense` | +0.2354 | 0.0001 | 0.823113 | -0.0020 | 0.8222 | 20.137369 |
| `decoded_teachers_protected_tau0.5` | +0.1948 | 0.0001 | 0.879993 | -0.0033 | 0.8611 | 13.341047 |

Training leave-one-lineage-out (LOLO) selection maximized mean cosine,
choosing λ = 0.001 for dense and 0.01 for τ = 0.5. Two related Qwen
lineages accounted for most of the positive training-fold signal.
`Qwen2.5-Coder-1.5B-Instruct` reached +0.360204 dense and +0.347527
protected, and `Qwen2.5-Math-1.5B-Instruct` reached +0.299315 and
+0.280752. The corresponding means over all 14 lineages were +0.044117
and +0.041141. The six heterogeneous validation lineages showed little
alignment. Study B ended with
`evaluation.status = skipped_no_candidate_passed_val_gate`.

### 0.2.1 · Partial development replay

The `--stop-before-test` source run `qwen15b_fullweight_5698c6e_dev`
(`5698c6e44c10d3ee1604c33774994fbeb7ea00a4`) loaded benchmark rows for
reservation and deduplication. It dropped `test` items before bank assembly
and ran zero benchmark forward passes, judge calls or scores. It saved
`behavioral_coords.pt` and three Gram banks shared with 0.1.0. At τ = 0.1,
Cholesky encountered a non-positive-definite input at leading minor 5715.
The worker stopped before generating τ = 2.0.

The read-only CPU replay at `b0a948df025fa1a7789ad20e9e3354b529c82b2e`
invoked zero dataset or benchmark loaders. It evaluated only `train` and
`val`, excluding the five test checkpoints from every statistic. The six
`val` lineages are **reused development data** after the 0.1.0 diagnosis.
The replay never accessed the confirmatory panel or ran Study B. It selected
τ = 1.0 among the two available protected banks. This partial replay
establishes neither full-grid τ selection nor validation of the revised
regularization fallback.

#### Direction and scale in a 2 × 2 comparison

Each dictionary pairs two direction fits with two scale choices. Raw uses
unweighted targets and cosine-selected λ. Unit divides targets by their
global action norm, weights lineages equally and selects λ by calibrated
training-fold loss. The uncalibrated gains are 1 for raw and the training
RMS norm for unit. Calibration fits one nonnegative gain to out-of-fold
training predictions. All LOLO and development columns are lineage means.

| Bank | Variant | λ | Gain | LOLO Mᵢᵢ | LOLO error | Dev Mᵢᵢ | Dev error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense | `raw_unscaled` | 0.001 | 1 | +0.04412 | 53.1079306 | +0.00488 | 42.5900494 |
| Dense | `raw_calibrated` | 0.001 | 0.000108068 | +0.04412 | 0.9999994 | +0.00488 | 0.9999945 |
| Dense | `unit_direction_only` | 500 | 912.4312 | +0.01243 | 322.5049802 | +0.01010 | 819.1436512 |
| Dense | `unit_calibrated` | 500 | 0.375696 | +0.01243 | 0.9999454 | +0.01010 | 1.0001194 |
| τ = 0.5 | `raw_unscaled` | 0.01 | 1 | +0.04114 | 40.4053246 | +0.00403 | 25.3858313 |
| τ = 0.5 | `raw_calibrated` | 0.01 | 8.159789e-05 | +0.04114 | 0.9999997 | +0.00403 | 0.9999966 |
| τ = 0.5 | `unit_direction_only` | 500 | 1052.344 | +0.01225 | 271.4096944 | +0.01005 | 690.7021079 |
| τ = 0.5 | `unit_calibrated` | 500 | 0.5608055 | +0.01225 | 0.9999231 | +0.01005 | 1.0001816 |
| τ = 1.0 | `raw_unscaled` | 0.01 | 1 | +0.03967 | 38.6059506 | +0.00400 | 23.8254888 |
| τ = 1.0 | `raw_calibrated` | 0.01 | 7.216836e-05 | +0.03967 | 0.9999998 | +0.00400 | 0.9999971 |
| τ = 1.0 | `unit_direction_only` | 500 | 1076.571 | +0.01158 | 270.1525336 | +0.00993 | 688.1230066 |
| τ = 1.0 | `unit_calibrated` | 500 | 0.5819548 | +0.01158 | 0.9999213 | +0.00993 | 1.0001908 |

Positive rescaling leaves Mᵢᵢ unchanged. The unit fit raised development
`mean_m_ii` from +0.0049 to +0.0101 for dense and from +0.0040 to +0.0101
for τ = 0.5. Restoring RMS scale alone inflated error. Training-fold
calibration reduced the raw fits' roughly 24–43× no-op errors to just
below 1.0, by less than 0.000006. Those raw controls were diagnostic.
Calibrated unit errors were 1.00012–1.00019.

#### Attribution at fixed λ

Each cell gives **training LOLO / reused development** change in
lineage-mean diagonal cosine at the same λ and unit gain. Normalize
(`target_norm_only_unweighted`) changes raw to unit targets with equal
checkpoint weights. Reweight (`lineage_weight_only_unit_target`) changes
equal checkpoint weights to equal lineage weights with unit targets.

| Bank | Change | λ = 0.01 | λ = 0.1 | λ = 1.0 | λ = 10.0 |
| --- | --- | ---: | ---: | ---: | ---: |
| Dense | Normalize | -0.049187 / +0.012063 | -0.048119 / +0.012626 | -0.043406 / +0.012200 | -0.033969 / +0.007708 |
| Dense | Reweight | +0.000007 / +0.000082 | +0.000223 / +0.000134 | +0.000887 / -0.000804 | +0.000295 / +0.000609 |
| τ = 0.5 | Normalize | -0.048231 / +0.013601 | -0.047138 / +0.013990 | -0.042037 / +0.013329 | -0.032439 / +0.008726 |
| τ = 0.5 | Reweight | +0.000014 / +0.000055 | +0.000308 / -0.000130 | +0.001164 / -0.001456 | +0.000325 / -0.000142 |
| τ = 1.0 | Normalize | -0.046878 / +0.013566 | -0.045793 / +0.013867 | -0.040769 / +0.013091 | -0.031276 / +0.008527 |
| τ = 1.0 | Reweight | +0.000014 / +0.000046 | +0.000307 / -0.000183 | +0.001147 / -0.001494 | +0.000338 / -0.000162 |

At λ = 0.1, normalization shifted dense alignment by −0.048119 on LOLO
versus +0.012626 on development, and τ = 0.5 by −0.047138 versus +0.013990.
The positive development shift reversed on training LOLO at every tested
penalty. Reweighting alone had much smaller effects in both directions.

#### Geometric dictionary span and rescaling bounds

Each training fold removed the held-out lineage's examples and atoms,
leaving 13 lineages. Projection used a separate span for each of the 337
decoded trunk tensors of the 1.54B-parameter model. Embeddings stayed fixed.
`geometric_span_residual` measures the fraction of normalized squared action
orthogonal to the numerical span after atom equilibration (FP64,
`rcond = 1e-10`). The regularized column measures reconstruction with the
ridge projection. The two oracle columns instead allow the best nonnegative
rescaling of each predicted direction using its true target. All columns
average over training lineages.

| Bank | Geometric | Regularized | Gap | Raw oracle | Unit oracle |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense | 0.9395393 | 0.9395475 | 8.23e-06 | 0.984311 | 0.999282 |
| τ = 0.5 | 0.9482745 | 0.9482827 | 8.15e-06 | 0.985722 | 0.999225 |
| τ = 1.0 | 0.9501770 | 0.9501850 | 8e-06 | 0.986637 | 0.999283 |

Dense projection captured just **6.0461%** of normalized squared action
on average (`1 − 0.939539`) under this metric and dictionary. Dense residuals
ranged from 0.7017 for `qwen-math` to 0.9996 for `elementmerc`. The
regularized errors exceeded the geometric residuals by about 8 × 10⁻⁶.
Even per-row oracle rescaling of the τ = 1.0 predictions left errors of
0.9866 raw and 0.9993 unit. The 94–95% residual limits what these linear
dictionaries can recover across lineages. It still leaves room for a small
improvement over a no-op with sufficiently accurate directions.

#### Development gate outcome

| Bank | Dev Mᵢᵢ | Dev p | Dev error | Teacher p | Teacher error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense | +0.010100 | 0.13750 | 1.0001194 | 0.73056 | 1.0003937 |
| τ = 0.5 | +0.010052 | 0.15417 | 1.0001816 | 0.76250 | 1.0004517 |
| τ = 1.0 | +0.009926 | 0.15694 | 1.0001908 | 0.76389 | 1.0004454 |

All **six evaluated fits** failed. The three full dictionaries gave
p = 0.1375–0.1569 and the three teacher subsets gave p = 0.7306–0.7639.
All exceeded the 0.01 threshold and all six errors exceeded 1.0.
`gate_all=True` adds exploratory results for the unselected τ = 0.5 bank
and its teacher subset. All **nine** `gate_passed` flags were false because
the three `*_refined` flags inherit parent eligibility in
[development.py](development.py#L64-L66). No refinement ran. The replay
recorded `evaluation.status = stopped_before_test`.

#### Numerical comparison with 0.1.0

All three raw ridge selections matched exactly. Numerical parity failed
the prespecified FP64 absolute tolerance of `1e-10`.
The report records `within_tolerance = false`. The table gives maximum
absolute differences over all archived
inner-CV trials, validation cosine matrix entries and unscaled validation
decoder errors. The 0.1.0 report archived no τ = 1.0 validation gate.

| Bank | Raw λ in both | Inner CV Mᵢᵢ | Val M | Val error |
| --- | ---: | ---: | ---: | ---: |
| Dense | 0.001 | 2.0529080457798443e-07 | 3.645708640141396e-08 | 4.786745314788732e-05 |
| τ = 0.5 | 0.01 | 2.1063267979792855e-07 | 3.6993453841893675e-08 | 2.96624969209347e-05 |
| τ = 1.0 | 0.01 | 2.090805013565955e-07 | unavailable | unavailable |

Regenerating FP32 inputs across runs could explain the small differences.
The comparison did not isolate their cause.

#### First-read SHA-256 pins

The legacy manifests recorded input identity and byte counts. These eight
digests identify the files at first read for future comparisons. They
cannot establish the bytes at the time of the original write.

| Saved file | SHA-256 at first read |
| --- | --- |
| `behavioral_coords.manifest.json` | `ac709dd7f93c82c6e749afd50abc0b80b9746b0952f9482b4652ba18da5a0bf7` |
| `behavioral_coords.pt` | `2bcaeedcbb9942b245aadc405d91e77c61edda0964512e350bac45467f3288c7` |
| `gram_bank_dense.manifest.json` | `39de4fa4245f90ca1009db531e78ed02da98d08c6874179d0fd91f0b2a24b638` |
| `gram_bank_dense.pt` | `56ac138a21e2da57246c11801551b4675fd8ba221f0b4f8933a98b2aba17fb69` |
| `gram_bank_protected_tau0.5.manifest.json` | `f76b777a2db830c54e07d4c387ff153612f6dd7a55d50c48104d72ec66f5c758` |
| `gram_bank_protected_tau0.5.pt` | `d1117b264ea696d54924d6f20a23f1b9c00eb4117d6a86027d86b2bdeb5caa25` |
| `gram_bank_protected_tau1.0.manifest.json` | `a35b4f31797b1f5ff53f53d5b160d87d5e11a7944ad3c6adaa0376bad7256bc5` |
| `gram_bank_protected_tau1.0.pt` | `5b6f653c3ee32082372208703c7892120d3c793ecbb3a9838a634bd533e6e194` |

## Direction and scale in 0.2.1

For each training checkpoint, divide its projected coefficients by the
global action norm `sqrt(sum_g T[g,i,i])`. Fit the bias-free map on
RMS-scaled features with equal total weight per lineage. In each training
leave-one-lineage-out (LOLO) fold, remove that lineage's checkpoints and
atoms together. Report the ridge reconstruction error separately from
the geometric projection residual. The latter uses equilibrated atoms and
an FP64 eigenvalue cutoff of `1e-10` times the largest eigenvalue per tensor.
The rowwise lower bound `1 - max(c,0)^2` measures what rescaling a
predicted direction could achieve, with bound 1 for a zero prediction.

For predicted-to-true norm ratio `r` and action cosine `c`, the loss is
`1 - 2src + (sr)^2`. With equal lineage mass, the shared training-fold gain
is `max(0, sum(w r c) / sum(w r²))` (zero for a negligible denominator).
Select ridge and protected strength by calibrated training-fold loss,
breaking ties by higher mean cosine. Freeze the gain for inference.
Both the origin and a zero gain produce an exact zero edit. The gate
explicitly rejects zero edits.

A complete 0.2.1 run records `factorial_ablation` for dense and protected
dictionaries at τ = 0.5, 1.0 and 2.0. Each has `training_lolo` and `val`
matrices, action errors and per-lineage direction changes. The raw pair
uses the original cosine-selected ridge with gain 1 or calibrated gain.
The unit pair uses training RMS restoration or calibrated gain. Only the
training folds supply gains, projection diagnostics and oracle bounds.
Within each split, `single_factor_attribution` compares directions at fixed
λ = 0.01, 0.1, 1 and 10 within one dictionary. It varies normalization with
and without lineage weighting, then varies weighting for unit targets.

## Checkpoint census

`census.py` lists fine-tunes of `Qwen/Qwen2.5-1.5B-Instruct` and
`Qwen/Qwen2.5-1.5B` plus the six official Qwen2.5 1.5B repos and verifies
each candidate with the standard library only: pinned commit, `config.json`,
`tokenizer_config.json` and the JSON header of every `.safetensors` shard read
through HTTP `Range` requests. No weights are downloaded.

A checkpoint is admitted when it is public, has a complete dense
`Qwen2ForCausalLM` trunk at the 1.5B shapes (196 linear matrices, 57 RMSNorm
scales, 84 q/k/v biases), stores it in BF16, FP16 or FP32 with one dtype, has
the standard 151,936-token vocabulary, and has no adapter, packed or
quantized tensors. Repos from re-packaging namespaces, repos whose name or
tags mark a merged LoRA, custom-code repos and exact file-SHA clones are
rejected.

The committed census (`qwen2p5_1p5b_models.json`, retrieved 2026-12-12)
inspected 123 of 403 listed candidates and admitted 45:

| Interface format | Count | Role |
|---|---|---|
| `chat_instruct_compatible` | 34 | decoding (anchor `Qwen/Qwen2.5-1.5B-Instruct`) |
| `base_completion` | 8 | quarantined from chat target synthesis |
| `long_cot_think_tagged` | 3 | quarantined from chat target synthesis |

Trunk dtypes: 35 BF16, 7 FP16, 3 FP32. Rejections among inspected repos:
13 merged-LoRA lineage, 7 re-packaging namespace, 5 custom code, 4 other
architecture, 3 exact file clones, 2 GGUF only, 2 non-standard vocabulary,
42 not needed after the selection caps. Total network traffic was 5.2 MB in
552 requests.

## Layout

| File | Responsibility |
|---|---|
| `qwen2_spec.py` | tensor inventory, dense-trunk check, interface tags |
| `census.py` | Hub census (stdlib) and offline census verification |
| `splits.py` | prompt and stem digests, disjointness, lineage-group splits |
| `stats.py` | R2, MAE, Spearman, exact discordance IUT, `S_G` group permutations |
| `tokens.py` | token-id normalization, shared-tokenizer packet check |
| `screening.py` | root-only snapshots, tokenizer and dense screens, group floors |
| `selection.py` | lineage folds, ridge selection, projection and frozen gates |
| `calibration.py` | weighted loss, optimal gain and RMS restoration |
| `diagnostics.py` | direction and scale ablations, changes in cosine matrices |
| `development.py` | shared selection, routed targets and development gates |
| `cache.py` | solver identity, input digests and content verification |
| `saved_artifacts.py` | read-only verification and census reconstruction |
| `saved_analysis.py` | CPU replay on training and development rows |
| `saved_comparison.py` | raw fit comparisons with archived trials and gates |
| `operators.py` | streaming deltas, covariances, protected operators, screens |
| `weightspace.py` | covariance store, atom sources, Gram banks, per-tensor arms |
| `baselines.py` | Task Arithmetic, TIES, DARE, DARE-TIES, RegMean |
| `decoder.py` | zero-origin decoder, anti-collapse gate, hull controls |
| `probes.py` | response-only log-probs, top-k KL, QR probe selection |
| `capability.py` | equal-budget ridge, ProbeX, weight statistics |
| `refine.py` | behavioral KL refinement over the strongest atoms |
| `export.py` | FP32-add then BF16 export, bit-exact reload |
| `pipeline.py` | dev selection, single freeze, one test pass |
| `generalists.py` | Study B candidates, matched-roster comparators |
| `eval_benchmarks.py` | ten-benchmark panel, exposure manifest, code judge (stdlib) |
| `answers.py` | exact final-answer extraction and grading (stdlib) |
| `exposed_history.json` | items scored in earlier evaluations, always excluded |
| `panel_data.py`, `generation.py` | dataset adapters, generation and scoring |
| `runner.py` | end-to-end GPU experiment |
| `modal_app.py` | Modal entry point with billing reservations |
| `smoke.py` | CPU smoke checks used by the preflight |

## Running

```bash
# Census (standard library only, no weight downloads)
python experiments/llm_weight_decoding/census.py \
    --out experiments/llm_weight_decoding/qwen2p5_1p5b_models.json

# CPU preflight: tests, ruff, compile, census checks, smoke tests, canaries
modal run experiments/llm_weight_decoding/modal_app.py --mode cpu-preflight

# Read-only CPU replay of available banks, with optional baseline comparison
modal run experiments/llm_weight_decoding/modal_app.py \
    --mode analyze-saved-banks --run-id qwen15b_fullweight_5698c6e_dev \
    --baseline-run-id qwen15b_fullweight_7a661398

# Diagnostics only, even if a primary gate passes
modal run experiments/llm_weight_decoding/modal_app.py --mode run-gpu \
    --confirm-gpu-run --run-id direction_study --stop-before-test

# Full GPU run (refuses to start without the flag); exposed_history.json is
# always applied, --exposed-results only adds further result files
modal run experiments/llm_weight_decoding/modal_app.py --mode run-gpu \
    --confirm-gpu-run --exposed-results path/to/earlier_results.json
```

The default is a fresh run directory. To repeat diagnostics, add
`--reuse-work-dir` with the same explicit `--run-id` and keep
`--stop-before-test`. Only completed coordinates, covariances and Gram banks
with matching input hashes, solver version, byte sizes and SHA-256 output
hashes are reused. Legacy products must be rebuilt for a new GPU run.
A locked run stops before
Study A and Study B. A run that has started test evaluation cannot be reused.

In an unlocked run, if neither primary decoder passes its gate, the run writes
`report.json` (Study A, gates, inner-CV selection) to the volume and exits
with `evaluation.status = skipped_no_candidate_passed_val_gate`.

Local receipts are written to `model_zoo/runs/llm_weight_decoding/`
(ignored by git); GPU outputs go to the `llm-weight-decoding` Modal Volume.

## Saved development analysis

The CPU replay reads the census, coordinates, Gram banks, manifests and
optional baseline report. It matches the ordered screened pool and training
indices to the saved digest and checks the baseline pool and splits exactly.
The worker selects only training and development rows from the saved tensors.
It loads no benchmarks, calls no judge and writes nothing to the volume.
The local entrypoint saves the full `saved_analysis_<run_id>_<stamp>.json`.

See [Empirical Results](#empirical-results) for the source run, partial
replay, first-read hashes and numerical comparison with the original fit.

Reference algorithms and their sources are listed in
[UPSTREAM_ORIGIN.md](UPSTREAM_ORIGIN.md).
