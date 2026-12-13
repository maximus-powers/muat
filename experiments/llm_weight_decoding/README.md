# Full-weight behavioral decoding of dense Qwen2.5-1.5B fine-tunes

This experiment asks whether a model's behavior, measured on a fixed set of
probes, carries enough information to predict and to synthesize its full
weights. It works on real, public, dense fine-tunes of `Qwen2.5-1.5B` from the
Hugging Face Hub. There are no adapters anywhere: every checkpoint, every
dictionary atom and every exported model is a full-rank dense tensor set.
The `.safetensors` header check guarantees dense full-weight storage without
adapter sidecars or quantization; it does not show how a checkpoint was
trained before upload (an adapter merged before upload is stored densely
too).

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

## Direction and scale in 0.2.0

The original dense fit had development action error 42.59 against a no-op
error of 1.00. The six validation lineages are now reused development data.
The 640-item confirmatory panel remains reserved.

For each training checkpoint, divide its projected coefficients by the
global action norm `sqrt(sum_g T[g,i,i])`. Fit the bias-free map on
RMS-scaled features with equal total weight per lineage. In each training
leave-one-lineage-out (LOLO) fold, remove that lineage's checkpoints and
atoms together. The direct projection residual measures missing dictionary
span. The rowwise lower bound `1 - max(c,0)^2` measures what rescaling a
predicted direction could achieve, with bound 1 for a zero prediction.

For predicted-to-true norm ratio `r` and action cosine `c`, the loss is
`1 - 2src + (sr)^2`. With equal lineage mass, the shared training-fold gain
is `max(0, sum(w r c) / sum(w r²))` (zero for a negligible denominator).
Select ridge and protected strength by calibrated training-fold loss,
breaking ties by higher mean cosine. Freeze the gain for inference.
Both the origin and a zero gain produce an exact zero edit. The gate
explicitly rejects zero edits.

`report.json` records `factorial_ablation` for dense and protected
dictionaries at τ = 1.0, 0.5 and 0.1. Each has `training_lolo` and `val`
matrices, action errors and per-lineage direction changes. The raw pair
uses the original cosine-selected ridge with gain 1 or calibrated gain.
The unit pair uses training RMS restoration or calibrated gain. Only the
training folds supply gains, projection diagnostics and oracle bounds.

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
| `chat_instruct_compatible` | 34 | decoding pool (anchor `Qwen/Qwen2.5-1.5B-Instruct`) |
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
| `cache.py` | input digests and cache completion records |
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
with matching SHA-256 input digests and file sizes are reused. An older run
without manifests must rebuild these products. A locked run stops before
Study A and Study B. A run that has started test evaluation cannot be reused.

In an unlocked run, if neither primary decoder passes its gate, the run writes
`report.json` (Study A, gates, inner-CV selection) to the volume and exits
with `evaluation.status = skipped_no_candidate_passed_val_gate`.

Local receipts are written to `model_zoo/runs/llm_weight_decoding/`
(ignored by git); GPU outputs go to the `llm-weight-decoding` Modal Volume.

Reference algorithms and their sources are listed in
[UPSTREAM_ORIGIN.md](UPSTREAM_ORIGIN.md).
