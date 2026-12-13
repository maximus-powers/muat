# Analysis protocol

Version 0.2.1 refines the diagnostics and numerical solver after the
0.1.0 diagnosis. The six validation groups are reused for development.
The confirmatory benchmark panel was never scored in that diagnosis.

## 1. Checkpoints

* Pool: the 34 `chat_instruct_compatible` checkpoints in
  `qwen2p5_1p5b_models.json`, each pinned to its 40-character commit. The
  anchor `W0` is `Qwen/Qwen2.5-1.5B-Instruct`. The 8 `base_completion` and 3
  `long_cot_think_tagged` checkpoints never enter target synthesis.
  [`census.py`, `runner.py`]
* Provenance scope: the census reads every `.safetensors` header and admits
  only checkpoints stored as dense full-weight tensors with no adapter
  sidecars, packed or quantized tensors. That guarantees the storage format,
  not the training history before upload: an adapter merged into the base
  weights before upload looks like a dense fine-tune here (the low-rank
  screen below catches only merges that are low rank on every matrix).
* Snapshots download exact root-level files only: the root `.safetensors`
  shards recorded in the census plus config and tokenizer files. Nested
  folders (training checkpoints, adapters) are never fetched or opened, and
  the reader follows `model.safetensors.index.json` when present.
  [`census.snapshot_files`, `census.root_shard_files`, `screening.fetch`]
* Tokenizer pre-screen, before any weights are fetched: every checkpoint's
  own tokenizer must give the anchor's ids on a fixed 8-string text, code and
  math packet, map every base token (`id < 151643`) the anchor uses and the
  `<|im_start|>` / `<|im_end|>` delimiters to the same ids, and its chat
  template must yield a flat id list. Failures are recorded as
  `tokenizer_mismatch` and dropped. [`tokens.tokenizer_compatibility`]
* In-container screen at layer 14 on all seven linear roles: a checkpoint
  whose delta is below `1e-6` relative norm everywhere is a numerical clone;
  one whose top-64 singular values hold more than 99.9% of the energy on
  every matrix is a merged low-rank delta. Both are dropped before fitting.
  [`operators.delta_screen`]
* Splits are counted in independent lineage groups (Hub namespace; official
  Qwen repos grouped by family), assigned on the census pool before any
  screen so screening can only remove checkpoints. Coder-Instruct,
  Math-Instruct and every multi-member group go to train; the singleton
  groups, in a seeded order, give 7 groups to val, 6 to test and the rest to
  train (at least 10). With seed 0 this is 15 / 7 / 6 groups (20 / 7 / 6
  checkpoints). After screening the run stops unless at least 6 val and 5
  test groups survive; the `p < 0.01` threshold is never relaxed.
  [`splits.assign_lineage_splits`, `splits.require_group_floors`,
  `screening.screen_pool`]

## 2. Prompt sets

* Exposure: `exposed_history.json` is committed and loaded on every run;
  the run refuses to start if it is missing or empty. It lists the 640
  items (64 per benchmark) scored in an earlier ten-benchmark evaluation in
  this repository, with legacy ids normalized (`TheoremQA-64:theoremqa_007`
  to `theoremqa:7`, `MATH-500-64:x` to `math500:x`, `Mbpp/12` and
  `MBPP-TestList-64:12` to `mbpp:12`, `BBH-64:k` to its subtask row). The two
  BBH subtasks used before are excluded whole. Extra result files passed
  with `--exposed-results` only add to it. The earlier knowledge-editing
  evaluation used no panel items. [`eval_benchmarks.load_exposed_history`]
* Every exposed item's raw problem stem is digested (SHA-256 of its
  case-folded alphanumeric characters, so prompt wrappers do not matter) and
  any item sharing a stem is removed from both the test and the dev
  reservation, whatever its id. [`splits.stem_digest`,
  `eval_benchmarks.exposed_stem_digests`]
* Test panel reserved first: 64 items per benchmark from ten benchmarks
  after the exposure removal. Dev (32 per benchmark) is drawn from the
  remainder and also excludes test prompt and stem digests. Only digests of
  the reserved panel are recorded in the report.
  [`eval_benchmarks.reserve_panel`]
* All ten benchmarks are fresh, previously unscored confirmatory slices; no
  slice is a public replication. The tight case is HumanEval (164 items):
  rows 0-63 were exposed, and the 64 test plus 32 dev items fit inside the
  100 unexposed ones.
* MBPP prompts show only the first assertion (`test_list[0]`, which fixes
  the function name and argument order); scoring runs only the hidden
  `test_list[1:] + challenge_test_list`, and items with fewer than two
  hidden assertions are skipped. [`panel_data.mbpp_item`]
* Probe (48 per domain) and fit (128 per domain) prompts come from training
  splits only (GSM8K train, MBPP train, ARC-Easy train, UltraChat SFT), after
  removing panel prompts and repeated prompts. Domains: code, math,
  knowledge, chat. [`panel_data.load_domain_pools`, `runner.build_prompt_sets`]
* Exact and normalized-prompt disjointness across probe, fit, dev and test
  is asserted; any overlap stops the run. [`splits.assert_disjoint`]

## 3. Weight space

* Deltas `W_k - W0` are streamed one tensor at a time over 196 linear
  matrices, 57 RMSNorm scales (signed, never clamped) and 84 q/k/v biases.
  Embeddings are not decoded; every merged arm keeps the anchor's.
  [`operators.iter_deltas`, `weightspace`]
* Input second moments `S_{d,l}` per domain, layer and input group (attention
  input, `o_proj` input, MLP input, `down_proj` input) on fit prompts of
  domain `d`, accumulated in FP64. The pooled metric is the equal-weight
  mixture over domains, never a slice of concatenated prompts.
  [`generation.accumulate_covariances`, `weightspace.CovarianceStore`]
* Two dictionaries over training checkpoints, both full rank:
  dense atoms `E_k = W_k - W0`, and protected atoms
  `E_k(tau) = (W_k - W0) S_d (S_d + tau S_notd + lam I)^{-1}` with `d` the
  checkpoint's strongest probe domain, `lam = 1e-4 * mean eig(S_d)`,
  `tau in {0.5, 1.0, 2.0}`, solved by FP64 Cholesky. Vectors use raw deltas.
  On failure only, bank assembly symmetrizes the combined covariance and
  retries with the maximum of `1e-4` times its mean eigenvalue, `1e-5` times
  its largest diagonal and `1e-12`. Allow up to four tenfold increases.
  Record each fallback and version the solver in the cache identity.
  [`operators.protected_factor`, `weightspace.AtomSource`]
* All decoder fitting and diagnostics use per-tensor inner products under
  `<A, B>_S = tr(A S_pool B^T)`, collected once per dictionary.
  [`weightspace.build_gram_bank`]

## 4. Decoder and the anti-collapse gate

* Predict `alpha_g(b) = gain A_g (b / s)` with frozen feature RMS `s`,
  no centering or intercept, and a shared nonnegative gain. Sum the
  resulting atom contributions to obtain each tensor delta.
* Project by solving the regularized per-tensor Gram systems. Divide each
  training column by its global action norm before fitting the primary
  direction. Ridge weights have mean one and equal mass per lineage.
* Leave out one training lineage at a time, removing its atoms too.
  Use equal lineage mass to calibrate one gain on pooled out-of-fold
  predictions and minimize normalized action loss over ridge penalties
  `{0.001, 0.01, 0.1, 1, 10, 100, 500}` and protected strengths. Prefer
  higher mean matched cosine on ties. Recalibrate matched teacher
  dictionaries at their parent's penalty. Freeze before validation.
  [`selection.select_lambda`, `selection.freeze_and_gate`]
* Raw controls fit unweighted targets on the first four penalties and
  maximize mean lineage cosine. Compare both pairs on training folds and
  development data as specified in [README.md](README.md). The lower bound
  and direct span projection are training diagnostics only. Report the
  geometric residual using a relative cutoff of `1e-10` on the symmetric
  Gram matrix after unit-norm equilibration. Report the sum of retained
  ranks across tensors per row and individual ranks by fold and tensor.
* Saved-bank replay also reports descriptive gates for all available
  dictionaries. Restrict protected selection to those banks. Keep the
  test panel closed and exclude test coordinates and Gram targets.
* Gate, evaluated once on val for the frozen dense decoder and once for the
  frozen protected decoder, before any benchmark is scored, with
  `M_ij = cos_S(dW_hat(b_i), dW_j)` aggregated over all decoded tensors:
  1. every predicted squared norm exceeds `1e-30` and mean `M_ii > 0`
     both in sample and on held-out checkpoints;
  2. `M` is averaged to an equal-weight `G x G` lineage-group matrix and
     `T(pi) = mean_g M_group[g, pi(g)]`; `T(id)` must exceed the null mean
     and reach `p < 0.01` against all bijections of `S_G` (identity and
     fixed points included): exact over all `G!` when `G <= 8`, otherwise
     `(1 + count) / (1 + 10,000)` uniform draws. Row and column
     permutations are the same test up to `pi -> pi^-1`, so there is one.
     The mean off-diagonal contrast is reported as a description only;
  3. held-out normalized action error below the no-op (1.0) and below the
     training-mean delta;
  4. mean off-diagonal cosine between decoded outputs below 0.99.
  Arms whose dictionary fails the gate keep their dev scores in the report
  but cannot be frozen. [`decoder.anti_collapse_gate`,
  `stats.group_permutation_test`]

## 5. Study A: capability prediction and reconstruction

* Label: mean score of each checkpoint on 8 dev items per benchmark (80
  items; no test items).
* Families on one ridge budget (same standardization, grid
  `{1e-3, ..., 100}` and leave-one-lineage-group-out selection on train):
  training mean, per-tensor delta norms plus metadata, weight statistics,
  ProbeX on `layers.14.self_attn.o_proj`, behavioral coordinates, 16
  QR-selected coordinates, and QR plus norms.
* Report R2, MAE and Spearman on test checkpoints, and held-out mean `M_ii`
  for reconstruction from each conditioning family.
  [`capability`, `runner.capability_study`]
* With `--stop-before-test`, only diagnostics and gates are written.
  Otherwise Study A runs even if every gate fails. Study B requires at
  least one full-dictionary primary decoder to pass its gate. A matched
  teacher alone cannot open the panel. [`runner.run`]

## 6. Study B: generalist synthesis

* Target behavior `b*`: for each domain, the probe coordinates of the
  training checkpoint with the highest mean coordinate in that domain.
  Convex weights `w* = argmin_{w in simplex} ||B w - b*||`.
  [`decoder.routed_target_behavior`, `decoder.simplex_least_squares`]
* Candidates, for the dense dictionary and the inner-CV protected one:
  the closed-form decoded model over all training atoms, the same rule over
  only the merge constituents' atoms (`decoded_teachers_*`, gated on val
  separately), and, for a dictionary that passed its gate, a version
  refined for 400 Adam steps on fit prompts only (routed best-teacher KL
  plus 0.5 x anchor-retention KL, response tokens only, top-64 teacher
  caches, top-8 atoms per tensor trainable, the rest frozen). Supervised
  token counts are logged and an empty response mask raises.
  [`generalists.study_b`, `refine`, `probes`]
* Refinement memory: FP32 log-softmax only at response positions, batches
  split into microbatches of 2 with token-weighted gradient accumulation
  (the full-batch gradient, up to BF16 rounding of partial sums) and
  activation checkpointing recomputed under the edited weights.
  [`refine.batch_gradient`]
* Comparators: the anchor; the domain teachers plus Coder-Instruct and
  Math-Instruct; `Qwen/Qwen3-1.7B` as an external reference (thinking off);
  full-rank Task Arithmetic, TIES, DARE-TIES and RegMean of the domain
  teachers (RegMean with each teacher's own input moments), the same atom
  roster as `decoded_teachers_*`; `full_pool_task_arithmetic` over every
  training checkpoint, the same roster as the full decoder (its scale grid
  is the Task Arithmetic grid times constituents / training checkpoints);
  every merge tuned on 80 dev items; static hull sum
  `sum_k w*_k delta_k`, a task-shuffled derangement of `w*` and the
  constant mean of training deltas.
* Every arm is merged as `(W0.float() + delta.float()).to(bfloat16)`,
  exported as one `model.safetensors` and reloaded bit-exactly; all scores
  come from the reloaded file. [`export`]
* One candidate is chosen on dev and frozen; only then does test open, and
  each arm is scored on test once. [`pipeline.run_frozen_evaluation`]

## 7. Panel scoring and the confirmatory test

* Greedy decoding with uniform caps per benchmark: 512 tokens for
  LiveCodeBench, HumanEval, MBPP, MATH-500 and TheoremQA; 384 for GSM8K,
  BBH and IFEval; 192 for MMLU-Pro and ARC-Challenge. `cap_hit_rate` and
  `answer_extraction_rate` are reported per benchmark and arm.
* Generated code runs only in a sandbox with no network, secrets or volumes.
  LiveCodeBench tests are routed per test to stdin/stdout or to the
  functional interface; good and bad canaries on both interfaces must
  behave correctly before any job is graded. [`eval_benchmarks`, `modal_app`]
* Final answers are read from one explicit span and compared exactly.
  GSM8K: `####`, else the last `\boxed{}`, else a `final answer` phrase,
  else the last number; exact rational equality, no tolerance. MATH-500:
  last balanced `\boxed{}` or a `Final Answer:` line, `\frac{a}{b}` read
  as `a/b`, rational equality when both sides are rational, else exact
  normalized string. TheoremQA: boxed or `Answer:` span only; rationals
  exactly or within relative `1e-6`, lists elementwise, booleans and
  options as exact words. BBH: boxed, `Answer:` line or last line; choice
  letters only as `(X)` or a bare letter, boolean words only as whole
  words. [`answers`]
* Confirmatory claim: the frozen candidate beats every comparator except
  the task-shuffled and constant-mean controls and the external reference
  (reported, not tested). Per comparator the p-value is the exact one-sided
  sign test on discordant items, `P(Binomial(wins + losses, 1/2) >= wins)`;
  the claim holds when the largest p-value is below 0.01 and the observed
  gain is positive against every comparator. Cluster-bootstrap 99% and 95%
  intervals (10,000 resamples) are reported and do not enter the decision.
  [`stats.paired_discordance_iut`]
* Two aggregates are reported separately for every arm:
  `ten_benchmark_item_mean` (unweighted over all items, the dev selection
  statistic) and `four_pillar_macro_mean` (code, math, knowledge and chat,
  each the mean of its benchmarks). Neither is the four-pillar table of
  earlier reports. [`eval_benchmarks.aggregate_scores`]

## 8. Compute and billing

* CPU preflight and saved analysis each reserve one 4 vCPU, 8 GiB worker
  for 900 s. Saved analysis reserves no judge or GPU. GPU run: 1 x A100-80GB, 8 vCPU,
  64 GiB, 9,000 s. Code judge: 2 vCPU, 4 GiB, 600 s per call, at most 100
  calls. Worst case about USD 10.7 for a GPU run, reserved against the
  study's sub-cap in the shared billing registry before dispatch when that
  registry exists locally. A failed batch keeps its full reservation.
  Every non-streaming function uses `retries=0`. [`modal_app`]
* Known risk: generation for about 70 panel passes may not fit in 9,000 s.
  The run then fails closed with its reservation retained; raising the
  timeout is a protocol amendment, not a silent change.
