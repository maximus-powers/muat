# Analysis protocol

Fixed before any GPU run. Every rule below is enforced in code; the module
that enforces it is named in brackets.

## 1. Checkpoints

* Pool: the 34 `chat_instruct_compatible` checkpoints in
  `qwen2p5_1p5b_models.json`, each pinned to its 40-character commit. The
  anchor `W0` is `Qwen/Qwen2.5-1.5B-Instruct`. The 8 `base_completion` and 3
  `long_cot_think_tagged` checkpoints never enter target synthesis.
  [`census.py`, `runner.py`]
* In-container screen at layer 14 on all seven linear roles: a checkpoint
  whose delta is below `1e-6` relative norm everywhere is a numerical clone;
  one whose top-64 singular values hold more than 99.9% of the energy on
  every matrix is a merged low-rank delta. Both are dropped before fitting.
  [`operators.delta_screen`]
* Splits: whole lineage groups (Hub namespace; official Qwen repos grouped
  by family) go to train, val or test at 60/20/20 by checkpoint count, with
  a seeded order. Coder-Instruct and Math-Instruct are pinned to train.
  [`splits.assign_lineage_splits`]

## 2. Prompt sets

* Test panel reserved first: 64 items per benchmark from ten benchmarks,
  after removing items exposed in earlier evaluations (by item id) and any
  replication slice (by normalized prompt digest). Dev (32 per benchmark)
  is drawn from the remainder and also excludes test prompt digests. Only
  digests of the reserved panel are recorded in the report.
  [`eval_benchmarks.reserve_panel`]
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
  `tau in {0.5, 1, 2}`, solved by FP64 Cholesky. Vectors use raw deltas.
  [`operators.protected_factor`, `weightspace.AtomSource`]
* All decoder fitting and diagnostics use per-tensor inner products under
  `<A, B>_S = tr(A S_pool B^T)`, collected once per dictionary.
  [`weightspace.build_gram_bank`]

## 4. Decoder and the anti-collapse gate

* `dW_g(b) = sum_k alpha_{g,k}(b) E_{g,k}`, `alpha_g(b) = A_g (b / s)`, one map
  per tensor (layer and role aware), no bias, frozen positive scale `s` held
  as a buffer. `b = 0` gives exactly the anchor. [`decoder.ZeroOriginDecoder`]
* Closed-form ridge initialisation from each training target's metric
  projection onto the atom span; ridge `lam in {1e-3, 1e-2, 1e-1, 1}` chosen
  on val checkpoints. [`decoder.fit_ridge_decoder`, `runner.fit_and_gate`]
* Gate, computed before any benchmark is scored, with
  `M_ij = cos_S(dW_hat(b_i), dW_j)` aggregated over all decoded tensors:
  1. mean `M_ii > 0` in sample and on held-out checkpoints;
  2. `M_ii` beats deranged targets `M_{i,pi(i)}` and shuffled conditions
     `M_{pi(i),i}` at `p < 0.01`, with at least 2,000 permutations of whole
     checkpoints that never pair a checkpoint with its own lineage group;
  3. held-out normalized action error below the no-op (1.0) and below the
     training-mean delta;
  4. mean off-diagonal cosine between decoded outputs below 0.99.
  Arms whose dictionary fails the gate keep their dev scores in the report
  but cannot be frozen. [`decoder.anti_collapse_gate`, `stats`]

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

## 6. Study B: generalist synthesis

* Target behavior `b*`: for each domain, the probe coordinates of the
  training checkpoint with the highest mean coordinate in that domain.
  Convex weights `w* = argmin_{w in simplex} ||B w - b*||`.
  [`decoder.routed_target_behavior`, `decoder.simplex_least_squares`]
* Candidates: closed-form decoded models for the dense dictionary and for
  the protected dictionary with the best gate result, and each refined for
  400 Adam steps on fit prompts only (routed best-teacher KL plus 0.5 x
  anchor-retention KL, response tokens only, top-64 teacher caches, top-8
  atoms per tensor trainable, the rest frozen). Supervised token counts are
  logged and an empty response mask raises. [`refine`, `probes`]
* Comparators: the anchor; the domain teachers plus Coder-Instruct and
  Math-Instruct; `Qwen/Qwen3-1.7B` as an external reference (thinking off);
  full-rank Task Arithmetic, TIES, DARE-TIES and RegMean of the domain
  teachers (RegMean with each teacher's own input moments), each tuned on 80
  dev items; static hull sum `sum_k w*_k delta_k`, a task-shuffled
  derangement of `w*` and the constant mean of training deltas.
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
* Confirmatory claim: the frozen candidate beats every comparator except
  the task-shuffled and constant-mean controls and the external reference
  (reported, not tested), under a 99% paired bootstrap intersection-union
  test with item-level clusters (10,000 resamples, IUT `p < 0.01`).
  [`stats.paired_bootstrap_iut`]

## 8. Compute and billing

* CPU preflight: 4 vCPU, 8 GiB, 900 s. GPU run: 1 x A100-80GB, 8 vCPU,
  64 GiB, 9,000 s. Code judge: 2 vCPU, 4 GiB, 600 s per call, at most 100
  calls. Worst case about USD 10.7 for a GPU run, reserved against the
  study's sub-cap in the shared billing registry before dispatch; a failed
  batch keeps its full reservation. `retries=0` on every non-streaming
  function. [`modal_app`]
* Known risk: generation for about 70 panel passes may not fit in 9,000 s.
  The run then fails closed with its reservation retained; raising the
  timeout is a protocol amendment, not a silent change.
