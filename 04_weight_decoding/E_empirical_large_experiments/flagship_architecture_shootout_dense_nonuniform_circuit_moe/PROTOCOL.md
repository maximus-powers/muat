# Architecture comparison protocol

## Questions and separation

Does an activation-based capacity estimate predict the useful logit change
per billion parameters after an edit? At a fixed receiver size, what does
changing the output architecture buy per active operation and resident byte?
Both analyses use real public weights. All open results are descriptive.
AIME is one suite with two annual panels. Report each year separately.

Use the source revisions and public question columns in `sources.json` and
`banks.py`. Screen questions before using any answers for evaluation.
For each synthetic pair, screen the prompt, answer and concatenation against
all 25,471 public questions. Reject any exact or syntax fingerprint match,
any normalized 50-character span, any shared eight-word or eight-token
window in the Qwen, Llama or Mistral tokenizations, or cosine similarity at
least 0.50 by either TF-IDF or MiniLM. Every longer matching window through
length 13 contains an eight-token match. Compare all overlapping MiniLM
windows and use the maximum. Select by construction order within pillar.
Of 1,280 candidates, retain 640. The largest accepted similarities were
0.478834 and 0.499885. The thresholds apply to the synthetic screen.

| Bank | Purpose | Pairs |
|---|---|---:|
| X_fit | Worked examples from four pillars | 256 |
| P_guard | Null-space constraints | 64 |
| P_select | Sweep selection | 64 |
| P_cal | Independent edit response | 64 |
| G_cal | Prose calibration | 128 |
| G_heldout | Sealed prose | 64 |

Seed the public draw with 452026. Remove common headers for comparisons
between public panels. Exclude a confirmation instance if its maximum
MiniLM cosine to the open draw is at least 0.85 or its shared fingerprint
count reaches 25% of the smaller fingerprint set. The public threshold
allows common phrasing within a task. Keep contest collisions together and
put the AIME donor canaries on the open side. Exclude the remaining
canaries from both panels. Remove seven known failing reference programs
from the hard code pool before sampling. Restrict LiveCodeBench to the
February through May 2025 release window. Balance BBH over six subtasks,
Minerva over seven subject areas and MuSR over three subtasks.
The exact IDs and maximum cosines are in `split.json`. These are selected
subsets, so an observed difference need not generalize to an entire suite.

| Task | Open | Sealed |
|---|---:|---:|
| MATH-500 | 24 | 96 |
| AIME 2024 | 10 | 20 |
| AIME 2025 | 10 | 20 |
| Minerva-Math | 21 | 98 |
| LiveCodeBench | 24 | 64 |
| HumanEval+ | 24 | 112 |
| MBPP+ | 24 | 112 |
| BigCodeBench-Hard | 24 | 64 |
| Big-Bench Hard | 24 | 120 |
| MMLU-Pro | 24 | 126 |
| MuSR | 24 | 66 |
| IFEval | 24 | 96 |
| Total | 257 | 994 |

## Donor inclusion

Use the difference of bottom-fifth mean token log probabilities between
each public canary and its renamed twin. Require a finite gap below two
nats in every task, including both AIME years. The gate is a contamination
diagnostic with one pair per task and limited sensitivity. It cannot prove
absence of pretraining leakage. Keep the three 32B and 72B frontier gap
records from the pinned earlier pilot with the identical question hashes.
Recompute the other 22 donor rows before compilation. No frontier model
passed every gate. Never use rejected donors to construct an edit.

The real response signals come from the 0.5B Qwen coder, two 3B GRPO
specialists, Qwen Math 7B, Llama 3.2 3B and Mistral 7B. The 7B merge
controls use Qwen Math and the 7B SFT model. The 3B controls use the GRPO
pair. The same roster applies to every suite. Record exact model commits,
weight hashes, canary hashes and every gap, including rejected rows.

## Family experiment

Measure rank left after the protected keys, covariance spectral headroom
and effective load with BaseFamilySuperpositionHeadroom. Fit the final MLP
readout with a damped minimum-norm solve in the protected null space. Use
the final RMS normalization derivative to request a unit increase in the
first answer logit. Compute residual as mean absolute distance from one
on P_cal. Divide the reduction in residual by billions of parameters.
Require the prose gates in [the analysis plan](ANALYSIS_PLAN.md). Preserve
the original 128-token run and label the common 512-token rerun
exploratory. Use only clean pairs to estimate agreement between the
predicted order and observed gain. A single survivor gives no pair.

## Receiver experiment

For each scale start from Qwen2.5 Instruct. Use the same tokenization,
chat behavior, top-level RoPE base of 1,000,000, window, context, norm
and multi-token generation settings for all arms. Verify receiver fields,
generation bytes and SHA-256 inventory before opening a model. Disable
remote model code.

* **A** fits an in-place final MLP update. Project out protected keys,
  damp the fit Gram matrix by 1% of its mean diagonal and shrink the
  component along EOS by a factor of 33. Use the best clipped donor
  log-likelihood contrast per UTF-8 byte to set the target gain.
* **B1** grows the feed-forward width by 512 with cloning at high load.
  **B2** inserts two identity blocks. **B3** combines 256 extra channels
  with one inserted block. Serializing standard dense models constrains
  width to a common size across layers. Allocation changes which layers
  get the active clones or new blocks.
* For A and B, AdaptiveSweepController attempts up to eight sweeps with
  step sizes 1, 0.7, 0.5 and 0.25. Compare the P_select residual and
  veto any increase in repeated four-grams, perplexity growth above 0.5%
  or absolute EOS drift above one percentage point. A veto can retain the
  initial state. Preserve the entire sequence of guard measurements.
* **C** uses two load-selected sparse layers, a half-gated doubled shared
  trunk, 64 Iwasawa-aligned OBS-SVD micro-experts of width 256 or 512
  and eight null sinks. Map byte-normalized response contrasts into
  receiver logit directions. Train cosine, shrinkage LDA and ridge gates
  analytically on fit keys. Use the ridge gate with the package inverse
  temperature, two-class sink fit and routed ridge readout correction.
  Recompute the second layer under the first layer's live correction.
  This is a single compilation pass. Native top-eight routing can select
  zero through eight real experts. Null slots still cost dispatch work.
* **C+** uses 1,024 width-256 atoms per sparse layer. Fit two 32-key
  tables, score 64 keys and combine the two sets of eight best keys.
  Check probabilities against the exhaustive reference. The product-key
  search is sublinear for fixed k. Native Qwen2MoE materializes the pair
  gate for serving. Runtime and FLOPs here include that full gate.
* Use unmodified mergekit 0.1.5 commands with the saved YAML files.
  Compare TIES, DARE-TIES, DELLA, Model Stock, SLERP and a FrankenMoE
  with a shared receiver and one selected expert out of two.

Measure active forward matrix FLOPs as twice the number of multiply-adds
in attention projections, dense, shared, routed, router and vocabulary
matrices. Exclude variable attention over the prefix, nonlinearities and
normalization. Count all selected slots including sinks. Report BF16
parameter bytes, counting tied embeddings once and excluding KV cache.
The tiers match receiver size. Expansion and extra experts change the
budgets. Use the measured costs when comparing arms.

## Evaluation and stopping

Use lm-eval 0.4.13 sample filters for normalized BBH and MuSR accuracy,
MMLU-Pro exact match, Minerva math verification and strict prompt IFEval.
Use LightEval 0.13.0 native MATH and AIME tasks with pinned question
filters. Use the upstream LiveCodeBench runner at the commit pinned in
`code_tasks.py`. Render the native code prompts and sanitize with upstream
EvalPlus 0.3.1 and BigCodeBench 0.2.5. Run their unmodified evaluation
modules offline with Faker 37.4.0. Require passing hard reference solutions.
Read integer outcomes per item and require both base and plus success for
EvalPlus. Ignore rounded CLI summaries. Use the same batched vLLM
generation path for both stock and all edited code comparisons. Preserve
the initial Hugging Face hard-code smoke results separately.

Use 128 greedy continuations capped at 512 tokens for the common retention
comparison, score EOS before padding and average the duplicate fraction
of token four-grams. Compute teacher-forced perplexity over all noninitial
prose tokens. The sweep veto uses Transformers. The common comparison
uses vLLM 0.14.1 for the standard arms and 0.20.0 for C+. Small changes
across backends can affect greedy paths.

### Backend exception for the product-key architecture

The 1,024 real experts and eight null slots exceed the expert-alignment
limit in the earlier vLLM builds. A 32-token kernel chunk in 0.14.1
still called the unsupported modular alignment routine. Retain the
original checkpoints and record these failures as attempts without
outcomes. Use vLLM 0.20.0 with chunked prefill and a scheduler maximum of
32 batched tokens for C+ generation, retention and code. This makes the
native sparse assignment path available. For LiveCodeBench the adapter
uses the upstream prompt formatter and evaluator and supplies the same
decoding parameters to the vLLM API with that scheduler limit. For
LightEval, use its Transformers backend with a batch size of six because
its pinned vLLM range excludes the newer runtime. The likelihood harness
uses Transformers across all arms. These backend differences preclude
attributing every small score change to architecture alone.

### Descriptive cost comparison

Average the eleven suite rates with equal weights, assigning one half of
the AIME weight to each year. Within each task use the sample variance of
paired item differences divided by sample size. Sum the variances using
squared suite weights and report the square root in percentage points.
The common RAM and FLOP ceilings are 1.00, 1.15 and 2.60 times each
receiver's budget. These summaries were added after preliminary outcomes
and serve only to describe the open comparison.

Require all open item outcomes and the stock admission thresholds in
`ANALYSIS_PLAN.md` before freezing. Precommit the stock confirmation floor
from each open rate with a 3.5 standard error tolerance as specified there.
Preserve both scales and all arms. No selection uses confirmation results.

## Single-use custody

Stage 2 remains sealed. The standing human directive
`88988207-ed6b-428e-923a-8d3985c20ef1` of 2026-12-17T19:28:47Z covers
one confirmation execution for this study after independent pre-claim
review. Its exact scope token is
`human:88988207-ed6b-428e-923a-8d3985c20ef1:flagship_architecture_shootout_dense_nonuniform_circuit_moe_stage2`.
The scope token alone conveys no right to start work. The independent
referee must verify the full frozen evidence and both SHA-256 digests for
`dev_freeze_manifest.json` and `scorer_binding.json` and supply a separate
read-only `/referee/audit.json` with the matching binding, scope,
`independent-pass` status and a false synthetic flag. The development
runner has no path to provision an approval.

Use the locked resilient custody package. Run one nonpreemptible
coordinator with zero retries. Record the claim, execution, worker plan,
dispatch intents and call IDs on the volume. Reattach every recorded
call on reentry. A missing ID after an intent requires reconciliation.
Use isolated nonpreemptible L40S workers sharded by checkpoint and suite
group. Resolve the mount root once, reject symlinks below it and publish
by exclusive creation with fsync. Reject conflicting records. Never
replace committed evidence. Verify a copied export with Python's standard
library and no Git checkout.

The smoke exercise runs a synthetic fixture entirely on an ephemeral
volume. It interrupts the coordinator after dispatch, checks reattachment
and rejects duplicate publication and altered evidence. Its audit and
scores are synthetic and cannot validate a production claim.
