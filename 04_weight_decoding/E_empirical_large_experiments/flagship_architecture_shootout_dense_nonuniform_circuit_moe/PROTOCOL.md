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
Of 1,216 candidates, retain 640. The largest accepted similarities were
0.478834 and 0.499885. The thresholds apply to the synthetic screen.

| Bank | Purpose | Pairs |
|---|---|---:|
| X_fit | Worked examples from four pillars | 256 |
| P_guard | Null-space constraints | 64 |
| P_select | Sweep selection | 64 |
| P_cal | Independent edit response | 64 |
| G_cal | Prose calibration | 128 |
| G_heldout | Sealed prose | 64 |

Use independently written prompts and continuations for sealed prose.
For each of the 64 items, test the prompt, continuation and joined text
against all 576 development pairs, both versions of each donor canary
and every benchmark question. Compare all 2,016 distinct prose pairs,
excluding only comparisons between views of the same item. Reject a
shared identifier or any hard match above. Require both similarities
below 0.50 for every comparison. Fit TF-IDF separately on the raw
questions and on the stripped instances and report the larger maximum.
The [screening record](screen.json) includes these maxima and the
largest MiniLM similarity across both views. Keep the original draw
fixed when checking the prose.

Keep the original 257 open questions fixed by their joint ID digest.
Use only question fields for the confirmation draw. Exclude open IDs,
donor canary IDs, duplicate MATH-500 questions in Minerva, seven known
failing hard code references and BBH subtasks outside the six registered
ones. Restrict LiveCodeBench to February through May 2025. The candidate
column below counts the remaining rows before comparing their content.

Compare the instance text from `instances.strip` on both sides. Remove
shared instructions, option labels, code import and signature framing
and blank lines. Keep substantive answer choices. For LiveCodeBench use
the problem statement preceding the input format or first example.
Repeated constraints, sample I/O and starter code in the appendix are
outside this comparison. Evaluation uses the original unmodified rows.

Reject any shared normalized text, syntax fingerprint, normalized
50-character span, eight-word sequence or eight-token sequence in any
of the three tokenizers. The reference set contains all open questions,
both members of the twelve donor canary pairs, and prompts, replies and
joined texts from all 640 retained synthetic pairs. Fit sublinear-TF
TF-IDF on all 25,471 instance texts. Require maximum cosine below
0.50 against the full reference set. Take the maximum MiniLM cosine
over overlapping windows with the same encoder revision and pooling
as the bank screen. Require less than 0.85 against public references
and less than 0.50 against synthetic references. The selected maxima
were 0.493169 for TF-IDF, 0.839699 for public MiniLM and 0.499264
for synthetic MiniLM. No hard match survived.

Shuffle survivors with seed 452026 in source order within each stratum.
Use the original target or all survivors if fewer remain. Balance BBH
over six subtasks, Minerva over seven subject areas and MuSR over three.
All remaining AIME items passed. HumanEval+ and LiveCodeBench have
fewer observations than planned and correspondingly less precision.
Use 79 and 45 respectively for their confirmation rates. The two
receiver floors for every row use the exact sealed denominator and the
unchanged 3.5 standard error rule in [the analysis plan](ANALYSIS_PLAN.md).
The IDs, stratum counts and original draw maxima are in `split.json`.
Rechecking the same questions against the independent retention prose
changed three task maxima for MiniLM against synthetic texts. They are
0.386979 for AIME 2025, 0.421592 for BBH and 0.462818 for MMLU-Pro.
The overall maxima above are unchanged.
These subsets need not represent their full suites.

| Task | Open | Candidates | Clean | Sealed |
|---|---:|---:|---:|---:|
| MATH-500 | 24 | 475 | 362 | 96 |
| AIME 2024 | 10 | 20 | 20 | 20 |
| AIME 2025 | 10 | 20 | 20 | 20 |
| Minerva-Math | 21 | 4,478 | 3,436 | 98 |
| LiveCodeBench | 24 | 106 | 45 | 45 |
| HumanEval+ | 24 | 139 | 79 | 79 |
| MBPP+ | 24 | 353 | 319 | 112 |
| BigCodeBench-Hard | 24 | 116 | 68 | 64 |
| Big-Bench Hard | 24 | 1,341 | 1,152 | 120 |
| MMLU-Pro | 24 | 12,007 | 11,518 | 126 |
| MuSR | 24 | 731 | 421 | 66 |
| IFEval | 24 | 516 | 411 | 96 |
| Total | 257 | 20,302 | 17,851 | 942 |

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

The first attempt failed during task discovery. LightEval 0.13.0
looked for `tinyBenchmarks.pkl` beside its task module and tried to
download it from GitHub. With `block_network=True`, name resolution
failed. The run stopped with zero commitments. No held-out scores
were inspected. This change preserves all checkpoints, open evaluations,
splits, prompts, token limits, metrics and decision rules.

Keep the original token, binding, claim, plan and prepared inputs at
the volume root and the original freeze under `/cache/stage1/frozen`.
Check only the reservation metadata and the absence of a commitment.
The active ledger and prepared inputs use `/cache/stage2_v2`.
The new source mirror is `/cache/stage1/frozen_v2` and its `heldout`
directory is the only destination for the new export. The ledger keys
tokens by directive UUID, so each scope needs its own directory.

Stage 2 remains sealed under the new scope. The standing human directive
`88988207-ed6b-428e-923a-8d3985c20ef1` of 2026-12-17T19:28:47Z covers
one confirmation execution for this study after independent
review. Its exact scope token is
`human:88988207-ed6b-428e-923a-8d3985c20ef1:flagship_architecture_shootout_dense_nonuniform_circuit_moe_stage2_v2`.
The scope token alone conveys no right to start work. The independent
referee must verify the full frozen evidence and both SHA-256 digests for
`dev_freeze_manifest.json` and `scorer_binding.json` and supply a separate
read-only `/referee/audit.json` with the matching binding, scope,
`independent-pass` status and a false synthetic flag. The development
runner has no path to provision an approval.

The read-only command `python confirmation.py --preflight` checks the
local binding against the frozen volume, verifies the package and bank
hashes and every checkpoint inventory, checks that every shard exists
and materializes all inputs into temporary space. It verifies native
dataset caches, Punkt data, row maps and selected code subsets against
`confirmation_inputs.json`. Workers also hash every checkpoint file
before use. Launch only after independent approval, with the exact scope
above in `TOKEN` and the separate audit volume in `REFEREE_VOLUME`.

```sh
python confirmation.py --register-and-confirm --token "$TOKEN" --referee-volume "$REFEREE_VOLUME"
```

After validating the audit, prepare and verify immutable inputs outside
the ledger before reserving the token. On reentry verify and reuse the
staged files. Workers run offline with the interpreter's own executable
directory first on PATH. Preserve native EvalPlus base and plus statuses
and hard code statuses. Accept only `pass`, `fail` and `timeout` and
count success only when every required status passes.

Build workers with a SHA-256 verified copy of the pickle, NLTK data
and cached cl100k_base and o200k_base encodings wherever tiktoken is
installed. Link the pickle into LightEval's package and each private
working directory. Disable Hub, datasets and Transformers network
access. Each worker reads its authenticated inputs from the read-only
mount and extracts any language cache into a temporary directory.

Before freezing, require `python smoke_workers.py` to complete on all
nine evaluation images with networking blocked. Check one open or
synthetic item per call, including native grading, without mounting
the study volume on the workers. Use
`python confirmation.py --check-registration` to
register the 13 L40S functions and one CPU coordinator with empty ephemeral
volumes. This checks the real Modal definitions without invoking them.

The locked ledger records the nonpreemptible CPU coordinator policy.
Give that coordinator 14,400 seconds. Dispatch the 196 checkpoint and
suite groups to isolated, preemptible L40S workers with 7,200 seconds
per call. Set retries to zero for both roles. Record the claim, execution,
worker plan, dispatch intents and call IDs on the volume. Reattach every
recorded call on reentry. A missing ID after an intent requires
reconciliation. Never resubmit a preempted call under the same intent.
Resolve the mount root once, reject symlinks below it and publish
by exclusive creation with fsync. Reject conflicting records. Never
replace committed evidence. Verify a copied export with Python's standard
library and no Git checkout.

After a completed run, `python confirmation.py --export DEST` verifies
and copies the export to a new directory. Use `python -S score_frozen.py`
there for independent replay.

The command `python confirmation.py --smoke-ephemeral` uses a synthetic
fixture on a new ephemeral volume. A download fault must leave no token,
binding, plan, intent or worker call. The exercise then interrupts the
coordinator after dispatch, checks reattachment, replays a copied export
and rejects duplicate publication and altered evidence. Its audit and
scores are synthetic and cannot validate a production claim.
