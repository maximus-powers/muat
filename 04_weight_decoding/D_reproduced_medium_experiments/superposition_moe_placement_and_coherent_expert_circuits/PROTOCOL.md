# Placement and coherent routing

The two receivers are the Qwen2.5 1.5B and 3B instruction checkpoints.
Use the revisions in assets.py. No training. The primary responses are
paired changes in exact item success on each of six open suites. Check
both stock models before interpreting changes. Require positive accuracy
p at least 3.5 times the binomial standard error sqrt(p(1-p)/n) in every
cell. Do not replace failed items or change the floor after inspecting
scores. Score only original public prompts, never the screening twins.
A canary gap over 2 nats in the least likely fifth excludes that donor
on that suite. The screen is a diagnostic with limited coverage.

Generate greedily with native chat templates. Use 2048 tokens for
generation and 512 for natural-stop summaries. Use LightEval task
prompts and metrics for MATH-500 and GSM8K, lm-eval normalized accuracy
on ARC-Challenge and strict prompt success on IFEval. Count each
EvalPlus generation only if it passes base and extended tests. Report
natural EOS, duplicate token four-gram fraction and pooled prose
perplexity over 128 calibration examples per measurement. The 64
reserved examples per suite, 64 summaries and 64 passages remain sealed.

The factorial crosses two atom widths (256 and 512), six placements
(high, low, all, masks 4401, 4402 and 4403), three compilation policies
(independent, live and momentum with gamma 0.5) and three compute
policies (two-class sink, fixed and random). At half depth allocate 40
real and eight sink experts per sparse layer. At full depth allocate 16
real and eight sink experts. This matches expert storage at each width,
including sinks. Report active expert FLOPs separately from physical
execution. Native zero experts can still consume kernel work.

## Separate stock diagnostic

After 8/24 on 1.5B IFEval fell below the specified floor, predeclare one
additional check of both receivers on 64 disjoint public IFEval prompts.
Keep the original 24 unchanged. Seed 4487 orders the remaining candidates.
Exclude the initial open, canary and reserved banks including overlap on
normalized strings, syntax trees, word and token windows, character spans
and 0.85 lexical or semantic similarity. Apply the same threshold and
scorer once. Report both panels separately regardless of the outcome.
The diagnostic cannot retroactively validate the original comparison.

## Inputs and split

The public bank contains 500 MATH questions, 1,319 GSM8K questions,
1,172 ARC challenges with choices, 541 IFEval prompts and 164 and 378
EvalPlus tasks. The first pass uses prompts only. The canary register in
[pools.py](pools.py) reserves one prompt per suite and reversibly renames
one entity. Never score those prompts. The public releases, revision IDs
and raw EvalPlus digests are in [assets.py](assets.py) and the register.

Screen non-benchmark trajectories and separate WikiText-2 paragraphs
against **all** 4,074 prompts. Reject normalized exact or syntax-tree
matches, shared 50-character windows and shared 8-grams using words,
MiniLM, Qwen and the reasoning donor tokenizer. This shorter window
also catches any shared contiguous 9- to 13-gram. Require word unigram
and bigram TF-IDF cosine and overlapping-window MiniLM cosine below 0.50.
Mean pool each 256-token window with 32 tokens shared between adjacent
windows. Keep the maximum window score. The measurements in
[screen.json](screen.json) include rejected candidates.

Use 16 fit and eight selection trajectories for each of four skills.
Use separate mathematical parity and tiling arguments, circular and
stack traces, implication and disjunction reasoning, and ordering and
filtering constraints. These narrow synthetic tasks do not represent
the full range of reasoning in the benchmarks. Preserve whole examples
and the order of four consecutive reasoning tokens per example.
Calibration and reserved text each use mutually disjoint sets of
summary prompts and prose passages.

Randomly order the public pool with seed 4419. A preliminary draw left
only 34 eligible HumanEval+ items. Before inference, prioritize rare
prompt fingerprints on the three template-heavy suites to keep enough
independent items. Hold the 24 open IDs fixed. Exclude shared canaries,
spans, syntax and instances with lexical or semantic similarity at least
0.85 to the open or canary bank. Keep 64 reserved prompts per suite.
This is an overlap-constrained convenience sample. It does not estimate
the accuracy of the full benchmark under simple random sampling.

## Model construction

The first four specialists each failed at least one canary. Retain their
raw token log probabilities in evidence. Select the four additional
checkpoints passing every suite. No held-out answer, benchmark outcome
or score enters this step. One canary per suite has low sensitivity.

At matching relative depths, use cosine affinity between centered donor
MLP responses on aligned trajectory rows. Exclude all four positions of
a query's own trajectory. Apply softmax with inverse temperature 8 and
interpolate receiver MLP outputs in receiver coordinates. The difference
from the unedited output defines each functional response delta. This
transfers relative similarities across widths and tokenizers. Token
offsets need not be semantically identical.

Rank layers by the mean squared off-diagonal cosine of normalized MLP
inputs with unit leverage. The full-depth and half-depth designs each
store 24 times the dense depth in expert slots, including the eight
null slots per sparse layer. Shared gating adds one vector per sparse
layer outside this match. Construct 64 OBS-weighted dictionary atoms and
assign equal slot counts per donor by maximum absolute coefficient.
Each gate regresses on skill membership and within-skill atom response
energy. A preliminary tied-logit pilot produced zero fit churn by
construction. Its files in the separate circuits directory are excluded.

Independent fits use unedited inputs. Live fits replay the causal
receiver, including earlier routed corrections, for every subsequent
block. Fit the joint routed readout at damping 0.01 against 10% of
the pillar residual. The momentum condition smooths the logit vector
with equal previous and current weights and resets on each forward.
The shared path uses a zero gate and doubles the dense output
projection to cancel the resulting sigmoid factor of one half.
Check those projections against stock and require every sink projection
to be zero. Record the number of nonzero atoms per layer separately
from nominal capacity and the number of selected experts.
The two-class calibrator distinguishes early prefix tokens from
reasoning tokens. Evaluate generalization to calibration dialogue and
to held-aside reasoning rows separately. Keep norm_topk_prob false.

For the fixed control, allocate the nearest total integer number of
active atoms across layers by largest remainders using the dialogue
histogram. The random control independently draws k from each layer's
dialogue histogram, matching in expectation. Both reuse identical
expert weights. The two runtime controls and the momentum bus require
a model-worker hook. The unmodified native checkpoint alone implements
memoryless sink routing. Each checkpoint is checked in native
Transformers before evaluation with vLLM. Generation uses the same
greedy settings and upstream task APIs throughout. Keep the native
generation config including both EOS IDs in each export.

Report top-choice mutual information in nats averaged across adjacent
sparse depths, collapsing sinks to one category. Churn counts changes
between consecutive tokens within each four-token reasoning segment.
Count six FLOPs per active SwiGLU input-output wire pair. This is the
incremental nonzero expert cost, excluding the dense trunk, attention,
router and zero kernels. No latency or speedup claim follows from it.

The selection diagnostic tests one full sweep versus the identity
using AdaptiveSweepController. Its residual is the fraction of unfilled
specialist slots on selection trajectories. Only the full update and
identity are available. Other step sizes return identity. Apply the
package perplexity, repetition and EOS guards to the calibration bank.
This diagnostic never removes a factorial cell or selects on a
benchmark. All open comparisons are exploratory, particularly given
the initial 1.5B IFEval floor miss.

## Single-use confirmation contract

Standing directive 88988207-ed6b-428e-923a-8d3985c20ef1 of
2026-12-17T19:28:47Z is scoped to the following token.

`human:88988207-ed6b-428e-923a-8d3985c20ef1:superposition_moe_placement_and_coherent_expert_circuits_stage2`

The coordinator requires a completed development freeze and an independent
pre-claim referee pass bound to the exact SHA-256 of both
`dev_freeze_manifest.json` and `scorer_binding.json`. Supply the decision
through the separate read-only referee registry. The token on its own
cannot open scoring. The audit is an external trust boundary. The study
does not create production approvals during development.

Use the package ledger for the ordered worker plan, exclusive token,
binding, intent and call records. Run the CPU coordinator and CPU code judge
with nonpreemptible=True and retries=0. GPU functions use
nonpreemptible=False and retries=0. Modal supports nonpreemptible
execution on CPU only. The package ledger's options record describes
the coordinator policy. Explicit GPU settings in remote.py govern
generation. The GPU worker first publishes a durable dispatch marker.
A restart after that point fails closed and requires reconciliation.
Registration preflight creates all three actual function definitions
with temporary volumes and returns the app ID without invoking them.
Each L40S container handles one
checkpoint and one suite, has a read-only cache and publishes to a
separate spool. Code execution runs without network or volume mounts.
Resolve only the two mount roots. Publish with exclusive file creation,
fsync and read-back. An intent lacking a call ID blocks automatic
redispatch. A restarted coordinator hydrates the recorded call handles
before checking their IDs. Existing records must be byte-identical.

A synthetic fixture uses separate ephemeral volumes and a distinct
scope. It tests exclusive publication, call reattachment, offline replay
and tamper rejection. It has no authority over the production ledger.
