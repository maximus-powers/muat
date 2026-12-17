# Public benchmark protocol

The eleventh suite is Big-Bench Hard from Open LLM Leaderboard v2.
The earlier GPQA Diamond request returned HTTP 403 because
`Idavidrein/gpqa` requires click-through access. The replacement uses
the public `SaylorTwift/bbh` test files and the unmodified
`leaderboard_bbh` group in `lm_eval` 0.4.13. That version lists 24
subtasks. Screen all 24. For each retained subtask use the three supplied examples,
normalized multiple-choice accuracy and weighting by item count.

The other suites are LiveCodeBench, HumanEval+, MBPP+, BigCodeBench-Hard,
MATH-500, AIME, Minerva-Math, MMLU-Pro, MuSR and IFEval. AIME 2024 and
2025 have separate task records. This gives 12 records for 11 suites.
The screen reads public prompt fields, without running a scorer or
constructing a confirmation split.

## Admission

Compare the worked examples with each prompt. Reject exact matches, shared
8 to 13 word spans, shared 8 to 13 token spans, 50-character matches
and matching Python or mathematical syntax trees. Any longer shared
span also contains the shortest window. Check all three distinct tokenizer
files. Require both lexical and semantic cosine below 0.50. For semantic
similarity, mean-pool nonpadding tokens from all-MiniLM-L6-v2, normalize
each embedding and take the maximum across 256-token windows with 32 tokens
of overlap. Preserve failed screens.

The [original screen](results/original_prompt_screen.json) rejected
seven task records. Even after extending the original two templates to
2,048 examples, only 174 remained after the first eleven task records,
before MMLU-Pro. After MMLU-Pro, 31 remained. A replacement generator uses ring-buffer and sensor
indexing problems. The lexical cosine for sensor example 64 reached
0.503537 on MATH-500 and Minerva-Math. Replace it with the next unused
even example, 448, and rescreen all 448 trajectories. No benchmark
questions are removed from the screen.

## Selecting independent questions

Use the public source revisions in [sources.json](pilot/sources.json).
Keep the open IDs fixed. The paired [register](split.json) uses
zero-based positions within each original subtask. The confirmation
draw visits the frozen source order, including the seed-42 contest
shuffle. Cap each subtask at its original open size. Reject canaries,
every MATH-500 problem in Minerva, and matches against all 584 historical,
336 open and 330 retired confirmation items. Apply the original instance
rules only to benchmark comparisons. Require zero exact, eight-word,
eight-token under each of three tokenizers, 50-character and normalized
syntax overlaps, with maximum MiniLM cosine below 0.85. For MBPP+ also
check the complete release prompts against earlier release prompts.

Screen raw questions against worked examples, development prose,
both active retention banks and the spent retention prompts and prose.
Require zero overlap and both lexical and MiniLM cosines below 0.50.
The [audit](results/confirmation_audit.json) records counts, exclusions
and maxima. For BigCodeBench-Hard first exclude failures of the upstream
network-blocked ground-truth check. Require all selected references to
pass a separate check in that image. Retain exact pass@1 from individual
statuses and reject summary differences above 0.001.

The resulting 293 questions include 60 BBH and one AIME 2024 item.
No clean LiveCodeBench or AIME 2025 question remains. Omit both from
confirmation and compute stock floors only for positive sample sizes.

## Panel and donor eligibility

For each Qwen2.5-Instruct receiver (3B and 7B), compare stock, seven
upstream mergekit-yaml 0.1.5 methods (linear, slerp, task_arithmetic,
ties, dare_ties, della and model_stock), and five MUAT variants.

| Variant | Response target |
| --- | --- |
| same_size_champion | Clean same-size donor, reason-3B or math-7B |
| champion | Highest mean log likelihood on 64 selection examples |
| global_convex | Uniform mean of the champion selection pool |
| compiled | Champion plus the 72B minus 32B likelihood contrast |
| r1_only | R1-Distill-Qwen-32B alone |

The selection pool contains the receiver-size code and reasoning donors,
the 7B math donor for the 7B receiver, and R1. The mergekit inputs are
the code donor and clean same-size control with the stock receiver as
base. Copy and verify the stock tokenizer and chat metadata after merging.
Mount the three frontier captures read-only and verify each source file
and capture SHA-256 after reloading the volume.

For each donor and task compare mean log probabilities of the lowest
20% of tokens on a verified canary pair. The [input roster](pilot/policy.py)
includes every donor involved in selection. A cell is eligible precisely
when every input's gap on that task is strictly below 2.0 nats. Record
any other cell as `quarantined_mink` with no scores in either stage.
Treat missing or nonfinite evidence as an error. Quarantine never
removes a different task or changes model selection.

## Scoring and retention

Run both stock models first. Use the pinned public lm_eval, LightEval,
EvalPlus, LiveCodeBench and BigCodeBench task definitions and metrics.
Use native chat templates, greedy decoding and at most 2,048 generated
tokens. Keep LightEval's model cache in a verified private copy.
Execute generated code without network access, with a read-only checkpoint
mount and isolated temporary output. Verify native per-item results and
their hashes before aggregating. Filter historical BBH logs by registered
document ID. Exclude older overlapping IFEval and LightEval slices.

| Open stock floor | Tasks |
| --- | --- |
| 25% | BBH |
| 20% | MATH-500 |
| 15% | MMLU-Pro, MuSR, IFEval, HumanEval+, MBPP+ |
| 10% | Minerva-Math |
| 0% | AIME 2024 and 2025, LiveCodeBench, BigCodeBench-Hard |

A zero floor still requires complete, valid runner output. Use Minerva's
native math_verify score for every arm in both stages. This choice was
made after inspecting the stock format mismatch and before any edited
benchmark run. Preserve the native exact_match vector as a diagnostic.
Use MMLU-Pro exact_match, BBH and MuSR acc_norm, IFEval strict prompt
accuracy, and pass at one on LightEval and code tasks.

Compare 64 natural completions and prose perplexity against the
corresponding stock receiver. Require perplexity ratio at most 1.005,
no increase in token four-gram repetition, EOS rates of at least 0.50
and an EOS loss of at most 0.01. Keep vetoed arms visible as diagnostics.
Report paired wins, losses, ties, the two-sided exact sign test excluding
ties and 2,000 paired bootstrap draws with seed 41017. These are exploratory
comparisons on a small development sample.

## Confirmation

The reserved floor is zero when the stock model solved at most four
open items or when the reserved count is at most 16. Otherwise use
`max(0, min(0.65*p, p - 3.5*sqrt(p*(1-p)/n)))` with open accuracy p
and reserved count n. Require the same panel, eligible cells, checkpoints,
paired identities, stock-first chronology and diagnostic metrics.

The development process can inspect custody but cannot start confirmation.
The [binding](reserved_replay.py) inventories package and scorer files and
the entire development manifest. A future authorized export must include
claim, lock and measurement files under results/stage2 plus a committed
heldout_commitment.sha256 covering their hashes. Offline replay needs
neither Git nor an environment variable. An optional external claim
digest must agree. A partial export fails verification.

## Execution environments

The stock checks use Hugging Face for lm_eval and LightEval accelerate
with batch size one. Grouped evaluation uses the same task definitions
and item IDs, Hugging Face for BBH and MuSR likelihoods, and vLLM for
generation. This backend change can affect near-tied token choices.
Use L40S for grouped language, math and 3B code calls. The 7B code
panel also uses A100-80GB to run independent Hugging Face generators
together. Keep the grouped settings for confirmation. The native
LiveCodeBench 7B context exceeded
the L4 cache, so the successful 7B stock call also used L40S. Preserve
both the unsuccessful attempts and the successful receipts in the
development volume when available. The seven upstream merge methods
use the pinned YAML with CUDA. The 7B TIES sort required L40S memory.

Grouped lm_eval generation caps the context at the smaller of 8,192
and the exported maximum position count. For example, the 7B linear
merge exports 4,096 positions, compared with 32,768 for stock. Preserve
the upstream model configurations while restoring the stock tokenizer
and chat template. The comparisons therefore include differences in
exported configuration and runtime as well as the changes in weights.
They cannot identify which factor caused a retention failure.

## Single-use reserved execution

An independent human must provision an approval digest in
`muat-frozen-vocabulary-track-a-approvals` under the pair
(study reservation key, scorer binding SHA-256). The launcher has no
approval creation path. After approval, `python stage2_cli.py confirm`
prompts without echo for `human:<uuidv4>`. Require a canonical lowercase
RFC 4122 UUIDv4 and hash the full ASCII token, including its prefix.
The detached coordinator
verifies the frozen inventory again, binds the Modal input and call IDs
to the reservation, then commits a lock and checks it after reload.
A second atomic insert consumes the execution before loading any reserved
questions or starting any worker. The marker remains spent on failure.
All functions disable retries. Capture the handle of every submitted
call before waiting for any member of its batch.

The [coordinator](reserved_coordinator.py) requires both reserved stock
panels to pass admission before dispatching edits. Each of the four
worker groups uses at most two single-use L40S containers with a six-hour
timeout. The grouped [language and math adapters](reserved_language.py)
retain native item identities and Minerva's two metrics. LightEval uses
the registered question hashes.
The [code adapters](reserved_code.py) verify upstream release identities
and use exact case statuses. They have read-only access to checkpoints,
no network access and a separate transfer volume. If a slow tokenizer
needs missing vocabulary files, verify the stock tokenizer identity
and copy only matching files into the private model directory.

The retention group measures [held-out retention](reserved_guard.py) on
four new prose passages and 64 new prompts formed by crossing eight
requests with eight activities. The first draft exceeded 0.50 on
prompt similarity. Select replacements using only the question screen,
then repeat the full checks for the final bank. Store each passage's
token log probabilities and every continuation through its first EOS
or token 2,048. Compute pooled token perplexity, EOS fraction and mean
within-continuation repetition of four-token windows before EOS.
Apply the development retention thresholds again relative to reserved
stock. Report both gates separately. A confirmation pass cannot overturn
a development veto.

On authorized completion export just claim.json, lock.json and
measurements.json under results/stage2 and the independent
heldout_commitment.sha256 beside the scorer. Preserve the original
receipts, launch IDs and raw artifacts on the volume. Offline replay
also verifies the held-out retention calculations and each task's
association with the worker and frozen checkpoint.
