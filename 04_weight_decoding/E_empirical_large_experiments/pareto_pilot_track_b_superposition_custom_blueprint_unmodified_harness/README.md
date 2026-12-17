# Can targeted block growth improve accuracy per parameter?

The development comparison uses two unmodified Qwen2.5 Instruct models,
seven full-model [mergekit configurations](mergekit) and five blueprints.
The [protocol](PROTOCOL.md) separates benchmark eligibility from calibration
retention. Confirmation remains sealed. These small, selected open samples
cannot establish a general improvement.

## What is comparable

Each row uses the same admitted documents per task. The 11 suites have
12 task records because AIME 2024 and 2025 are reported separately.
LiveCodeBench (LCB) and BigCodeBench-Hard (BCB-Hard) use pass@1. IFEval
uses strict prompt accuracy. Minerva uses the upstream `math_verify`
metric. Its literal `exact_match` gave 2/56 and 0/56 on 1.5B and 3B stock
where `math_verify` gave 21/56 and 29/56 on the same responses. We chose
the primary metric after seeing these stock results and before scoring
any edited checkpoint. Both metrics are retained for confirmation.

The [capture hashes](results/donor_captures.json) bind 320 response
likelihoods per donor. The [donor records](results/development_runs.json) give the Min-K gaps.
Every small donor passed every task. R1-Distill-Qwen-32B reached 2.478
nats on IFEval. Qwen2.5-32B reached 3.687 on MATH-500 and 2.342 on
Minerva, and Qwen2.5-72B reached 3.212 on Minerva. At the two-nat cutoff
these inputs exclude IFEval from the R1-only, champion, global convex
and compiled rows. The compiled row also excludes MATH-500 and Minerva.
An excluded cell has no score and must never be counted as a zero.

Both champion selectors chose the code donor. Their entire checkpoint
inventories, perplexity and rollout statistics match. The frontier
selector reuses the local selector's responses on their common tasks.
Its input roster still excludes IFEval. These two rows represent one
model and cannot count as independent evidence.

The original 2,013,229,568-parameter same-size donor control finished
63/64 rollouts naturally versus 64/64 for stock. Its 1.56 percentage
point loss exceeds the one-point tolerance. Its frozen verdict is
`calibration_retention_passed: false`. All eligible rows are measured
regardless of retention. A benchmark gain cannot reverse a failed guard.

## Open results

Both stock models cleared all seven admission floors. The
[development manifest](dev_freeze_manifest.json) records all 162 eligible
arm and task combinations, including 11 shared measurements. Six cells
were excluded. The [scorer binding](scorer_binding.json) pins the manifest,
source files, split evidence and all 102 workspace package sources.

The same-size donor blueprint solved six of eight MATH-500 questions
against three for 1.5B stock. It gained three and lost none on matched
questions (two-sided exact sign test p = 0.25). It tied stock on BBH
and MuSR with 30% more stored parameters. On Minerva and MMLU-Pro it
answered two and three fewer questions correctly. The small samples,
multiple comparisons and failed stop-rate guard preclude a claim of
general improvement. Global convex and compiled passed calibration,
but their donor exclusions limit comparisons to shared clean tasks.

None of the seven full-model merges stopped naturally in 64 rollouts.
Their high perplexities and low task accuracies describe these particular
donors and configurations. They do not establish how the merge methods
would perform with different inputs or tuning.

The earlier stock observations remain available as [historical diagnostics](results/development_runs.json).
They used 192 BBH items and an overlapping IFEval slice. The clean panel
uses 80 of those BBH records and a replacement IFEval slice. MuSR reuses
all 24 original items. Historical LightEval prefixes stay outside the
certified panel.

### Correct answers on the open split

| Checkpoint | BBH | MuSR | IFEval | MMLU-Pro | Minerva | MATH-500 | AIME 24 | AIME 25 | HumanEval+ | MBPP+ | LCB | BCB-Hard |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.5B stock | 45/80 | 8/24 | 2/8 | 44/112 | 21/56 | 3/8 | 1/8 | 0/8 | 3/8 | 3/8 | 0/8 | 0/8 |
| 3B stock | 39/80 | 7/24 | 4/8 | 49/112 | 29/56 | 5/8 | 0/8 | 0/8 | 5/8 | 3/8 | 4/8 | 2/8 |
| linear | 32/80 | 7/24 | 1/8 | 5/112 | 1/56 | 0/8 | 0/8 | 0/8 | 1/8 | 0/8 | 0/8 | 0/8 |
| slerp | 32/80 | 5/24 | 1/8 | 3/112 | 2/56 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| task arithmetic | 32/80 | 7/24 | 1/8 | 6/112 | 1/56 | 1/8 | 0/8 | 0/8 | 1/8 | 0/8 | 0/8 | 0/8 |
| ties | 34/80 | 7/24 | 1/8 | 0/112 | 1/56 | 1/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| dare ties | 27/80 | 9/24 | 2/8 | 0/112 | 0/56 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| della | 26/80 | 10/24 | 1/8 | 0/112 | 1/56 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| model stock | 24/80 | 7/24 | 0/8 | 0/112 | 0/56 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| same size champion | 45/80 | 8/24 | 3/8 | 41/112 | 19/56 | 6/8 | 0/8 | 0/8 | 2/8 | 2/8 | 0/8 | 0/8 |
| r1 only | 45/80 | 8/24 | excluded | 39/112 | 20/56 | 5/8 | 0/8 | 0/8 | 3/8 | 2/8 | 0/8 | 0/8 |
| champion | 45/80 | 8/24 | excluded | 41/112 | 19/56 | 6/8 | 0/8 | 0/8 | 2/8 | 2/8 | 0/8 | 0/8 |
| global convex | 45/80 | 8/24 | excluded | 40/112 | 21/56 | 5/8 | 0/8 | 0/8 | 3/8 | 2/8 | 0/8 | 0/8 |
| compiled | 45/80 | 8/24 | excluded | 39/112 | excluded | excluded | 0/8 | 0/8 | 3/8 | 2/8 | 0/8 | 0/8 |

### Accuracy in percentage points per billion parameters

| Checkpoint | BBH | MuSR | IFEval | MMLU-Pro | Minerva | MATH-500 | AIME 24 | AIME 25 | HumanEval+ | MBPP+ | LCB | BCB-Hard |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.5B stock | 36.44 | 21.59 | 16.19 | 25.45 | 24.29 | 24.29 | 8.10 | 0.00 | 24.29 | 24.29 | 0.00 | 0.00 |
| 3B stock | 15.80 | 9.45 | 16.20 | 14.18 | 16.78 | 20.25 | 0.00 | 0.00 | 20.25 | 12.15 | 16.20 | 8.10 |
| linear | 25.91 | 18.89 | 8.10 | 2.89 | 1.16 | 0.00 | 0.00 | 0.00 | 8.10 | 0.00 | 0.00 | 0.00 |
| slerp | 25.91 | 13.50 | 8.10 | 1.74 | 2.31 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| task arithmetic | 25.91 | 18.89 | 8.10 | 3.47 | 1.16 | 8.10 | 0.00 | 0.00 | 8.10 | 0.00 | 0.00 | 0.00 |
| ties | 27.53 | 18.89 | 8.10 | 0.00 | 1.16 | 8.10 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| dare ties | 21.86 | 24.29 | 16.19 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| della | 21.05 | 26.99 | 8.10 | 0.00 | 1.16 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| model stock | 19.43 | 18.89 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| same size champion | 27.94 | 16.56 | 18.63 | 18.18 | 16.85 | 37.25 | 0.00 | 0.00 | 12.42 | 12.42 | 0.00 | 0.00 |
| r1 only | 27.94 | 16.56 | excluded | 17.30 | 17.74 | 31.04 | 0.00 | 0.00 | 18.63 | 12.42 | 0.00 | 0.00 |
| champion | 27.94 | 16.56 | excluded | 18.18 | 16.85 | 37.25 | 0.00 | 0.00 | 12.42 | 12.42 | 0.00 | 0.00 |
| global convex | 27.94 | 16.56 | excluded | 17.74 | 18.63 | 31.04 | 0.00 | 0.00 | 18.63 | 12.42 | 0.00 | 0.00 |
| compiled | 27.94 | 16.56 | excluded | 17.30 | excluded | excluded | 0.00 | 0.00 | 18.63 | 12.42 | 0.00 | 0.00 |

### Calibration and diagnostic scores

| Checkpoint | Parameters | Perplexity | Natural EOS | Repeated 4-grams | Retention | Minerva literal match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.5B stock | 1,543,714,304 | 40.109 | 64/64 | 22.26% | pass | 2/56 |
| 3B stock | 3,085,938,688 | 32.814 | 64/64 | 19.95% | pass | 0/56 |
| linear | 1,543,714,304 | 767.143 | 0/64 | 89.28% | fail | 0/56 |
| slerp | 1,543,714,304 | 959.756 | 0/64 | 89.20% | fail | 0/56 |
| task arithmetic | 1,543,714,304 | 762.176 | 0/64 | 89.54% | fail | 0/56 |
| ties | 1,543,714,304 | 654,443.500 | 0/64 | 0.11% | fail | 0/56 |
| dare ties | 1,543,714,304 | 14,025,779.000 | 0/64 | 8.37% | fail | 0/56 |
| della | 1,543,714,304 | 14,445,959,168.000 | 0/64 | 0.00% | fail | 0/56 |
| model stock | 1,543,714,304 | 9,621,674.000 | 0/64 | 93.46% | fail | 0/56 |
| same size champion | 2,013,229,568 | 40.015 | 63/64 | 21.52% | fail | 7/56 |
| r1 only | 2,013,229,568 | 39.935 | 63/64 | 19.59% | fail | 7/56 |
| champion | 2,013,229,568 | 40.015 | 63/64 | 21.52% | fail | 7/56 |
| global convex | 2,013,229,568 | 39.906 | 64/64 | 20.23% | pass | 8/56 |
| compiled | 2,013,229,568 | 39.939 | 64/64 | 18.99% | pass | excluded |

## Split and overlap checks

The [worked-example screen](results/prompt_screen.json) covers 25,471
prompts. Maximum dense cosine was below 0.50. The
[earlier screen](results/original_prompt_screen.json) failed seven tasks.

Both tracks use the same [confirmation items](split.json) and
[question audit](results/confirmation_audit.json). The original split is
retired for confirmation. All 336 development items remain fixed. The
new draw excludes those items, all 330 previously reserved questions,
584 historical questions and the screening canaries. Minerva also
excludes every MATH-500 problem. We checked the raw questions against
448 worked examples, the four development perplexity passages, the
spent 64 rollout prompts and four passages, and both active retention
banks. The thresholds are 0.50 for lexical and MiniLM cosine against
these banks and 0.85 for MiniLM between benchmark panels. No exact,
eight-word, eight-token, 50-character or normalized syntax match survived
the cross-panel checks. Only the comparison removes fixed scaffolding.

The 293 reserved items cover ten of the eleven suites. After removing
prior IDs and the canary, all 114 remaining LiveCodeBench problems in
the pinned time window and all 19 remaining AIME 2025 problems shared
a prohibited feature. Neither task receives a score or a stock floor.
AIME 2024 has only one item, so it cannot support a reliable estimate.
The development results still include both omitted tasks.

| Task | Open | Reserved |
| --- | ---: | ---: |
| BBH | 80 | 60 |
| MuSR | 24 | 24 |
| IFEval | 8 | 8 |
| MMLU-Pro | 112 | 112 |
| Minerva | 56 | 56 |
| MATH-500 | 8 | 8 |
| AIME 2024 | 8 | 1 |
| AIME 2025 | 8 | 0 |
| HumanEval+ | 8 | 8 |
| MBPP+ | 8 | 8 |
| LiveCodeBench | 8 | 0 |
| BigCodeBench-Hard | 8 | 8 |

The [offline reference check](results/hard_references.json) reproduced
two failures on the retired Hard subset. Both tests import Faker.
After adding pinned reference dependencies, all eight old references
and all eight new ones passed in separate network-blocked CPU checks.
Of 148 Hard references, 141 passed BigCodeBench 0.2.5 offline. We
excluded all seven failures before confirming the subset. Item statuses determine pass@1. The summary
must agree within 0.001. No open responses or scores were regenerated.

The historical MBPP+ release audit found a shared wrapper between
open index 6 and retired index 16. The new comparison also checks the
complete EvalPlus prompts, including wrappers and assertions, against
both earlier sets. Scoring always uses the upstream prompts.

BBH retains seven groups of eight, two penguin questions and two
three-object logical deductions. Boolean expressions and object counting
have no eligible confirmation items.

The previous confirmation stopped during 1.5B stock evaluation. No edit
was evaluated. Its claim, lock and execution marker remain spent.
The active key ends in `:confirmed_panel:stage2`, and its files live
under `modern_11suite_v1/confirmed_panel/stage2/`. The paired split
and audit are mirrored under `modern_11suite_confirmed/` on each study
Volume. The [retention bank](retention_bank.py) replaces all 64 prior
prompts and four passages. It uses short writing tasks, so its natural
completion rates need to be interpreted within this panel.

## Model and comparisons

The [blueprint](blueprint.py) starts with Qwen2.5-1.5B-Instruct and measures
the mean squared cosine between residual updates from different prompts.
The three highest-load blocks gain 2,304 SwiGLU channels and an identity
block each. The three lowest lose 16 output directions and gain 576
channels. The rest gain 1,152. Cloned channels share their outgoing
weights. This adapts [HyperCloning](https://arxiv.org/abs/2409.12903) and
[SliceGPT](https://arxiv.org/abs/2401.15024). It does not reproduce their
training budgets.

This gives 31 blocks with different active FFN widths. Native Qwen2 stores
one dense FFN width, so inactive channels are zero-padded. Residual width
and grouped-query attention stay fixed. Count all stored parameters and
dense FLOPs, including padding.
The same-size champion selects among the three small donors only.
The R1-only blueprint fits the R1 response trace. Champion selects
among the small donors and R1, and global convex averages those four.
Compiled adds the 72B minus 32B contrast to the selected trace. The
four sweeps fit responses on the development bank only.

## Measurement limits

The stock runs used the Hugging Face backend for lm_eval and Accelerate
for LightEval. Edited checkpoints used the Hugging Face backend for BBH
and MuSR and vLLM for the other lm_eval tasks and LightEval. All runs
used the upstream metrics and native chat template. Backend differences
can affect decoding. LiveCodeBench used vLLM, and EvalPlus and
BigCodeBench used the Hugging Face decoder.

The seven merge exports lacked the standalone vocabulary needed by the
slow tokenizer. For code scoring we verified the stock vocabulary against
each embedded vocabulary and added the file to a private copy only. The
first grouped blueprint code run returned its files without the outer
call ID in its worker threads. We verified the returned archive digest,
retained the archive and bound the outer ID without regenerating answers.

## Reproduction

From this directory, run `python -S score_frozen.py` to check the sealed
freeze and `python -S report.py` to regenerate the three tables. Neither
command needs Git or network access. Run `pytest -q` for the study tests.
After an independently authorized export, the same scorer verifies the
committed `heldout_commitment.sha256` with no extra flags.

For offline replay, preserve the repository paths of this study, the
[shared pilot](../pareto_pilot_track_a_frozen_vocab_3b_8b_unmodified_harness/pilot)
and the `src/` trees of `behavioral-fingerprinting`, `behavioral-algebra`
and `weight-decoding`. The [panel verifier](reserved_panel.py) is local
to this study.

With Modal access, `python stage2_cli.py preflight` checks custody without
reserving anything. While the active panel has no approval or reservation,
`python develop.py --inventory` verifies upstream logs on read-only mounts
of both development volumes. The 3B receipts come from the sibling study.
The spent reservation stays intact and still blocks new development runs.

Each grouped worker evaluates just the missing eligible tasks.
The isolated code workers have no network access or write access to
the checkpoint volume.

Run `python stage2_cli.py confirm` only after independent approval.
At the hidden prompt enter `human:<uuidv4>` with the literal `human:`
prefix and a canonical lowercase RFC 4122 UUIDv4. The commitment is
SHA-256 of the entire ASCII token. A digest cannot be entered in its
place. The approval Dict is `muat-blueprint-independent-approvals`.
Its key contains the active reservation key, manifest SHA-256 and
scorer binding SHA-256, in that order.

The [confirmation coordinator](confirmation.py) consumes an independent
approval once, before loading any confirmation questions. The
[protocol](PROTOCOL.md) describes the execution lock, reserved task
selection, retention measurements and export. The replay tests use
disposable copies only.
