# Can compiled specialists improve an Instruct model without changing its vocabulary?

The [development freeze](dev_freeze_manifest.json) contains item scores, paired comparisons, calibration and checkpoint hashes. Confirmation remains sealed.

Each receiver has a stock control, seven upstream mergekit-yaml baselines
(linear, slerp, task_arithmetic, ties, dare_ties, della and model_stock)
and five MUAT variants (same_size_champion, champion, global_convex,
compiled and r1_only). Both receiver sizes use the same
[protocol](PROTOCOL.md) and [question split](split.json).
AIME counts as one of 11 suites with two annual results.

## What changed on the open questions

All five 7B MUAT variants passed the retention checks. Every 3B
edited model increased repetition and failed retention. None of the 14
mergekit exports passed. The [protocol](PROTOCOL.md) describes
differences in generation backends and checkpoint configuration
that limit conclusions about the cause of these failures.

The 7B R1-only variant answered 42 of 56 Minerva questions correctly
compared with 37 for stock. Six items changed from incorrect to correct
and one changed in the opposite direction (two-sided sign test p = 0.125).
On MMLU-Pro it answered 63 of 112 correctly compared with 67 for stock
(five wins, nine losses, p = 0.424). The compiled arm has no clean
Minerva comparison because its donor pool failed that screen.

## Question overlap and sample sizes

The [worked-example screen](results/prompt_screen.json) covers 448
examples and 25,471 public prompts. The maximum MiniLM cosine was
0.474, below the 0.50 limit. The original generator
[failed seven checks](results/original_prompt_screen.json).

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

BBH retains at most the original open count per subtask. These scores
cannot be interpreted as full leaderboard results.

| BBH subtask | Open | Reserved |
| --- | --- | --- |
| boolean_expressions | 8 | 0 |
| causal_judgement | 0 | 0 |
| date_understanding | 0 | 0 |
| disambiguation_qa | 8 | 8 |
| formal_fallacies | 0 | 0 |
| geometric_shapes | 0 | 0 |
| hyperbaton | 8 | 8 |
| logical_deduction_five_objects | 0 | 0 |
| logical_deduction_seven_objects | 0 | 0 |
| logical_deduction_three_objects | 2 | 2 |
| movie_recommendation | 8 | 8 |
| navigate | 0 | 0 |
| object_counting | 8 | 0 |
| penguins_in_a_table | 6 | 2 |
| reasoning_about_colored_objects | 0 | 0 |
| ruin_names | 8 | 8 |
| salient_translation_error_detection | 0 | 0 |
| snarks | 8 | 8 |
| sports_understanding | 8 | 8 |
| temporal_sequences | 0 | 0 |
| tracking_shuffled_objects_five_objects | 0 | 0 |
| tracking_shuffled_objects_seven_objects | 0 | 0 |
| tracking_shuffled_objects_three_objects | 0 | 0 |
| web_of_lies | 8 | 8 |

## Donor eligibility

A Min-K gap of 2.0 nats or more quarantines that task for every arm
using the donor. The selection pool counts as input. The table reports
the union of excluded suites at each size. The full [gap table](pilot/gaps.json)
and [rosters](pilot/policy.py) determine every cell.
The [frontier receipts](results/frontier_sources.json) bind source
shards and captures verified after read-only volume reload.

| Arm at both sizes | Eligible suites | Quarantined |
| --- | --- | --- |
| same_size_champion | 11 | None |
| champion | 10 | IFEval |
| global_convex | 10 | IFEval |
| compiled | 8 | MATH-500, IFEval, Minerva |
| r1_only | 10 | IFEval |
| linear | 10 | IFEval |
| slerp | 10 | IFEval |
| ties | 10 | IFEval |
| dare_ties | 10 | IFEval |
| della | 10 | IFEval |
| task_arithmetic | 10 | IFEval |
| model_stock | 10 | IFEval |

## Open measurements

The historical stock BBH vectors (90/192 and 101/192) were filtered
to the registered subset using upstream document IDs. The MuSR results
were reused unchanged. Earlier IFEval indices 1 to 8 overlap historical
questions, so the clean run uses 5 to 12. The
[historical receipts](results/development_runs.json) remain available
for provenance only. After the 3B stock format check and before scoring
any edits, the primary Minerva metric changed to upstream math_verify
for both stages. It graded 29/56 correct where exact_match found 0/56.
The latter expects the phrase “Final Answer: The final answer is”.
Both metrics are preserved. The two hard contest years can score zero
without failing the stock gate.

Values are correct counts with the denominators above. Q indicates a quarantined cell. EM is the Minerva exact_match diagnostic.

### 3B results

| Arm | BBH | MuSR | IFEval | MMLU-Pro | Minerva | MATH-500 | AIME 24 | AIME 25 | HumanEval+ | MBPP+ | LiveCodeBench | BigCodeBench-Hard | EM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Stock | 39 | 7 | 4 | 49 | 29 | 5 | 0 | 0 | 5 | 3 | 4 | 2 | 0 |
| same_size_champion | 39 | 7 | 4 | 50 | 31 | 6 | 0 | 2 | 5 | 4 | 3 | 2 | 0 |
| champion | 38 | 7 | Q | 52 | 33 | 6 | 0 | 0 | 5 | 2 | 4 | 2 | 0 |
| global_convex | 39 | 7 | Q | 50 | 31 | 6 | 1 | 1 | 5 | 4 | 3 | 2 | 0 |
| compiled | 38 | 7 | Q | 49 | Q | Q | 0 | 0 | 5 | 4 | 4 | 2 | Q |
| r1_only | 39 | 7 | Q | 51 | 31 | 6 | 0 | 1 | 5 | 2 | 3 | 2 | 0 |
| linear | 35 | 7 | Q | 28 | 4 | 0 | 0 | 0 | 2 | 1 | 1 | 0 | 3 |
| slerp | 33 | 9 | Q | 28 | 3 | 0 | 0 | 0 | 1 | 0 | 1 | 0 | 3 |
| ties | 33 | 6 | Q | 6 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| dare_ties | 34 | 7 | Q | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| della | 23 | 5 | Q | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| task_arithmetic | 35 | 7 | Q | 26 | 4 | 0 | 0 | 0 | 2 | 1 | 1 | 0 | 3 |
| model_stock | 43 | 9 | Q | 30 | 18 | 2 | 0 | 0 | 1 | 1 | 0 | 0 | 0 |

| Arm | Perplexity | EOS / 64 | Repetition | Retention |
| --- | --- | --- | --- | --- |
| Stock | 32.81398 | 64 | 0.199539 | Stock |
| same_size_champion | 32.75723 | 64 | 0.203084 | Veto |
| champion | 32.59645 | 64 | 0.205135 | Veto |
| global_convex | 32.78217 | 64 | 0.208682 | Veto |
| compiled | 32.67950 | 64 | 0.204807 | Veto |
| r1_only | 32.68942 | 64 | 0.205491 | Veto |
| linear | 58.94354 | 0 | 0.847219 | Veto |
| slerp | 59.07841 | 0 | 0.870500 | Veto |
| ties | 234.24118 | 5 | 0.892827 | Veto |
| dare_ties | 134936.31250 | 0 | 0.941909 | Veto |
| della | 103274384.00000 | 0 | 0.825718 | Veto |
| task_arithmetic | 58.73609 | 0 | 0.850940 | Veto |
| model_stock | 39.24213 | 58 | 0.344905 | Veto |

### 7B results

| Arm | BBH | MuSR | IFEval | MMLU-Pro | Minerva | MATH-500 | AIME 24 | AIME 25 | HumanEval+ | MBPP+ | LiveCodeBench | BigCodeBench-Hard | EM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Stock | 52 | 9 | 4 | 67 | 37 | 6 | 1 | 1 | 3 | 2 | 4 | 2 | 0 |
| same_size_champion | 50 | 9 | 4 | 67 | 41 | 6 | 1 | 0 | 3 | 2 | 3 | 1 | 0 |
| champion | 50 | 9 | Q | 64 | 41 | 5 | 0 | 1 | 4 | 2 | 3 | 1 | 0 |
| global_convex | 50 | 9 | Q | 68 | 39 | 5 | 0 | 0 | 5 | 2 | 3 | 1 | 0 |
| compiled | 50 | 9 | Q | 64 | Q | Q | 1 | 1 | 3 | 2 | 3 | 1 | Q |
| r1_only | 50 | 9 | Q | 63 | 42 | 6 | 0 | 2 | 3 | 2 | 3 | 1 | 0 |
| linear | 45 | 5 | Q | 11 | 9 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 7 |
| slerp | 39 | 5 | Q | 7 | 0 | 1 | 0 | 0 | 1 | 0 | 0 | 0 | 0 |
| ties | 19 | 7 | Q | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| dare_ties | 24 | 7 | Q | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| della | 21 | 7 | Q | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| task_arithmetic | 45 | 5 | Q | 9 | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 7 |
| model_stock | 29 | 8 | Q | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

| Arm | Perplexity | EOS / 64 | Repetition | Retention |
| --- | --- | --- | --- | --- |
| Stock | 30.15080 | 64 | 0.251396 | Stock |
| same_size_champion | 30.26017 | 64 | 0.236132 | Pass |
| champion | 30.10408 | 64 | 0.248277 | Pass |
| global_convex | 30.12754 | 64 | 0.242165 | Pass |
| compiled | 30.17755 | 64 | 0.246491 | Pass |
| r1_only | 30.22054 | 64 | 0.247010 | Pass |
| linear | 652.19733 | 12 | 0.774098 | Veto |
| slerp | 414.22769 | 3 | 0.881647 | Veto |
| ties | 7459.13916 | 0 | 0.913982 | Veto |
| dare_ties | 893163.68750 | 0 | 0.413218 | Veto |
| della | 11044483.00000 | 0 | 0.819025 | Veto |
| task_arithmetic | 647.87677 | 12 | 0.777288 | Veto |
| model_stock | 4347.87451 | 0 | 0.978790 | Veto |

Vetoed arms are included as diagnostics. Only passing arms satisfy the retention constraints. No open comparison establishes a held-out improvement.

## Design

The 3B and 7B Qwen2.5 Instruct receivers keep their embeddings, readout and
tokenizer. The [model inventory](pilot/models.json) pins Hub revisions and
weight hashes. The [template audit](pilot/tokenizers.json) covers all 448
worked examples on 14 pinned checkpoints. Each response has at least 29 tokens
including EOS. Transformers warned about the 3B reasoning donor's tokenizer
regex. Its token IDs and response masks matched the stock 3B panel. This
agreement says nothing about other text.

The [panel](pilot/panel.py) assigns 256 worked examples to fitting and 64
each to donor selection, covariance estimation and calibration. The two
templates cover sensor indexing and ring-buffer updates. They provide
limited evidence about other reasoning skills. The teacher statistic is
mean log probability over the worked response and EOS. Select the donor
with the highest selection mean, including R1-Distill-Qwen-32B in the
competition. Compare its fit vector with the uniform
donor mean and with the champion plus the 72B minus 32B contrast. The
[streamer](pilot/frontier.py) checks pinned shards and moves output rows in
chunks. Real-model peak memory has yet to be measured.

The [compiler](pilot/compiler.py) updates the last two attention output
projections. Four sweeps refresh model predictions after each block.
The local inverse uses a damped covariance, a protected subspace and EOS
shrinkage. Averaging response-token readout rows approximates the local
direction. Every saved model must reopen without remote code.

## Confirmation safeguards

The independent [retention bank](reserved_guard.py) contains four prose
passages and 64 prompts. The [extra audit](reserved_screen.py) checks
these against all 25,471 benchmark prompts. The largest semantic cosine
was 0.462484 and the largest lexical cosine was 0.452361. The first draft failed the
similarity check and was replaced before evaluating any models on it.
[Reserved execution](reserved_launch.py) requires an external human
approval bound to this scorer. The coordinator consumes a single-use
marker before reading questions. A failed run still consumes it. Both
stock checks precede any edited measurement. Code workers run without
network access. The export retains token-level evidence for every
held-out retention rollout.

Run `python stage2_cli.py confirm` only after independent approval.
At the hidden prompt enter `human:<uuidv4>` with the literal `human:`
prefix and a canonical lowercase RFC 4122 UUIDv4. The commitment is
SHA-256 of the entire ASCII token. A digest cannot be entered in its
place. The approval Dict is `muat-frozen-vocabulary-track-a-approvals`.
Its key pairs the reservation key in the manifest with the scorer
binding SHA-256. The private tokenizer copy stays outside the transfer
directory. Only harness outputs and the worker receipt are collected.

## Reproduction

Run `python -S score_frozen.py` from this directory to verify the
offline inventory and recompute scores and paired statistics. Offline
replay uses the package source files in the repository, with no Git
history, Modal access or external credentials. Only a complete authorized
confirmation export and its committed checksum can change the replay
mode. Inspect live custody separately with `python stage2_cli.py preflight`.

Run `python reserved_selection.py` to repeat the confirmation draw with
the sibling retention bank, pinned public data, tokenizers and encoder.
`python reserved_references.py` repeats the model-free checks on Modal CPU.
The paired copies on the two study Volumes are under
`modern_11suite_confirmed/` as `split.json` and `split_audit.json`. Development operations in
[develop.py](develop.py) require the existing read-only frontier volume,
the Track A cache and empty confirmation custody. Use `python -m pytest -q`,
`mypy --strict .` and `ruff check .` for the study tests and static checks.
