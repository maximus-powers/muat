# Can compiled specialists improve an Instruct model without changing its vocabulary?

Development is in progress. Confirmation remains sealed.

Each receiver has a stock control, seven upstream mergekit-yaml baselines
(linear, slerp, task_arithmetic, ties, dare_ties, della and model_stock)
and five MUAT variants (same_size_champion, champion, global_convex,
compiled and r1_only). Both receiver sizes use the same
[protocol](PROTOCOL.md) and [question split](pilot/split.json).
AIME counts as one of 11 suites with two annual results.

## Question overlap and sample sizes

The [worked-example screen](results/prompt_screen.json) covers 448
examples and 25,471 public prompts. The maximum MiniLM cosine was
0.474, below the 0.50 limit. The original generator
[failed seven checks](results/original_prompt_screen.json).
The [independent audit](results/split_audit.json) compared 336 open
with 330 reserved items across suites, then all 666 with 584 historical
questions from both pilots. Exact, eight-word, eight-token, 50-character
and normalized syntax overlaps were zero in both comparisons. Maximum
MiniLM cosines were 0.849811 and 0.772306 respectively, below 0.85.
The audit strips fixed templates only from the comparison text.
All 500 MATH-500 problems are excluded from the Minerva sampling pool.

| Task | Open | Reserved |
| --- | --- | --- |
| BBH | 80 | 80 |
| MuSR | 24 | 24 |
| IFEval | 8 | 8 |
| MMLU-Pro | 112 | 112 |
| Minerva | 56 | 56 |
| MATH-500 | 8 | 8 |
| AIME 24 | 8 | 8 |
| AIME 25 | 8 | 2 |
| HumanEval+ | 8 | 8 |
| MBPP+ | 8 | 8 |
| LiveCodeBench | 8 | 8 |
| BigCodeBench-Hard | 8 | 8 |

Of 30 AIME 2025 questions, eight went to development and one was the
screening canary. Of the remaining 21, 17 shared token sequences and
two more shared normalized expressions. One token match also shared a
50-character span. No closing phrases were removed. The two remaining
items give very limited precision in confirmation.

BBH uses the largest clean paired subset under the fixed order and
eight-item quota. A zero excludes the subtask on both sides. In particular
this subset cannot be interpreted as the full leaderboard score.

| BBH subtask | Open | Reserved |
| --- | --- | --- |
| boolean_expressions | 8 | 8 |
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
| object_counting | 8 | 8 |
| penguins_in_a_table | 6 | 6 |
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

## Reproduction

Run `python -S score_frozen.py` from this directory to verify the
offline inventory and recompute scores and paired statistics. Offline
replay uses the package source files in the repository, with no Git
history, Modal access or external credentials. Only a complete authorized
confirmation export and its committed checksum can change the replay
mode. Inspect live custody separately with `python stage2_cli.py preflight`.

Use `python -m pilot.audit_split` to repeat the question-only screen with
the pinned public datasets and encoder. Development operations in
[develop.py](develop.py) require the existing read-only frontier volume,
the Track A cache and empty confirmation custody. Use `python -m pytest -q`,
`mypy --strict .` and `ruff check .` for the study tests and static checks.
