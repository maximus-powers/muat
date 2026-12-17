# Held-out report for the frozen-vocabulary pilot

**Stage 1 open validation was negative. Stage 2 confirmation is permanently sealed and unmeasured.**
The hold took effect before reservation (`claims=0, locks=0, outputs=0`). No reserved rows were opened.
Stage 2 used no GPU workers and cost $0.00 in GPU time.

The champion with the projected teacher contrast (Champion + cone) scored 50/80 against
51/80 for the stock 3B receiver and 55/80 against 57/80 at 7B. It also exceeded the
7B perplexity limit. Champion alone gained one answer at 3B but failed the repetition
check. At 7B it tied stock and failed both checks. These results describe the open
panel only. There is no held-out estimate.

## Frozen Stage 1 identity

| Record | Value |
| --- | --- |
| Audited commit | `ef1df8a11e5e7e4b538a0615580fbe47f04c1808` |
| [Development manifest](../dev_freeze_manifest.json) SHA-256 | `c9c210089bafb7e7eb99002317b75e50f10d43c5f756ce966b25d6fca1df6b03` |
| [Scorer binding](../scorer_binding.json) SHA-256 | `06c042d72b4e9a606b7d3fd94c5d4248a79a2ce842528ed87482edf2dba2dcf0` |
| Frozen volume artifacts | 88 |
| Total bytes in those artifacts | 22,753,523,866 |
| Open evaluations | 28 (14 models per receiver size) |

## Open validation with lm-eval 0.4.13

Each model answered 16 questions on each of five tasks covering mathematics, code
comprehension, ARC-Challenge, SciQ and navigation. The [open summary](development.json)
reports the fraction correct. The [protocol](../PROTOCOL.md) restricts edits to two
attention projections. Model Stock is a merging method. Stock receiver is the
unchanged reference at each size.

The perplexity (PPL) ratio divides prose perplexity by the reference value.
Repetition drift is the change in the fraction of repeated four-token windows
relative to the same reference. The guard requires a PPL ratio at most 1.010
and drift at most 0.01 (one percentage point).

| Receiver | Model | Correct | Mean | PPL ratio | Repetition drift | Guard |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 3B | Stock receiver | 51/80 | 0.6375 | 1.0 | 0.0 | Pass |
| 3B | Champion + cone | 50/80 | 0.625 | 1.0020039012145596 | -0.0800395256916996 | Pass |
| 3B | Global convex | 50/80 | 0.625 | 0.9967874207906514 | -0.07114624505928854 | Pass |
| 3B | Global convex + cone | 51/80 | 0.6375 | 0.9964327551309329 | 0.12154150197628459 | Fail |
| 3B | Champion alone | 52/80 | 0.65 | 1.0019728942881683 | 0.016798418972332016 | Fail |
| 3B | Task Arithmetic | 49/80 | 0.6125 | 0.9966160057984677 | 0.05434782608695652 | Fail |
| 3B | TIES | 51/80 | 0.6375 | 1.0004957482760997 | -0.038537549407114624 | Pass |
| 3B | DARE | 51/80 | 0.6375 | 0.9981939654620194 | -0.040513833992094864 | Pass |
| 3B | DELLA | 52/80 | 0.65 | 0.9941986598290777 | -0.014822134387351778 | Pass |
| 3B | Model Stock | 50/80 | 0.625 | 0.9973430164368656 | -0.05237154150197629 | Pass |
| 3B | EvoMerge | 51/80 | 0.6375 | 1.0018224457304608 | -0.1225296442687747 | Pass |
| 3B | FuseLLM | 51/80 | 0.6375 | 1.0072730336218059 | -0.07707509881422925 | Pass |
| 3B | LoReFT | 51/80 | 0.6375 | 1.0038884781125417 | -0.09288537549407115 | Pass |
| 3B | SVF | 51/80 | 0.6375 | 1.0042676374395973 | 0.06225296442687747 | Fail |
| 7B | Stock receiver | 57/80 | 0.7125 | 1.0 | 0.0 | Pass |
| 7B | Champion + cone | 55/80 | 0.6875 | 1.0159129972701595 | -0.042490118577075096 | Fail |
| 7B | Global convex | 57/80 | 0.7125 | 1.0068948216478126 | 0.04743083003952569 | Fail |
| 7B | Global convex + cone | 56/80 | 0.7 | 1.0070919882961227 | 0.058300395256917 | Fail |
| 7B | Champion alone | 57/80 | 0.7125 | 1.0280407886384713 | 0.0266798418972332 | Fail |
| 7B | Task Arithmetic | 56/80 | 0.7 | 1.0056820123754173 | 0.007905138339920948 | Pass |
| 7B | TIES | 57/80 | 0.7125 | 1.0018518049995402 | -0.04841897233201581 | Pass |
| 7B | DARE | 56/80 | 0.7 | 0.9995685688342941 | 0.015810276679841896 | Fail |
| 7B | DELLA | 57/80 | 0.7125 | 0.9979061082372915 | -0.015810276679841896 | Pass |
| 7B | Model Stock | 57/80 | 0.7125 | 1.0029150327397514 | 0.023715415019762844 | Fail |
| 7B | EvoMerge | 57/80 | 0.7125 | 1.0103099714324473 | 0.05632411067193676 | Fail |
| 7B | FuseLLM | 57/80 | 0.7125 | 1.001505334750042 | 0.01383399209486166 | Fail |
| 7B | LoReFT | 57/80 | 0.7125 | 1.0112563438245663 | 0.007905138339920948 | Fail |
| 7B | SVF | 57/80 | 0.7125 | 1.0325029631314269 | -0.07312252964426877 | Fail |

## Why confirmation was held before reservation

1. **Receiver prompting.** The base models `Qwen/Qwen2.5-3B` and `Qwen/Qwen2.5-7B` ran with `num_fewshot: 0`. This leaves performance with standard upstream few-shot demonstrations or instruction-tuned chat templates unknown.
2. **Donor behavior.** The capture measured only the single-token log-probabilities of `" A"` and `" B"` on plain prompts. It omitted the native `apply_chat_template` format and multi-step reasoning trajectories of instruction-tuned and reasoning-distilled donors.
3. **Repetition drift.** Forcing four continuations to 256 tokens each can count repetition after a model would normally stop. At least 64 rollouts with natural `<EOS>` stopping would better measure ordinary generation.
4. **Prompt overlap.** The 84 frozen prompts contain 316 distinct ASCII eight-character windows. `SplitRecord.from_text` hashes these windows. The harness uses `scan_overlap` to compare character sequences of lengths 8 and 13 directly. This screen leaves overlap in word or token 8-13-grams unresolved.

The [hold receipt](stage2_realism_hold_receipt.json) records the decision.
The planned successor study will use
`04_weight_decoding/E_empirical_large_experiments/modern_benchmarks_track_a_frozen_vocab_3b_8b`.
