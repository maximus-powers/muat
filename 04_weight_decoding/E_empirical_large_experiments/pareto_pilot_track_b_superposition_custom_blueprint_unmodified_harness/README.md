# Can targeted block growth improve accuracy per parameter and per FLOP?

**Development stopped at stock admission.** The [question screen](results/prompt_screen.json)
covers 11 public suites. The [protocol](PROTOCOL.md) replaces GPQA
Diamond because `Idavidrein/gpqa` requires click-through access and
returned HTTP 403. Big-Bench Hard from Open LLM Leaderboard v2 is the
eleventh suite. The unmodified `lm_eval` 0.4.13 group `leaderboard_bbh`
includes 24 subtasks.

The [development records](results/development_runs.json) contain stock
calibration, donor screens and the available upstream results. The
replacement panel covered 25,471 public prompts with no exact, word,
token, 50-character or syntax overlaps. The maximum semantic cosine was
0.474. The [first panel](results/original_prompt_screen.json) failed on
seven task records.

The fixed Min-K cutoff was two nats. R1-Distill-Qwen-32B exceeded it on
IFEval (2.478). Qwen2.5-32B-Instruct exceeded it on MATH-500 (3.687)
and Minerva-Math (2.342). Qwen2.5-72B-Instruct also exceeded it on
Minerva-Math (3.212). None qualified. The frontier
contrast cannot be evaluated and no development freeze was produced.
Confirmation remains sealed.

All three 1.5B donors passed the canary check. The seven full-model
mergekit runs produced hashed checkpoints. Their accuracy is unmeasured.
The previous reservation remains in its original namespace.

## Same-size donor control

Four sweeps using the 1.5B code donor produced a 2,013,229,568-parameter
checkpoint. Prose perplexity fell from 40.11 to 40.02 and repeated
four-grams fell from 22.26% to 21.52%. Only 63 of 64 generations ended
naturally. The 1.56 percentage point drop exceeded the one-point limit,
so the checkpoint failed calibration. No edited benchmark score was
collected.

## Open stock observations

| Qwen2.5 Instruct | BBH correct | MuSR correct | Strict IFEval | Natural EOS | Repeated four-grams | Prose perplexity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.5B | 79/192 | 8/24 | 2/8 | 64/64 | 22.26% | 40.11 |
| 3B | 90/192 | 7/24 | 6/8 | 64/64 | 19.95% | 32.81 |
| 7B | 101/192 | 9/24 | 6/8 | 64/64 | 25.14% | 30.15 |

LightEval scored the 1.5B stock model at 1/8 on AIME 2024, 0/8 on
AIME 2025 and 3/8 on MATH-500. The two AIME metrics agree on every
item. The zero on AIME 2025 fails the open stock requirement. Eight
items are too few to diagnose a harness failure from accuracy alone.
The confirmation sampling margin does not change the open criterion.

Stock evaluation stopped before the other sizes ran these math tasks
and before any size ran LiveCodeBench, HumanEval+, MBPP+, BigCodeBench-Hard,
Minerva-Math or MMLU-Pro. No published-floor comparison or edited-arm
evaluation was possible with the incomplete panel.

The studies share the same stock checkpoints. The 1.5B BBH and LightEval vectors are
in [the blueprint records](../pareto_pilot_track_b_superposition_custom_blueprint_unmodified_harness/results/development_runs.json).
The remaining stock vectors are in [the fixed-vocabulary records](../pareto_pilot_track_a_frozen_vocab_3b_8b_unmodified_harness/results/development_runs.json).
These small open samples do not establish a comparison with edited arms.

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
dense FLOPs, including padding. Compare with uniform 1.5B, 3B and 7B
Instruct receivers on the same benchmark inputs. No efficiency claim can
be made before measuring the resulting checkpoints.

The [shared implementation](../pareto_pilot_track_a_frozen_vocab_3b_8b_unmodified_harness/pilot)
contains the pinned models, screen, trajectory likelihoods, detached jobs
and upstream harness commands. The [mergekit configurations](mergekit)
use the full 1.5B math and code checkpoints. The compiler applies four
sweeps to FFN outputs. The calibration limits are a 1.005 perplexity ratio,
no extra repeated token four-grams and at least 50% EOS completion within
one percentage point of stock on the lower side over 64 rollouts.

## Reproduction

Keep the two sibling study directories together. With the domain packages
installed, these commands inspect the modern register, launch the detached
CPU screen and check development evidence. The last command fails until
complete open results are available.

```sh
python stage2_cli.py preflight
python develop.py
python -S score_frozen.py
```

Only read-only inspection is exposed for
`pareto_pilot_track_b_superposition_custom_blueprint_unmodified_harness:modern_11suite_v1:stage2`.
The [previous measurements](results/previous) recorded 5/24 versus 4/24
for stock 3B, a paired lower bound of -2 items and a repetition increase
of 2.77 percentage points. They do not support displacement. Replay them
with the original layout at commit `17a6179465d3b91e15715950adb2d8c3308815c8`.
