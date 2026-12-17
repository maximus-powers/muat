# Can targeted block growth improve accuracy per parameter and per FLOP?

**Development is incomplete.** The [question screen](results/prompt_screen.json)
covers 11 public suites. The [protocol](PROTOCOL.md) replaces GPQA
Diamond because `Idavidrein/gpqa` requires click-through access and
returned HTTP 403. Big-Bench Hard from Open LLM Leaderboard v2 is the
eleventh suite. The unmodified `lm_eval` 0.4.13 group `leaderboard_bbh`
includes 24 subtasks.

There are no modern model scores or development freeze. Confirmation remains
sealed. The previous experiment stopped after reservation. Its lock remains
in the original namespace.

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
