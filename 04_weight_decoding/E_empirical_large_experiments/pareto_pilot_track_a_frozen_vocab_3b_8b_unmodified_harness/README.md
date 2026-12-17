# Can compiled specialists improve an Instruct model without changing its vocabulary?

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

The 3B and 7B code donors exceeded the cutoff on IFEval (2.059 and
3.198), as did the 7B reasoning donor (3.656). Every registered 3B
and 7B merge requires one of those code donors. The merge comparisons
therefore remain unavailable.

## Same-size donor control

Four sweeps on the 3B receiver using its eligible reasoning donor
reduced prose perplexity from 32.81 to 32.76. All 64 generations ended
naturally, but repeated four-grams increased from 19.95% to 20.31%.
That increase failed the repetition guard.

The 7B control passed calibration. Prose perplexity rose from 30.15 to
30.26, within the 1.005 ratio limit. Repeated four-grams fell from
25.14% to 23.61% and all 64 generations ended naturally. No edited
benchmark score was collected.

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

## Evidence needed before freezing

The [task inventory](pilot/sources.json) groups AIME 2024 and 2025 into
one suite. MuSR supplies procedural deduction. The post-cutoff
LiveCodeBench window runs from February through May 2025. The [upstream
commands](pilot/harness.py) use 2,048 generated tokens and separate output
directories. EvalPlus uses its public Hugging Face decoder and code generator
before its evaluator. Seven [mergekit configurations per size](mergekit)
describe full-model comparisons. All 21 configurations ran on tiny random
Qwen2 checkpoints on CPU. The 3B and 7B full-size merges remain blocked.

A complete run needs eligible donors, verified offline task caches,
published stock floors and the full comparison panel. EvoMerge, FuseLLM, LoReFT and SVF remain outstanding. A missing task
or zero stock score stops admission. Calibration requires 64 natural-stop
rollouts, a perplexity ratio at most 1.005, no increase in repeated token
four-grams and EOS completion of at least 50% and within one percentage
point of stock on the lower side.

From this directory, with editable domain packages and Modal configured,
run the following checks. The development command launches the detached CPU
screen. The last command fails until open results are complete.

```sh
python stage2_cli.py preflight
python -m pilot.templates
python develop.py
python -S score_frozen.py
```

The reservation namespace is
`pareto_pilot_track_a_frozen_vocab_3b_8b_unmodified_harness:modern_11suite_v1:stage2`.
Only read-only inspection is exposed. The [previous measurements](results/previous)
belong to an earlier protocol. Its candidate scored 50/80 versus 51/80 at
3B and 55/80 versus 57/80 at 7B. Replay those files with their original
layout and code at commit `17a6179465d3b91e15715950adb2d8c3308815c8`.

For a standard-library check of both sets of partial observations, keep
the two studies side by side and run `python -S -m pilot.observations`
from this directory. It checks the prompt hashes, donor decisions, item
alignment, reported means and stock calibration agreement.
