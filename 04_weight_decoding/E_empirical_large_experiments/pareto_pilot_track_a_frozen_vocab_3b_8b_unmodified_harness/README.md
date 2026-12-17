# Can compiled specialists improve an Instruct model without changing its vocabulary?

**Development is incomplete.** The [question screen](results/prompt_screen.json)
covers 11 public suites. The [protocol](PROTOCOL.md) replaces GPQA
Diamond because `Idavidrein/gpqa` requires click-through access and
returned HTTP 403. Big-Bench Hard from Open LLM Leaderboard v2 is the
eleventh suite. The unmodified `lm_eval` 0.4.13 group `leaderboard_bbh`
includes 24 subtasks.

There is no current accuracy estimate, parameter-efficiency comparison or
development freeze. Confirmation remains sealed.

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
Qwen2 checkpoints on CPU. No full-size merge or benchmark score has been collected.

A complete run needs verified per-benchmark isomorphic canary
pairs, offline task caches, published stock floors and the full comparison
panel. EvoMerge, FuseLLM, LoReFT and SVF remain outstanding. A missing task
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
