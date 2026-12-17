# Does a reasoning trajectory transfer across scales?

The intervention changes two output rows of a 1.5B or 3B Qwen2.5 receiver. It asks whether the geometry of a larger model's reasoning traces changes downstream performance. The traces are teacher-forced solutions, so these observations cannot establish how the model would reason by itself.

## Measurements

The [checkpoint list](models.json) and [weight digests](metadata.json) pin the snapshots. Indices 2 through 13 cover the base ladder from 1.5B to 32B, the corresponding instruction or reasoning models and two code models. The two smaller entries are historical metadata. A single-layer streamer verifies every weight shard before use. The limit of 1,100,000,000 active CUDA bytes applies to activation capture, distinct from full-model generation by the upstream evaluators.

For each of 64 open GSM8K training problems, measure the final normalized hidden state after the question, two intermediate steps and the completed solution. Instruction and reasoning models use their own generation templates. Base models continue the raw question. A newline versus period log-probability difference records a local continuation preference. It is never used for benchmark credit.

Remove the rank-two scale span of the five base models from the reasoning-minus-base 32B contrast. Orient 32 receiver directions by the corresponding instruction contrast. Project by nonnegative least squares and constrain the RMS shift on the fit panel to 0.25. The two updates are opposite. Untying the output head preserves input embeddings. [Projection measurements](results/projection.json) describe the fitted updates. The code checkpoints and intermediate reasoning checkpoint provide descriptive captures outside the fit.

## Evaluation

The [screened indices](splits.json) select 16 open and 32 reserved items per task. Review raw continuation against its own unedited checkpoint. Report the instruction model separately. GSM8K-CoT uses the upstream eight examples and flexible extraction. MATH-500 uses the upstream LightEval problem prompt and pass-at-one metric. Each generation has a 1,536-token budget. A small sample can detect a broken pipeline but cannot support broad capability claims.

The shared evaluation and custody code lives in the [compiler study](../../../04_weight_decoding/E_empirical_large_experiments/fused_gauss_seidel_obs_compiler_ablation_1b_3b/upstream/). The previous choice experiment remains in version history. Its results do not enter this analysis.

## Reproduction

Use the three installed domain packages, Python 3.12 and an authenticated Modal client. From this directory, run the read-only checks before open measurements. Existing result records skip completed jobs.

```sh
python stage2_cli.py preflight
python develop.py screen
python develop.py capture
python develop.py develop
python develop.py freeze
python -S score_frozen.py
```

A development freeze requires complete open evidence. The registry key is `frontier_scale_deltas_and_cot_trajectory_cones:upstream_v1:stage2`. Reserved evaluation requires separate human approval of the scorer binding and a fresh reservation. An interrupted reservation stays spent. For offline replay of an export, supply `--registry-commitment` with the digest independently retrieved from the registry under the same key with `:commitment` appended. Never derive the authority from the submitted file.
## Open results

| Qwen2.5 receiver | GSM8K-CoT | MATH-500 |
| --- | ---: | ---: |
| 1.5B base | 12/16 | 1/16 |
| 1.5B cone | 12/16 | 1/16 |
| 1.5B Instruct | 9/16 | 6/16 |
| 3B base | 12/16 | 3/16 |
| 3B cone | 13/16 | 2/16 |
| 3B Instruct | 13/16 | 8/16 |

At 1.5B the edited and stock receivers tied on both benchmarks. At 3B the edit gained one correct answer on GSM8K-CoT and lost one on MATH-500. The instruction checkpoints are separate references. Compare the edit only with its matching base model.

The base and edited checkpoints received the four published Minerva examples through LightEval's sequential few-shot sampler for MATH-500. Instruction checkpoints used zero examples with their chat template. Earlier zero-shot base and edit diagnostics tied at 7/16 at 1.5B and 8/16 at 3B. The four-shot rule was introduced after the initial diagnostic runs. Those diagnostics are preserved separately and excluded from the main comparison. Changes across prompting protocols are larger than the observed GSM8K-CoT effect.

All twelve captures fit the streaming budget. The peak was 1,026,983,424 active bytes for the 32B reasoning checkpoint. [Read-only verification](results/reload.json) covers the six downstream exports and the MATH-500 subset hashes. The stock check requires at least 10% on GSM8K-CoT and 1% on MATH-500. These thresholds flag collapse on a small panel. They do not represent published full-benchmark scores.

## Reproduction

Use the three installed domain packages, Python 3.12 and an authenticated Modal client. From this directory, run the read-only checks before open measurements. Existing result records skip completed jobs.

```sh
python stage2_cli.py preflight
python develop.py screen
python develop.py capture
python develop.py develop
python develop.py freeze
python -S score_frozen.py
```

A development freeze requires complete open evidence. The registry key is `frontier_scale_deltas_and_cot_trajectory_cones:upstream_v1:stage2`. Reserved evaluation requires separate human approval of the scorer binding and a fresh reservation. An interrupted reservation stays spent. For offline replay of an export, supply `--registry-commitment` with the digest independently retrieved from the registry under the same key with `:commitment` appended. Never derive the authority from the submitted file.

## Compute

The [call ledger](results/compute.json) estimates $1.872 of L4 time at $0.80 per hour, including unsuccessful attempts. This estimate uses measured worker durations and excludes provisioning, CPU work and storage.
