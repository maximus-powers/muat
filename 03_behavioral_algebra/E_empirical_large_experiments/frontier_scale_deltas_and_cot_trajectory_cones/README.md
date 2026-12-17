# Does a reasoning trajectory transfer across scales?

The intervention changes two output rows of a 1.5B or 3B Qwen2.5 receiver. It asks whether the geometry of a larger model's reasoning traces changes downstream performance. The traces are teacher-forced solutions, so these observations cannot establish how the model would reason by itself.

## Measurements

The [checkpoint list](models.json) and [weight digests](metadata.json) pin the snapshots. Indices 2 through 13 cover the base ladder from 1.5B to 32B, the corresponding instruction or reasoning models and two code models. The two smaller entries are historical metadata. A single-layer streamer verifies every weight shard before use. The limit of 1,100,000,000 active CUDA bytes applies to activation capture, distinct from full-model generation by the upstream evaluators.

For each of 64 open GSM8K training problems, measure the final normalized hidden state after the question, two intermediate steps and the completed solution. Instruction and reasoning models use their own generation templates. Base models continue the raw question. A newline versus period log-probability difference records a local continuation preference. It is never used for benchmark credit.

Remove the rank-two scale span of the five base models from the reasoning-minus-base 32B contrast. Orient 32 receiver directions by the corresponding instruction contrast. Project by nonnegative least squares and constrain the RMS shift on the fit panel to 0.25. The two updates are opposite. Untying the output head preserves input embeddings. [Projection measurements](results/projection.json) describe the fitted updates. The code checkpoints and intermediate reasoning checkpoint provide descriptive captures outside the fit.

## Evaluation

The [screened indices](splits.json) select 16 open and 32 reserved items per task. Review raw continuation against its own unedited checkpoint. Report the instruction model separately. GSM8K-CoT uses the upstream eight examples and flexible extraction. MATH-500 uses the upstream LightEval problem prompt and pass-at-one metric. Each generation has a 1,536-token budget. A small sample can detect a broken pipeline but cannot support broad capability claims.

## Screening before reservation

**Reserved evaluation remains sealed.** The [dense screen](results/semantic.json) uses a study-specific cutoff of 0.85 for mean-pooled MiniLM embeddings. The sparse lexical screen keeps its 0.50 cutoff. We changed the dense cutoff after inspecting the [original screen](results/semantic_at_050.json) and before reservation. At 0.50, the original screen flagged 759 pairs, including 45 between open and reserved items. We retained every bank and derived the new counts from the recorded maxima. The open versus reserved maximum was 0.6232. The maximum across all 15 bank comparisons was 0.6901. Consequently zero pairs reached 0.80 or 0.85. Exact, word n-gram, token 8-gram, 50-character and AST overlap counts were all zero.

The [evaluator](cone_eval/) requires the dense and lexical screens to pass and at least one eligible edited versus stock comparison. The freeze records eligibility for every checkpoint and task. After authorized reservation the worker commits and reloads the volume, verifies the lock and registry, then hashes all twelve captures and every checkpoint file again before scoring. It evaluates eligible stock checkpoints before edited checkpoints.

The [Min-K% certificate](results/mink.json) records natural and renamed token log probabilities. The first open GSM8K-CoT item (378) changes Lindsay to Marissa. The first open MATH-500 item (414) changes the variable a to b. The screen uses raw question text, without answers, and subtracts the twin's mean bottom 20% token log probability from the original's. The package requires thirteen benchmark pairs. Only the two measured benchmarks determine eligibility here.

| Checkpoint | GSM8K-CoT gap | MATH-500 gap |
| --- | ---: | ---: |
| 1.5B base | -1.8772 | -0.3234 |
| 1.5B cone | -1.8765 | -0.3234 |
| 1.5B Instruct | -1.5077 | -0.1993 |
| 3B base | 0.0596 | 0.4711 |
| 3B cone | 0.0664 | 0.4710 |
| 3B Instruct | 0.1541 | 0.4168 |
| 32B base | 0.1974 | 2.0198 |
| 32B R1-Distill | -0.3048 | 0.0007 |

The screen requires a gap strictly below 2.0. The 32B base failed only on MATH-500. The other 15 cells passed. Both edits use the 32B base in the scale span and in the reasoning contrast. We therefore quarantine both edited MATH-500 evaluations and retain the four stock and instruction references. All six GSM8K-CoT evaluations remain eligible. Only GSM8K-CoT can support a reserved edit comparison. The open results below include the original MATH-500 edits for transparency.

The matrix covers the evaluated checkpoints and both endpoints of the 32B contrast. It gives no independent Min-K% measurement for the intermediate 7B and 14B base models in the scale span. One pair per benchmark gives a limited diagnostic. Neither a pass nor a failure proves training-set membership. These measurements used CPU inference and no reserved answers.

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

LightEval 0.13.0 supplies the prompt, stopping behavior and answer extractor. The local task selects the pinned rows, sets the generation budget and configures the published demonstrations. The archived runs explicitly supplied an empty stop list. The local task now inherits the upstream default of no stop strings. The base and edited checkpoints received the four published Minerva examples through LightEval's sequential few-shot sampler for MATH-500. Instruction checkpoints used zero examples with their chat template. Earlier zero-shot base and edit diagnostics tied at 7/16 at 1.5B and 8/16 at 3B. The four-shot rule was introduced after the initial diagnostic runs. Those diagnostics are preserved separately and excluded from the main comparison. Changes across prompting protocols are larger than the observed GSM8K-CoT effect.

All twelve captures fit the streaming budget. The peak was 1,026,983,424 active bytes for the 32B reasoning checkpoint. [Read-only verification](results/reload.json) covers the six downstream exports and the MATH-500 subset hashes. The stock check requires at least 10% on GSM8K-CoT and 1% on MATH-500. These thresholds flag collapse on a small panel. They do not represent published full-benchmark scores.

## Reproduction

Use the installed behavioral-fingerprinting and behavioral-algebra packages, Python 3.12 and an authenticated Modal client. Run the canary script inside a CPU worker with the read-only volume at `/vol` and read access to the claim registry. Run the other commands from the study directory. Existing result records skip completed jobs.

```sh
python stage2_cli.py preflight
python develop.py screen
python canary_score.py
python develop.py capture
python develop.py develop
python develop.py freeze
python -S score_frozen.py
```

A development freeze requires complete open evidence. The registry key is `frontier_scale_deltas_and_cot_trajectory_cones:upstream_v1:stage2`. Reserved evaluation requires independent registry approval bound to the exact scorer digest and a fresh reservation. The authorization must be a human-issued UUIDv4 prefixed with `human:`. An interrupted reservation stays spent. For offline replay of an export, supply `--registry-commitment` with the digest independently retrieved from the registry under the same key with `:commitment` appended. Never derive the authority from the submitted file.

## Compute

The [call ledger](results/compute.json) estimates $1.872 of L4 time at $0.80 per hour, including unsuccessful attempts. This estimate uses measured worker durations and excludes provisioning, CPU work and storage.
