# Five-domain bridge study | Held-out results

**None of the three gates passed.** Routing gained seven correct answers over the best single donor, four in math and three in clinical questions. Its interval includes zero. The merged receiver gained one answer over the unchanged receiver but trailed the strongest small donor by 22. Unchanged 3B tracked the reserved 7B distribution more closely than the frozen forecast did.

## Confirmatory comparisons

Positive gains favor the proposed method. Each gate required a strictly positive adjusted lower bound. Accuracy gains are proportions. KL is in nats per item.

| Gate and contrast | Estimate | Adjusted lower | Adjusted upper | Decision |
|---|---:|---:|---:|---|
| A. Router minus best of 11 donors | 0.018666666666666665 | -0.019313418681839778 | 0.037837837837837895 | Fail |
| B. Merged minus best of six donors at or below 1.7B | -0.058666666666666645 | -0.13794594594594595 | -0.018875296348980608 | Fail |
| C. Best control KL minus forecast KL | -0.03518676078306767 | -0.06532163400995324 | -0.004646614438442881 | Fail |

The 375 held-out items cover 10 reserved families, two per domain with 37 and 38 items. The paired family bootstrap drew two whole families with replacement within each domain, weighted items equally within each resampled domain and averaged the five domains equally. Each of 10,000 draws reselected the best comparator for each contrast. Seed 513071 yielded all 243 distinct family multiplicity patterns. Percentile bounds use 0.025/3 per tail across the three tests. Only two independent families per domain limit precision and generalization.

## Accuracy

Each domain has 75 items. Entries are percentages rounded to two decimals. The last column gives exact totals. See [checkpoint revisions](../revisions.json) and [paired observations](heldout_paired_vectors.json).

| Checkpoint or predictor | Python | SQL | Math | Clinical | Logic | Overall | Correct / 375 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | 2.67 | 17.33 | 18.67 | 29.33 | 16.00 | 16.80 | 63 |
| Qwen2.5-Math-1.5B | 0.00 | 61.33 | 28.00 | 30.67 | 17.33 | 27.47 | 103 |
| SmolLM2-1.7B-Instruct | 6.67 | 38.67 | 25.33 | 28.00 | 14.67 | 22.67 | 85 |
| Qwen2.5-Coder-3B | 36.00 | 34.67 | 21.33 | 30.67 | 42.67 | 33.07 | 124 |
| TinyLlama-1.1B-intermediate-step-1431k-3T | 29.33 | 42.67 | 29.33 | 29.33 | 13.33 | 28.80 | 108 |
| Qwen2.5-1.5B | 24.00 | 34.67 | 22.67 | 17.33 | 36.00 | 26.93 | 101 |
| Qwen2.5-3B | 16.00 | 52.00 | 26.67 | 24.00 | 38.67 | 31.47 | 118 |
| mamba-1.4b-hf | 4.00 | 58.67 | 22.67 | 28.00 | 21.33 | 26.93 | 101 |
| Qwen2.5-Coder-7B-Instruct | 44.00 | 81.33 | 32.00 | 26.67 | 50.67 | 46.93 | 176 |
| Qwen2.5-Math-7B-Instruct | 0.00 | 58.67 | 38.67 | 29.33 | 16.00 | 28.53 | 107 |
| Mistral-7B-Instruct-v0.3 | 16.00 | 69.33 | 21.33 | 29.33 | 40.00 | 35.20 | 132 |
| Router | 44.00 | 81.33 | 37.33 | 30.67 | 50.67 | 48.80 | 183 |
| Merged SmolLM2 | 6.67 | 38.67 | 25.33 | 29.33 | 14.67 | 22.93 | 86 |

**Gate A** is label-free at inference only. The router used 450 labeled screen and probe rows. Validation selected the 16-cluster precision pool with z = 1.96. Qwen2.5-Coder-7B-Instruct was the strongest single donor on the held-out panel.

**Gate B** used the full small-model group, including the receiver. TinyLlama-1.1B-intermediate-step-1431k-3T led this group with 108/375 correct (28.80%). For the selected rank-32 edit at step 0.125, [Stage 1 perplexity ratios](validation_summary.json) compare merged with unchanged SmolLM2.

| Prose panel | PPL ratio | Interpretation |
|---|---:|---|
| Calibration | 0.9995404569709674 | Feasibility, cap 1.0100 |
| General | 1.0055687023014503 | Feasibility, cap 1.0100 |
| Technical | 1.0012524710202921 | Descriptive |

Calibration supplied anchor moments. After the calibration-only candidates failed the general cap, general prose participated in step acceptance. Neither cap measures independent transfer.

## Scale forecast

**Gate C** tested the frozen abstention rule. Stage 1 selected damping 0.0 and enabled 0/8 clusters. The forecast therefore equals temperature scaling on every item, so `min(control KL) - forecast KL <= 0` by construction. This test cannot establish how active extrapolation performs.

| Predictor | Forward KL from base 7B | Answer NLL |
|---|---:|---:|
| Forecast | 0.04105270160099374 | 1.4445171892323867 |
| Temperature-scaled 3B | 0.04105270160099374 | 1.4445171892323867 |
| Unchanged 3B | 0.005865940817926065 | 1.3913708977075925 |

Both losses are in nats per item. The descriptive best-control NLL minus forecast NLL was -0.05314629152479422, with bounds [-0.11204425633535364, 0.0]. Positive temperature scaling preserves the 3B answer ranking, so all three predictors share the Qwen2.5-3B accuracy row. The reserved endpoint, `Qwen/Qwen2.5-7B` at `d149729398750b98c0af14eb82c78cfe92750796`, supplied the reference distribution. The frozen scorer did not export endpoint correctness.

## Execution and replay

Attempt 1 spent its claim and aborted at Sandbox `Volume.commit()` before data access, with 0 held-out items loaded, 0 base-7B cache entries and no results. Attempt 2 used one mounted L40S `@app.function` with zero retries. A separate reader verified a 46-byte scratch commit before reservation. The worker committed the recovery claim and read back both dictionary entries and locks before scoring. Both claims remain spent.

A fresh reader verified the three committed JSON files by size and SHA-256. The [recovery receipt](heldout_recovery_receipt.json) links the two attempts. The [summary](heldout_summary.json) retains scorer binding `56d2ca8bbf525fb6c732b30bd6a06fdbfe6480430777efc1ac0257e0949b5c57`. From the study directory, run `python -S score_frozen.py replay --verify` to reproduce the paired contrasts without Git, model weights or a mounted volume.
