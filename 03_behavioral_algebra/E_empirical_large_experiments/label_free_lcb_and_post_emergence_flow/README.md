# Can prompt clusters identify a better specialist?

The validation router solved 224 of 250 items. Coder, selected on screen and probe, solved 212. The router switched on 65 items. The net difference came from symbolic mathematics (+8) and pharmacology (+4). Shuffling cluster assignments reduced the count to 197. These are development results after model selection on a templated panel.

## Panel and measurements

Hash generation keys before constructing prompts. Each domain contributes 20 screen, 40 probe, 40 unlabeled fit, 50 validation and 50 reserved items. Two phrasings per clinical association always travel together. The package checks IDs and hashed generation rows, combining screen and probe in its first block. The content check binds development prompt bytes and opaque reserved IDs. Only an authorized scorer can replace those commitments with actual prompt hashes. The fit block has no answer vector and does not participate in selection.

Python and two-table SQLite extend the fixed executable templates from [cross-family synthesis](../cross_family_llm_synthesis/). The Python candidates run against six deterministic reference cases. SQLite joins and aggregates must reproduce the ordered reference. Contest solutions use modular inversion, committee exclusion, root identities and rational expressions. Exact arithmetic checks the final result, not every line of a derivation. The logic solver enumerates all 64 interpretations of three unary predicates on two objects. Names serve as arbitrary predicate symbols. Four distinct options must yield exactly one accepted completion on labeled examples.

Pharmacology is a synthetic recall task with a fixed answer key. All options within an item have identical byte length, giving shortest and longest baselines of 25% with uniform tie breaking. Background references include [Nursing Pharmacology](https://www.ncbi.nlm.nih.gov/books/NBK595000/) and [antibiotic mechanisms](https://pmc.ncbi.nlm.nih.gov/articles/PMC5672523/). The questions are not a clinical decision tool. The panel repeats templates, all specialists saturate SQL, and limited sample size constrains generalization.

Use the exact revisions in revisions.json. The model order corresponds to Coder, Math, Instruct, TinyLlama, the three open Qwen sizes, the three Pythia sizes and the reserved Qwen endpoint. Each BF16 model scores identical candidate bytes. Check prefix and continuation decoding, right pad, sum real continuation log probabilities in FP32, divide by continuation byte length and normalize four scores in FP64. This follows the earlier study's byte observable. Treat the resulting nats as choice losses. The scores are conditional on the candidate list.

## Selection and ablations

Fit IDF and spherical k-means to hashed byte trigrams from 300 screen and probe prompts. No domain tags enter the proposed router. Admit all four specialists. Select the default by pooled accuracy. In each cluster compare paired correctness against that default. Subtract z times sample standard error from the mean gain. Singletons abstain. Use the largest strictly positive bound, breaking specialist ties by roster order. Select K and z on validation accuracy, then larger z and smaller K. The grid represents nominal one-sided 90%, 95% and 97.5% normal bounds. Adaptive selection, small clusters and correlated templates preclude a simultaneous coverage guarantee.

The 0.2.0 tagged comparison admits models below screen chance loss per domain, nominates by pooled loss and tunes margins 0, 0.01, 0.02, 0.05 and 0.10 on validation, favoring larger ties. The soft comparison exponentiates -32 times probe loss over admitted models. A uniform logarithmic pool and a seeded permutation of cluster assignments complete the controls. The selected K was 8 with z = 1.281551566.

## Scaling

Use nominal billions for Qwen and millions for Pythia. Each cluster must pass the four-choice chance loss gate on every open rung by 0.001 nats on screen and probe. Eligible counts were 233 for Qwen and 133 for Pythia on validation. Estimate the first log-size velocity in centered log probabilities. Minimize forward KL on the last open validation rung over multipliers 0, 1/32, 1/16, 1/8, 1/4, 1/2 and 1. Separately fit temperature on the middle rung to the last by cross entropy. Reuse the chosen multiplier and temperature for the next interval.

The 0.3.0 forecast multiplies the most recent velocity by the next log-size gap h and the selected multiplier, divided by 1 + (h times acceleration norm / speed)^2. Acceleration is the difference of adjacent velocities divided by the distance between their interval midpoints. Failed gates return the last distribution exactly. Only two source rungs exist for the open calibration comparison, so that comparison omits acceleration. It is an in-sample calibration diagnostic. The 0.2.0 unclamped secant uses the full log-gap ratio. The negative control reverses the damped step.

Qwen chose 0.25 and temperature 0.785896. Gated KL to observed 3B was 0.005777, below unchanged 1.5B at 0.005909 and above temperature at 0.005006. Pythia chose zero and temperature 1.597366. A fixed full step reduced Pythia KL from 0.048810 to 0.020071 with gating, still above unchanged 160M at 0.008946. The zero optimum prevents attributing the tuned Pythia result to gating alone. Task scores for the 7B forecasts use validation labels only. No observed 7B distribution was collected.

## Development history

An initial pilot used an exclusive-divisibility family and no exam preamble. Pooled Coder versus Math was 44 versus 42 on mathematics. Coder and Instruct tied at 55 on pharmacology. Initial validation counts by domain in panel order were as follows.

| Pilot | Python | SQL | Math | Clinical | Logic |
|---|---:|---:|---:|---:|---:|
| Coder | 50 | 50 | 34 | 46 | 30 |
| Math | 44 | 50 | 34 | 23 | 23 |
| Instruct | 39 | 50 | 36 | 46 | 30 |
| TinyLlama | 32 | 50 | 17 | 47 | 20 |
| Qwen 0.5B | 39 | 50 | 35 | 42 | 27 |
| Qwen 1.5B | 50 | 50 | 29 | 48 | 29 |
| Qwen 3B | 49 | 50 | 31 | 50 | 26 |
| Pythia 70M | 15 | 7 | 12 | 18 | 18 |
| Pythia 160M | 18 | 26 | 18 | 30 | 25 |
| Pythia 410M | 30 | 49 | 27 | 45 | 30 |

After seeing this panel, we tried answer and derivation formats on screen and probe, replaced the divisibility family with a second rational identity and prefixed clinical recall with "Exam question." All ten models were rerun. These choices favored specialist differentiation. The smaller prompt-format pilot gave Math 50 versus 48 and Instruct 54 versus 51 on their respective domains. With the complete 750-prompt batching schedule Math scored 51 versus 48 and Instruct 53 versus 51. These small changes are consistent with sensitivity to batching under BF16. Treat the complete collection as authoritative. Only the reserved evaluation can test transfer under the frozen design.

## Reproduction

Use Python 3.12, the versions in results/dev_freeze_manifest.json and an editable install of ../../behavioral-algebra. Set HF_HOME to /vol/hf_cache. Populate only the ten open pinned snapshots with tokenizer files, configuration and safetensors. In a new study state directory run `python collect.py`, `python develop.py` and `python freeze_dev.py` in that order. On retained state run only `python score_frozen.py` and the tests. The verifier checks source, state, snapshot and scorer hashes. Full validation tables and settings live in [development.json](results/development.json). Follow the [single-use protocol](stage2_scorer/README.md) only after separate authorization.
