# Can a blockwise edit improve multi-step reasoning?

This experiment compares three instruction models with their own edited and merged descendants. Each model uses its native chat template. The earlier first-token arithmetic experiment remains in version history and contributes no training or evaluation results.

## Development data

[Checkpoint revisions and weight hashes](models.json) fix SmolLM2-1.7B-Instruct, Qwen2.5-1.5B-Instruct, Qwen2.5-3B-Instruct and a Mamba functional donor. The [split plan](splits.json) separates 256 worked GSM8K training examples, 16 selection examples, eight covariance examples, 64 calibration questions and the evaluation panels. Open and reserved samples contain 82 and 164 items respectively.

The blinded check screens exact matches, word n-grams, 50-character windows, syntax, tokenizer eight-grams and cosine similarity before any reservation. Long MuSR narratives shared too much vocabulary under the default dense projection. The compiler screen uses signed hashed word pairs with a 0.50 ceiling, and tests the narrative apart from the repeated question format. The open MBPP sample was reduced to eight to leave 16 eligible reserved items. These choices preceded model scoring. Screening cannot rule out pretraining contamination.

## Intervention

At two intermediate line endings and the final answer, collect aligned logits for punctuation, whitespace and EOS. Donors compete by cluster on continuation and stop likelihood. The global control averages their aligned scores. The Mamba control uses raw continuation on its own tokenizer. Only instruction models receive chat wrappers.

The compiler acts on 32 selected SwiGLU channels per block. It protects the observed covariance span, applies a damped solve with OBS compensation and raises the final EOS target. Export folds the split reads into expanded gate, up and down projections. The primary arm selects among four successive Gauss-Seidel sweeps on the separate selection set. Controls use stale updates, one sweep, greedy scale selection, the last two blocks, an unregularized cold split, global averaging and the Mamba target. Arcee mergekit combines the single-sweep and fused exports with an unedited expansion as reference for methods that need one.

Greedy calibration stops at the first native EOS or the 1,536-token limit. Admission requires at least 64 rollouts, a perplexity ratio at most 1.005, no increase in repeated token four-grams and at least 50% EOS completion with at most a one percentage point loss. Preserve rejected arms in the evidence.

## Downstream measures

Use upstream lm-eval for GSM8K-CoT, the seven Minerva subjects, IFEval and the three MuSR subtasks. LightEval evaluates MATH-500 with its own prompt and metric on selected rows. EvalPlus generates MBPP samples using its Hugging Face decoder with a 1,536-token budget, then evaluates the fresh sample file. Each arm and task has a new output directory. A zero stock score on a benchmark stops qualification. The small panels serve as sanity checks and have high sampling uncertainty.

## Stock results and stopping decision

SmolLM2 failed the open sanity check. The rule requires at least 10% on GSM8K-CoT and 1% on each other task, including each individual subject. These small-panel thresholds detect collapse. They are not estimates of published full-benchmark accuracy.

| SmolLM2-1.7B-Instruct | Correct | Open items |
| --- | ---: | ---: |
| GSM8K-CoT | 4 | 16 |
| MATH-500 | 4 | 16 |
| IFEval, strict prompt accuracy | 7 | 16 |
| MBPP+ | 1 | 8 |
| MuSR, murder mysteries | 2 | 4 |
| MuSR, object placements | 0 | 4 |
| MuSR, team allocation | 0 | 4 |
| Minerva, intermediate algebra | 1 | 2 |
| Minerva, each of the other six subjects | 0 | 2 |

The other stock runs scored 9/16 and 13/16 on GSM8K-CoT for Qwen2.5-1.5B-Instruct and Qwen2.5-3B-Instruct respectively. SmolLM2 stopped naturally on all 64 calibration prompts, with perplexity 2.9104 and a repeated four-gram rate of 14.34%. The IFEval reader initially missed the metric suffix. The [stock record](results/stock_0.json) includes the recovery call that checked the saved sample IDs and prompts and read the aggregate without repeating inference.

Two MuSR zeroes stopped qualification. Already dispatched stock runs also found six zeroes across Minerva subjects. With only two to four items per subtask, these zeroes do not establish a population accuracy of zero. No edited or merged model was evaluated. There is no evidence for a compiler gain or a relative retention claim. The [stop record](stock_abort.json) binds the evidence and blocks a candidate freeze. The reserved panel remains sealed under `fused_gauss_seidel_obs_compiler_ablation_1b_3b:upstream_v1:stage2`.

## Reproduction

Use Python 3.12 or later from this directory. Offline replay needs only the standard library. The optional live checks require the three installed domain packages and an authenticated Modal client.

```sh
python stage2_cli.py preflight
python develop.py screen
python -S score_frozen.py
```

The development and freeze commands reject the failed stock panel. A freeze requires all 39 exports, their calibration results and upstream evidence. A separate human approval must match the binding in the claim registry. The worker commits and reloads its exclusive lock and rechecks checkpoint hashes before evaluating reserved rows. A failed reservation stays spent. Offline replay of an export requires the independent registry commitment.

## Compute

The [call ledger](results/compute.json) estimates $0.405 of L4 time at $0.80 per hour, including unsuccessful attempts. This estimate uses measured worker durations and excludes provisioning, CPU work and storage.
