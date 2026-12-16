# Paired family results

This panel tests new full items in known templates with shared primitives and distractor patterns. On two-hop composites, downstream donor routing is template-based while the predicted hop-1 branch determines which hop-2 question is scored.

All and composite columns give final-answer accuracy. Both counts require both predictions to be correct.

|Method|All|Single|Composite|Both|General PPL ratio|Technical PPL ratio|Technical fires / 128|
|---|---:|---:|---:|---:|---:|---:|---:|
|base|27.29%|29.17%|25.42%|30|1.0000000|1.0000000|0|
|repack|32.08%|33.33%|30.83%|47|0.9930842|0.9965908|0|
|wide|28.12%|31.25%|25.00%|29|0.9987208|1.0003651|0|
|deep|27.92%|30.42%|25.42%|33|1.0019945|1.0006860|0|
|contrastive|28.54%|29.17%|27.92%|30|1.0000000|1.0000000|0|
|cosine|28.33%|29.58%|27.08%|32|1.0000000|1.0000000|0|
|donor0|24.79%|25.83%|23.75%|20|-|-|-|
|donor1|45.00%|47.92%|42.08%|89|-|-|-|
|donor2|27.29%|29.17%|25.42%|30|-|-|-|
|donor3|39.38%|38.33%|40.42%|76|-|-|-|
|donor4|30.42%|31.67%|29.17%|32|-|-|-|
|donor5|32.50%|33.33%|31.67%|37|-|-|-|
|donor6|30.83%|31.67%|30.00%|60|-|-|-|
|donor7|43.33%|44.58%|42.08%|85|-|-|-|
|donor8|47.71%|47.08%|48.33%|105|-|-|-|
|donor9|45.42%|49.17%|41.67%|81|-|-|-|
|lcb|53.33%|53.75%|52.92%|117|-|-|-|
|handoff|-|-|50.42%|113|-|-|-|
|shuffled|-|-|48.75%|110|-|-|-|

Selected dense arm is wide. Chaining switched donors on 174 cases and rescued 4 cases where no donor got both hops right.

The contrastive router fired on 100.00% of task prompts including all counterfactual branches.
The cosine router fired on 100.00% of task prompts including all counterfactual branches.

Validation results are descriptive. They cannot confirm a claim.

Differences and one-sided lower bounds are in percentage points. A and C require positive bounds under both the 80-family analysis and the 40 matched pairs, plus applicable gates. B and D use only the 40 composite families.

- A difference -3.958 pp. Gate passed = True. Original lower bound -8.750 pp. Paired lower bound -9.167 pp. Robust pass = False.
- B_width difference +0.417 pp. Gate passed = True. Original lower bound -2.500 pp. Pass = False.
- B_route difference -2.500 pp. Gate passed = True. Original lower bound -7.083 pp. Pass = False.
- C difference +5.625 pp. Gate passed = True. Original lower bound +0.625 pp. Paired lower bound +0.000 pp. Robust pass = False.
- D difference +1.667 pp. Gate passed = True. Original lower bound -4.583 pp. Pass = False.

## Single-hop accuracy by donor

|Checkpoint|Python|SQL|Math|Clinical|Logic|
|---|---:|---:|---:|---:|---:|
|HuggingFaceTB/SmolLM2-1.7B-Instruct|29.17%|43.75%|29.17%|18.75%|25.00%|
|Qwen/Qwen2.5-0.5B|35.42%|35.42%|22.92%|16.67%|18.75%|
|Qwen/Qwen2.5-1.5B|33.33%|39.58%|31.25%|25.00%|37.50%|
|Qwen/Qwen2.5-3B|27.08%|43.75%|29.17%|20.83%|37.50%|
|Qwen/Qwen2.5-Coder-3B|47.92%|58.33%|41.67%|16.67%|27.08%|
|Qwen/Qwen2.5-Coder-7B-Instruct|54.17%|72.92%|45.83%|18.75%|31.25%|
|Qwen/Qwen2.5-Math-1.5B|50.00%|75.00%|47.92%|31.25%|35.42%|
|Qwen/Qwen2.5-Math-7B-Instruct|54.17%|75.00%|54.17%|22.92%|29.17%|
|TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T|33.33%|43.75%|29.17%|22.92%|29.17%|
|mistralai/Mistral-7B-Instruct-v0.3|62.50%|70.83%|47.92%|33.33%|31.25%|
