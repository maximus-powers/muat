# Paired family results

This panel tests new full items in known templates with shared primitives and distractor patterns. On two-hop composites, downstream donor routing is template-based while the predicted hop-1 branch determines which hop-2 question is scored.

All and composite columns give final-answer accuracy. Both counts require both predictions to be correct.

|Method|All|Single|Composite|Both|General PPL ratio|Technical PPL ratio|Technical fires / 128|
|---|---:|---:|---:|---:|---:|---:|---:|
|base|24.08%|25.17%|23.00%|69|1.0000000|1.0000000|0|
|repack|26.58%|27.83%|25.33%|108|1.0571203|0.9950881|0|
|wide|23.92%|25.33%|22.50%|75|1.0000606|0.9986806|0|
|deep|23.83%|26.00%|21.67%|75|0.9964961|0.9987082|0|
|contrastive|24.17%|25.83%|22.50%|68|1.0000000|1.0000000|0|
|cosine|23.25%|25.33%|21.17%|62|1.0000000|1.0000000|0|
|donor0|25.25%|28.17%|22.33%|66|-|-|-|
|donor1|37.17%|41.33%|33.00%|151|-|-|-|
|donor2|24.08%|25.17%|23.00%|69|-|-|-|
|donor3|40.58%|42.83%|38.33%|204|-|-|-|
|donor4|26.00%|29.67%|22.33%|61|-|-|-|
|donor5|29.25%|31.17%|27.33%|115|-|-|-|
|donor6|29.33%|33.00%|25.67%|120|-|-|-|
|donor7|49.92%|52.17%|47.67%|257|-|-|-|
|donor8|45.83%|48.00%|43.67%|234|-|-|-|
|donor9|37.92%|39.00%|36.83%|176|-|-|-|
|lcb|48.67%|51.33%|46.00%|256|-|-|-|
|handoff|-|-|44.33%|238|-|-|-|
|shuffled|-|-|44.50%|236|-|-|-|

Selected dense arm is wide. Chaining switched donors on 315 cases and rescued 3 cases where no donor got both hops right.

The contrastive router fired on 100.00% of task prompts including all counterfactual branches.
The cosine router fired on 100.00% of task prompts including all counterfactual branches.

Differences and one-sided lower bounds are in percentage points. A and C require positive bounds under both the 80-family analysis and the 40 matched pairs, plus applicable gates. B and D use only the 40 composite families.

- A difference -2.667 pp. Gate passed = False. Original lower bound -5.500 pp. Paired lower bound -6.083 pp. Robust pass = False.
- B_width difference -0.833 pp. Gate passed = True. Original lower bound -3.000 pp. Pass = False.
- B_route difference -0.833 pp. Gate passed = True. Original lower bound -4.167 pp. Pass = False.
- C difference -1.250 pp. Gate passed = True. Original lower bound -4.417 pp. Paired lower bound -4.750 pp. Robust pass = False.
- D difference -3.333 pp. Gate passed = True. Original lower bound -8.500 pp. Pass = False.

## Single-hop accuracy by donor

|Checkpoint|Python|SQL|Math|Clinical|Logic|
|---|---:|---:|---:|---:|---:|
|HuggingFaceTB/SmolLM2-1.7B-Instruct|27.50%|33.33%|20.83%|24.17%|20.00%|
|Qwen/Qwen2.5-0.5B|30.83%|30.00%|35.00%|25.00%|20.00%|
|Qwen/Qwen2.5-1.5B|37.50%|33.33%|35.83%|21.67%|27.50%|
|Qwen/Qwen2.5-3B|37.50%|40.00%|36.67%|25.00%|25.83%|
|Qwen/Qwen2.5-Coder-3B|50.83%|55.83%|50.00%|25.00%|32.50%|
|Qwen/Qwen2.5-Coder-7B-Instruct|60.83%|74.17%|52.50%|30.00%|43.33%|
|Qwen/Qwen2.5-Math-1.5B|48.33%|50.00%|47.50%|29.17%|31.67%|
|Qwen/Qwen2.5-Math-7B-Instruct|58.33%|65.00%|56.67%|27.50%|32.50%|
|TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T|24.17%|40.00%|31.67%|28.33%|24.17%|
|mistralai/Mistral-7B-Instruct-v0.3|44.17%|58.33%|45.00%|23.33%|24.17%|
