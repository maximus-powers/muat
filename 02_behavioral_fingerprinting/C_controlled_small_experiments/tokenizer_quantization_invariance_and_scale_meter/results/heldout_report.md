# Confirmation

Across 40 teachers, log2-load R-squared was 0.996219. Maximum twin drift was 0.

| Precision | Median ratio | Maximum ratio | Below 5% | Recall at 1 |
|---|---:|---:|---:|---:|
| fp16 | 1.67% | 6.04% | 3/4 | 100.00% |
| int8 | 4.03% | 5.92% | 3/4 | 100.00% |
| nf4 | 29.40% | 36.73% | 0/4 | 75.00% |

Mean distances relative to each method's cross-model median. Lineage ranks compare base completion with chat responses.

| Method | Split | Paraphrase | Frame | Lineage ranks |
|---|---:|---:|---:|---|
| healed | 0.000000 | 0.6565 | 0.3194 | 1 |
| naive | 1.844807 | 0.6212 | 0.3143 | 1 |
| raw | 1.044804 | 0.5224 | 0.3138 | 1 |

| Model | Step | Rank fraction | Predicted log2 load | Warm seconds |
|---|---|---:|---:|---:|
| pythia-410m | final | 0.5282 | 0.5828 | 0.01810 |
| Qwen2.5-1.5B | final | 0.2822 | -0.6896 | 0.04832 |
| Qwen2.5-1.5B-Instruct | final | 0.3734 | -0.3852 | 0.04949 |
| SmolLM2-360M-Instruct | final | 0.4802 | 0.1178 | 0.02343 |

No clipping was applied. 0 estimates were outside the planted target interval. Real checkpoint load has no ground truth here.
