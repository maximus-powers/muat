# Development validation

Across 40 teachers, log2-load R-squared was 0.998224. Maximum twin drift was 0.

| Precision | Median ratio | Maximum ratio | Below 5% | Recall at 1 |
|---|---:|---:|---:|---:|
| fp16 | 2.13% | 55.69% | 10/12 | 91.67% |
| int8 | 4.94% | 56.39% | 6/12 | 100.00% |
| nf4 | 25.74% | 73.35% | 0/12 | 91.67% |

Mean distances relative to each method's cross-model median. Lineage ranks compare base completion with chat responses.

| Method | Split | Paraphrase | Frame | Lineage ranks |
|---|---:|---:|---:|---|
| healed | 0.000000 | 0.5454 | 0.3850 | 1, 4, 1 |
| naive | 2.890826 | 0.5350 | 0.3779 | 1, 4, 1 |
| raw | 0.994049 | 0.3886 | 0.3046 | 7, 1, 5 |

| Model | Step | Rank fraction | Predicted log2 load | Warm seconds |
|---|---|---:|---:|---:|
| pythia-160m | step1000 | 0.3017 | -0.6836 | 0.01035 |
| pythia-160m | step72000 | 0.4166 | -0.4216 | 0.01063 |
| pythia-160m | final | 0.4950 | 0.1248 | 0.01089 |
| SmolLM2-135M | final | 0.3976 | -0.4177 | 0.02127 |
| Qwen2.5-0.5B | final | 0.3335 | -0.7045 | 0.02061 |
| TinyLlama-1.1B-intermediate-step-1431k-3T | final | 0.3284 | -0.8431 | 0.03647 |
| SmolLM2-135M-Instruct | final | 0.4288 | -0.3790 | 0.02151 |
| SmolLM2-360M | final | 0.4455 | -0.2189 | 0.02252 |
| SmolLM2-1.7B | final | 0.3476 | -0.5930 | 0.05794 |
| SmolLM2-1.7B-Instruct | final | 0.3978 | -0.3272 | 0.05591 |
| Qwen2.5-0.5B-Instruct | final | 0.3789 | -0.6159 | 0.02010 |
| Qwen2.5-3B | final | 0.3257 | -0.7889 | 0.09233 |

No clipping was applied. 0 estimates were outside the planted target interval. Real checkpoint load has no ground truth here.
