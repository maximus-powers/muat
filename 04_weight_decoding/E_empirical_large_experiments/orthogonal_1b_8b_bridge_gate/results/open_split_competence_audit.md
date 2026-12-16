# Open split competence audit

Each cell gives accuracy and mean negative log probability in nats per correct answer byte. Each continuation is one ASCII letter after the fixed prompt. We use full vocabulary probabilities. Argmax selects the first maximum in ABCD order. Uniform guessing gives 25% expected accuracy.

## Screen (30 items per domain)

| Model | Python | SQL | Math | Clinical | Logic |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | 30.0% / 8.517 | 33.3% / 9.496 | 26.7% / 9.162 | 20.0% / 9.389 | 20.0% / 8.181 |
| Qwen2.5-Math-1.5B | 36.7% / 9.776 | 20.0% / 8.943 | 43.3% / 9.921 | 26.7% / 10.317 | 23.3% / 11.157 |
| SmolLM2-1.7B-Instruct | 23.3% / 8.962 | 23.3% / 9.914 | 50.0% / 10.952 | 33.3% / 10.357 | 26.7% / 12.271 |
| Qwen2.5-Coder-3B | 73.3% / 11.288 | 20.0% / 11.172 | 10.0% / 11.267 | 26.7% / 11.704 | 26.7% / 12.745 |
| TinyLlama-1.1B-intermediate-step-1431k-3T | 20.0% / 5.591 | 33.3% / 6.780 | 40.0% / 5.222 | 36.7% / 5.169 | 20.0% / 4.637 |
| Qwen2.5-1.5B | 56.7% / 9.702 | 20.0% / 9.239 | 26.7% / 10.313 | 16.7% / 9.809 | 20.0% / 10.429 |
| Qwen2.5-3B | 53.3% / 10.297 | 23.3% / 9.427 | 26.7% / 10.731 | 13.3% / 10.278 | 30.0% / 10.707 |
| mamba-1.4b-hf | 20.0% / 6.368 | 33.3% / 5.747 | 36.7% / 6.602 | 33.3% / 6.085 | 20.0% / 5.695 |

| Maximum | Python | SQL | Math | Clinical | Logic |
|---|---:|---:|---:|---:|---:|
| Accuracy | 73.3% | 33.3% | 50.0% | 36.7% | 30.0% |

## Validation (75 items per domain)

| Model | Python | SQL | Math | Clinical | Logic |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | 41.3% / 9.168 | 18.7% / 9.291 | 37.3% / 8.234 | 18.7% / 9.482 | 25.3% / 8.866 |
| Qwen2.5-Math-1.5B | 36.0% / 9.130 | 32.0% / 8.686 | 32.0% / 9.348 | 20.0% / 10.824 | 30.7% / 10.765 |
| SmolLM2-1.7B-Instruct | 34.7% / 8.365 | 33.3% / 9.954 | 44.0% / 10.410 | 16.0% / 11.487 | 34.7% / 11.920 |
| Qwen2.5-Coder-3B | 48.0% / 11.116 | 30.7% / 11.043 | 18.7% / 10.770 | 37.3% / 11.275 | 30.7% / 12.938 |
| TinyLlama-1.1B-intermediate-step-1431k-3T | 28.0% / 5.250 | 29.3% / 6.468 | 33.3% / 4.414 | 17.3% / 4.986 | 20.0% / 4.694 |
| Qwen2.5-1.5B | 28.0% / 10.387 | 25.3% / 9.210 | 18.7% / 10.096 | 37.3% / 9.967 | 20.0% / 10.807 |
| Qwen2.5-3B | 60.0% / 10.177 | 50.7% / 9.368 | 24.0% / 10.498 | 37.3% / 10.119 | 41.3% / 10.936 |
| mamba-1.4b-hf | 28.0% / 6.514 | 29.3% / 5.751 | 24.0% / 6.112 | 21.3% / 6.325 | 18.7% / 5.349 |

| Maximum | Python | SQL | Math | Clinical | Logic |
|---|---:|---:|---:|---:|---:|
| Accuracy | 60.0% | 50.7% | 44.0% | 37.3% | 41.3% |

## Ceiling and specialist comparisons

SQL peaked at 33.3% on screen and 50.7% on validation. Both are below the 95% ceiling criterion. The earlier SQL panel reached 100%. The panels differ, so this comparison describes task difficulty.

The table compares Coder, Math and SmolLM2 on validation. Unique counts credit a model only when both others miss. The union counts questions at least one model answered correctly. Selecting the right model per item would require an oracle.

| Domain | Leader among three | Best correct | Union correct | Coder unique | Math unique | SmolLM2 unique |
|---|---|---:|---:|---:|---:|---:|
| Python | Coder | 36 | 51 | 18 | 1 | 5 |
| SQL | SmolLM2 | 25 | 58 | 16 | 15 | 17 |
| Math | SmolLM2 | 33 | 51 | 6 | 12 | 18 |
| Clinical | Coder | 28 | 45 | 21 | 7 | 8 |
| Logic | SmolLM2 | 26 | 37 | 6 | 4 | 3 |

The outright leader repeated across splits in Python (Qwen2.5-Coder-3B), SQL (SmolLM2-1.7B-Instruct), Math (SmolLM2-1.7B-Instruct).
The proposed assignments (Coder for Python and SQL, Math for math, SmolLM2 for clinical) matched the sole leader on both splits in 1 of four domains.
Each split samples only two families per domain. Shared errors, letter preferences and sampling variation limit what these rankings can establish about specialization.

## Letter preferences

The table gives validation accuracy minus the expected accuracy after randomly permuting answer keys within each question family, in percentage points. This preserves each model's letter preferences and each family's answer frequencies. A model that always chooses one letter within a family scores zero after this adjustment.

| Model | Python | SQL | Math | Clinical | Logic |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | +16.0 | -1.7 | +0.0 | +0.3 | +0.2 |
| Qwen2.5-Math-1.5B | +8.8 | +5.8 | +11.1 | +2.0 | +9.6 |
| SmolLM2-1.7B-Instruct | +6.9 | -0.5 | +13.0 | -7.9 | +11.7 |
| Qwen2.5-Coder-3B | +21.5 | +11.3 | +0.3 | +10.1 | +8.5 |
| TinyLlama-1.1B-intermediate-step-1431k-3T | +0.0 | +0.0 | +5.3 | +0.0 | -0.4 |
| Qwen2.5-1.5B | +0.0 | +0.0 | +2.2 | +1.6 | +0.0 |
| Qwen2.5-3B | +33.4 | +27.0 | +7.5 | +8.0 | +18.0 |
| mamba-1.4b-hf | +5.0 | +0.0 | +3.2 | -3.0 | -3.0 |

Scores near zero can arise from a fixed letter preference even when raw accuracy exceeds 25%. Clearing the ceiling test alone cannot establish competence.

## Capture conventions

All eight checkpoints saw the same 1,125 open prompts without chat templates or added special tokens. Each fingerprint centers 4,096 logits over the shared UTF-8 continuations. Choice entropy conditions on ABCD. Prediction counts follow that order. Anchor losses predict every token after the first in each of 64 calibration, 32 general and 32 technical passages.

Transformers used bfloat16 and Mamba used float32. Probability calculations used float32. The JSON report records checkpoint revisions, input and capture hashes, letter counts and per-domain metrics.
