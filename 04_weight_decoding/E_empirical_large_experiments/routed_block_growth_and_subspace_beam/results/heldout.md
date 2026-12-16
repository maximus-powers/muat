# Held-out routing and beam search

On SmolLM2-360M, the eight-block router answered 59 of 256 questions correctly.
The same-rank merged head answered 48. Routing corrected 13 errors and
introduced two. The net gain came from logic (eight questions) and SQLite
(three). Both heads scored below the 25% accuracy expected from uniform
guessing among four digits.

The width-32 beam reduced forward KL to the specialist pool compared with
four-step greedy search. Both answered 49 questions correctly. The beam
corrected four errors and introduced four. Closer agreement with the pool
did not increase the total number of correct answers.

## Frozen decisions

Both primary tests used SmolLM2. The [scoring rule](../stage2_scorer/README.md)
requires a positive one-sided 98.75% lower confidence bound. For A, the
router also had to keep the calibration perplexity ratio at or below 1.005.
Its ratio was 1.0. Accuracy differences are proportions. KL is in nats.

| Contrast | Estimate | Lower bound | Descriptive two-sided 95% interval | Decision |
| --- | ---: | ---: | --- | --- |
| A. Routed minus merged accuracy | 0.04296875 | 0.01171875 | [0.015625, 0.0703125] | Pass |
| B. Greedy minus beam forward KL | 0.009119426651795383 | 0.003856600726831126 | [0.0044809028963133804, 0.013764126348530565] | Pass |

## Matching edit storage

The rank-64 router and rank-69 fixed GSVD head each used 132,496 floats on
SmolLM2 and 123,664 on Qwen2.5-0.5B. Both arms met the calibration cap on
both receivers. These comparisons are descriptive. They do not change the
primary decisions.

| Routed minus GSVD accuracy | Estimate | Lower bound | Descriptive two-sided 95% interval | Positive after matching |
| --- | ---: | ---: | --- | --- |
| SmolLM2-360M | 0.04296875 | 0.01171875 | [0.015625, 0.0703125] | Yes |
| Qwen2.5-0.5B | 0.02734375 | -0.04296875 | [-0.03515625, 0.08984375] | No |

On Qwen, routing corrected 39 errors and introduced 32 relative to GSVD.
The lower bound includes a possible loss. On SmolLM2 both fixed heads
achieved lower KL than the router despite answering fewer questions correctly.

## Results by domain

Each domain has 64 questions. The columns count correct next-digit predictions.
KL measures divergence from the specialist pool to the receiver on 4,096
shared tokens. The last column uses the frozen calibration passages.

| Receiver and edit | Python | SQLite | Math | Logic | Total | Mean KL | Anchor PPL ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolLM2 routed | 14 | 12 | 15 | 18 | 59 | 0.322566 | 1.000000 |
| SmolLM2 merged | 14 | 9 | 15 | 10 | 48 | 0.287677 | 0.995794 |
| SmolLM2 beam, depth 4 | 14 | 11 | 15 | 9 | 49 | 0.309671 | 1.000000 |
| SmolLM2 greedy, depth 4 | 14 | 9 | 18 | 8 | 49 | 0.318791 | 1.000000 |
| SmolLM2 greedy, depth 16 | 14 | 13 | 16 | 9 | 52 | 0.448742 | 1.000000 |
| SmolLM2 matched GSVD | 14 | 9 | 15 | 10 | 48 | 0.289351 | 0.995434 |
| Qwen routed | 19 | 30 | 13 | 12 | 74 | 0.141273 | 1.000000 |
| Qwen merged | 22 | 25 | 18 | 4 | 69 | 0.399344 | 0.996748 |
| Qwen beam, depth 4 | 14 | 23 | 18 | 4 | 59 | 0.345648 | 1.000000 |
| Qwen greedy, depth 4 | 15 | 23 | 18 | 4 | 60 | 0.408141 | 1.000000 |
| Qwen greedy, depth 16 | 13 | 24 | 15 | 10 | 62 | 0.216799 | 1.000000 |
| Qwen matched GSVD | 22 | 23 | 18 | 4 | 67 | 0.402933 | 0.996729 |

## Router activity on development prose

These diagnostics replay frozen development measurements. A token counts
when a gate fires before step scaling. A passage counts if any token fires.
Perplexity uses the full native vocabulary. Both routers fired on 31 of 32
technical passages despite perplexity ratios close to one.

| Router and panel | Tokens firing | Passages firing | PPL ratio |
| --- | ---: | ---: | ---: |
| SmolLM2 calibration | 0/744 | 0/64 | 1.000000 |
| SmolLM2 general | 0/660 | 0/32 | 1.000000 |
| SmolLM2 technical | 61/795 | 31/32 | 1.000246 |
| Qwen calibration | 0/744 | 0/64 | 1.000000 |
| Qwen general | 39/660 | 29/32 | 0.999996 |
| Qwen technical | 307/791 | 31/32 | 0.999808 |

## Paired estimates

The [ordered observations](heldout_paired_vectors.json) follow the
[manifest](dev_freeze_manifest.json) held-out order. Each of 10,000 draws
resampled 64 paired differences with replacement within each of the four
domains using seed 37829. Replaying the vectors reproduced all four estimates
and their 1.25th percentiles exactly. The additional 2.5th and 97.5th
percentiles describe uncertainty and had no role in the decisions.

The comparisons concern frozen edits on four families of generated questions.
The held-out panel has no unmodified receiver arm. It cannot establish a gain
over the original model or an improvement in unrestricted generation.
