# Held-out results for compact anchors, pooling and verifier purification

None of the three primary comparisons met the prespecified rule. Compact transport
gained 1.5625 percentage points on average, but its lower bound was negative.
The pool had higher four-choice log loss than the best single model despite
one more correct answer. The combined SmolLM2 edit passed the perplexity
gate and gained one correct answer in 256. Its lower bound was exactly zero.

## Paired comparisons

The panel contains 64 orbits with four equivalent phrasings each. Each of 10,000
bootstrap draws sampled 64 whole orbits with replacement, using the same indices
for every method and seed 87109. The Bonferroni one-sided lower limit is the
0.025/3 quantile. A primary result requires a lower limit strictly above zero.
Accuracy differences are fractions. Positive values favor the proposed method.

| Contrast | Estimate | One-sided lower limit | Met rule |
| --- | ---: | ---: | --- |
| A. Compact minus same-scale target accuracy | 0.015625 | -0.0322265625 | No |
| B. Best member minus pool choice NLL (nats) | -0.011764918453991413 | -0.025790733459871262 | No |
| C. Combined edit minus base accuracy | 0.00390625 | 0.0 | No |

## A. Compact-anchor transport

Each row compares target accuracies for one receiver and one Qwen2.5-1.5B
specialist. The contrast gives all four differences equal weight. Compact
transport subtracts the 0.5B base from the specialist. Same-scale transport
subtracts the 1.5B base.

| Receiver | Donor | Compact | Same scale | Difference (percentage points) |
| --- | --- | ---: | ---: | ---: |
| SmolLM2-360M | Coder | 30.46875% | 30.859375% | -0.390625 |
| SmolLM2-360M | Math | 33.984375% | 32.8125% | +1.171875 |
| TinyLlama-1.1B | Coder | 27.34375% | 25.78125% | +1.5625 |
| TinyLlama-1.1B | Math | 33.984375% | 30.078125% | +3.90625 |

The pure scale delta (Qwen2.5-1.5B - Qwen2.5-0.5B) uses no specialist. Its
target accuracy was 28.90625% on SmolLM2-360M and 23.4375% on TinyLlama-1.1B.
The two donor labels give identical results, so each receiver contributes
one scale control outside the primary contrast.

## B. Precision-weighted multi-family log-odds pooling

Choice negative log-likelihood (NLL) uses a four-way softmax over the
continuation scores per UTF-8 byte. For each draw, the scorer first averaged
each member's NLL over the sampled orbits. It selected the smallest of those
four means and subtracted the pool's mean NLL. Qwen2.5-Math had the lowest
NLL on the full panel. The table rounds the reported means to six decimals.

| Model | Choice NLL (nats) | Accuracy |
| --- | ---: | ---: |
| Qwen2.5-Coder-1.5B | 1.365670 | 34.765625% |
| Qwen2.5-Math-1.5B | 1.354785 | 42.96875% |
| SmolLM2-1.7B-Instruct | 1.370228 | 40.625% |
| TinyLlama-1.1B | 1.378794 | 23.828125% |
| Precision pool | 1.366550 | 43.359375% |

The secondary accuracy difference was 0.00390625 with a lower limit of
-0.12109375. This comparison subtracts the highest member accuracy from
pool accuracy and reselects the member in each draw.

## C. Standalone SmolLM2-360M

The orbit and verifier edit ran as a single model (N = 1). Execution feedback
on `fit` supplied training supervision. Zero verifiers ran at evaluation.
The native perplexity (PPL) gate required a ratio <= 1.01x the unmodified
base on the same 64 calibration passages. The combined edit passed with a
ratio of 1.0047658567660267. The unfiltered control matched its accuracy.

| Readout | Correct out of 256 | Accuracy | Native PPL | PPL ratio |
| --- | ---: | ---: | ---: | ---: |
| Unmodified base | 72 | 28.125% | 32.671631 | 1.000000 |
| Orbit averaging and verifier clamp | 73 | 28.515625% | 32.827339 | 1.004766 |
| Unfiltered self-distillation | 73 | 28.515625% | 32.836185 | 1.005037 |
| Matched-rank LoRA RFT | 72 | 28.125% | 32.629696 | 0.998716 |

These results concern four-choice prediction on this synthetic panel. The
calibration gate measures retention only on those 64 passages.

## Blinded reference protocol

1. The authorized prediction pass froze the scores and [receipt](unseal_receipt.json)
   before an independent reader received only the question sheet, with one
   phrasing per orbit.
2. The reader returned a separate key. The [pre-report audit](blinded_key_audit.json)
   found no duplicate JSON keys, an exact match to the 64 decimal IDs and only
   integer answers from 0 through 3. The offline scorer checked the claim and
   receipt, applied each answer to all four phrasings and wrote the
   [report](heldout_report.json) once. This step ran no inference or verifiers.

| Input | SHA-256 |
| --- | --- |
| `questions.json` | `7ea8744397265c943a841e356e23db61e0097cdbaeb0925d2c90d0d0065ae905` |
| `receipt.json` | `a347141c2044bbaec2f5db3af1918080a653d729665644608abb77c0cce778b3` |
| `predictions.safetensors` | `2612846042a697d35fafdc1668354f7a0af65ad84bdf221b4887960e2a946a07` |
| `reference_key.json` | `f458d5c9a6a0c137fa38a99272a9ca82d4816fed3cbb9b492276e361a731db14` |

## Offline replay

Run this Python snippet from this directory with PyTorch 2.14.0 on CPU.
The [ordered orbit scores](heldout_paired_orbits.json) preserve the member
losses separately so each draw can select its own best member. The first
index row gives the point estimate and stays out of the percentile calculation.

```python
import json
from pathlib import Path

import torch

data = json.loads(Path("heldout_paired_orbits.json").read_text())
report = json.loads(Path("heldout_report.json").read_text())
rows = data["orbits"]
assert len(rows) == len({row["orbit_id"] for row in rows}) == 64
rng = torch.Generator().manual_seed(87109)
draws = torch.randint(64, (10000, 64), generator=rng)
index = torch.cat([torch.arange(64)[None], draws])


def means(field, method=None):
    values = [row[field] if method is None else row[field][method] for row in rows]
    return torch.tensor(values, dtype=torch.float64)[index].mean(1)


def members(field):
    return torch.stack([means(field, name) for name in data["members"]])


pool = data["pool"]
samples = {
    "A": means("A"),
    "B": members("choice_nll").amin(0) - means("choice_nll", pool),
    "B_accuracy_secondary": means("accuracy", pool) - members("accuracy").amax(0),
    "C": means("C"),
}
for name, x in samples.items():
    lower = float(torch.quantile(x[1:], 0.025 / 3))
    assert {"estimate": float(x[0]), "lower": lower} == report["contrasts"][name]
    eligible = name != "C" or data["C_ppl_ratio"] <= 1.01
    print(name, float(x[0]), lower, eligible and lower > 0)
```
