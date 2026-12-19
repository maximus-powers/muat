# Weight-free replay inputs

Run `python -m tooling.prescale_readiness replay --verify` from the repository
root. The [catalog](../../../tooling/prescale_readiness/EXPERIMENTS.md) lists
the analyses and their limits. No checkpoint, tokenizer, optimizer state or
download is needed. All NumPy archives load with `allow_pickle=False`.

## Response panel

- [b1_prompt_bank.json](b1_prompt_bank.json) preserves the original prompt
  bank bytes, five observation orders and the 256 held-out item indices.
  Its SHA-256 is `0359a80aed81c0305701226494121268495c453266db19c357c8754f92e06183`.
- [b1_responses_and_panel.npz](b1_responses_and_panel.npz) contains the 200
  accepted indices, FP32 `byte_nll[200,768,4]` and the original completion
  JSON bytes as `complete`. The completion SHA-256 is
  `176ea37e222d53254633ab289d67d4e0bca086afa9e282304f5c8ff0f23350da`.
  This digest identifies the ledger of 224 receipt hashes. Each accepted
  row also reproduces the original NPZ hash in [panel.json](../probe_saturation/panel.json).

## Multichannel panel

[multichannel_200_manifest.json](multichannel_200_manifest.json) binds row
index, family, declared parent and split to the same panel. It retains the
200 receipt hashes, 200 archive hashes, the two archive member orders and
the completion record. Its original sorted, two-space JSON serialization
with a final newline has SHA-256
`2f55793135c02bbf8f46819cd6ca8308304314c7016f562fc7b247a5c6accf14`.

[multichannel_200_bundle.npz](multichannel_200_bundle.npz) stores the
following data per model, in the same order as the four-choice tensor.

| Fields | Shape and meaning |
| --- | --- |
| `observation`, `target` | 96 and 32 rows of byte NLL, entropy and logit gap. Average each four consecutive target NLLs to obtain eight domain means. |
| `last_gram`, `mean_gram` | Four symmetric 64 by 64 matrices per pooling method. Each upper triangle includes the diagonal in NumPy row order. Four little-endian byte planes have shape [4,200,4,2080]. |
| `*_rank`, `*_drift`, `*_drift_valid` | Four ranks and three 64-component drift vectors with masks per pooling method. |
| `greedy`, `fixed`, `replay` | 32 trajectories of 16 steps with three measurements per step and matching integer ID arrays. |
| `*_valid` | Observation, target, relational and trajectory validity. The primary analysis requires every target to pass lossless UTF-8 round-trip checks. |
| `receipts`, `legacy` | Compact JSON as byte arrays, including exclusion reasons and 28 original eligibility sidecars. |

The verifier reconstructs all 200 original multichannel archives in memory.
Compression preserves every bit. The Gram triangles alone occupy about
10 MB compressed. Rounding them would change the frozen design hashes.

## Historical checksums

[SHA256SUMS](SHA256SUMS) covers the six data files. [study_checksums.json](study_checksums.json)
pins the original study checksum lists, the LoRA v2 receipt map and the
current versions of files that changed between studies.
[historical_pins.npz](historical_pins.npz) stores 14 superseded file versions
as byte arrays named by SHA-256. Three come from `a08fbd4`, nine from
`9ee5800` and two from `470ec27`. The verifier hashes each historical version
as data and checks the live file separately. It never executes archived code.
