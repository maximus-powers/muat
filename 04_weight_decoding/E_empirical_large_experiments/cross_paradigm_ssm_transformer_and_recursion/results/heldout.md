# Held-out transfer from Qwen2.5-Coder-1.5B to Mamba-370M

Neither primary contrast passed its directional test. The first update changed
two correct answers to errors, one in Python and one in SQL. It corrected no
errors. At the same fitted rank and branch count, a single solve brought Mamba
closer to Coder's token distribution than three active updates did.

## Primary results

Both contrasts use Mamba-370M as the student and Qwen2.5-Coder-1.5B as the
target. Each estimate averages 256 paired differences. Positive values favor
the proposed update. The [frozen rule](../stage2_scorer/README.md) requires a
one-sided 98.75% lower confidence bound above zero. All compiled models met
the cumulative anchor perplexity ratio limit of 1.0100.

| Contrast | Estimate | One-sided lower bound | Descriptive two-sided 95% interval |
| --- | ---: | ---: | --- |
| A. First update minus original digit accuracy | -0.0078125 | -0.0234375 | [-0.01953125, 0] |
| B. Single solve minus active generation 3 forward KL (nats) | -0.8491081590779527 | -0.8697394360484554 | [-0.8671098491409907, -0.8314654789538877] |

The first update reduced accuracy from 51/256 to 49/256, a loss of 0.78125
percentage points. For B, the active model answered two more items correctly
than the single solve (44 versus 42). That accuracy difference is descriptive.
The primary measure for B is forward KL from Coder to the student.

## What the models predicted

Each domain column counts correct answers out of 64. Accuracy uses the
highest scoring digit at the prompt. KL averages the next-token divergences
at the prompt and after a period over 4,096 shared tokens. Anchor ratios
come from the [frozen development measurements](validation_mamba.json).

| Mamba model | Python | SQL | State tracking | Symbolic math | Total | KL (nats) | Anchor PPL ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 15 | 11 | 17 | 8 | 51 | 1.241244 | 1.000000 |
| First update | 14 | 10 | 17 | 8 | 49 | 1.334519 | 0.999458 |
| Active generation 2 | 10 | 7 | 21 | 8 | 46 | 1.289809 | 1.008246 |
| Active generation 3 | 10 | 7 | 19 | 8 | 44 | 1.248742 | 1.008389 |
| Single solve | 4 | 7 | 23 | 8 | 42 | 0.399634 | 1.005868 |
| Random generation 3 | 9 | 7 | 21 | 8 | 45 | 1.302627 | 1.005599 |
| Shuffled targets | 14 | 10 | 17 | 8 | 49 | 0.948776 | 0.999294 |
| Random subspaces | 15 | 11 | 16 | 8 | 50 | 1.066014 | 1.007399 |

Both arms of B fitted 3,072 branches at rank three per matrix. The active
schedule screened all 3,072 remaining candidates before its second update
and 2,048 before its third. The single solve took the first 3,072 branches
in a fixed permutation. Matching rank and fitted branches leaves screening
cost unequal. The arms also differ in how often they refit the student.

## Paired replay

The [paired vectors](heldout_paired_vectors.json) retain the ordered effects,
generator keys, domain IDs and prompt hashes. Each of 10,000 draws sampled
64 pairs with replacement independently in each domain, using seed 81731.
Replaying the saved vectors reproduced both estimates and both 1.25th
percentiles exactly. The additional 2.5th and 97.5th percentiles describe
uncertainty and played no role in either decision.

These results concern constrained digit choices and token distributions on
four generated task families. They do not establish how well the models
generate unrestricted answers or transfer reasoning to other tasks.
