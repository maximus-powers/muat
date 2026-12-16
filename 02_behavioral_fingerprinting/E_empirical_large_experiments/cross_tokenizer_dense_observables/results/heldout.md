# Rank-eight accuracy across tokenizers

Shared UTF-8 Lexicon CLR answered 151 of 256 held-out items correctly
(58.984375%). The 4-choice byte NLL edit answered 139 correctly
(54.296875%). The paired difference was **+4.6875 percentage points**
with a 95% confidence interval of **-0.78125 to +9.765625 points**.
The interval includes zero, so the result did not meet the prespecified
criterion for a positive effect.

| Domain | Lexicon correct | 4-choice correct | Difference in percentage points |
| --- | ---: | ---: | ---: |
| Logic | 9/64 | 7/64 | +3.125 |
| Math | 54/64 | 57/64 | -4.6875 |
| Python | 45/64 | 34/64 | +17.1875 |
| SQL | 43/64 | 41/64 | +3.125 |
| Overall | 151/256 | 139/256 | +4.6875 |

Only the lexicon edit was correct on 32 items. Only the 4-choice edit
was correct on 20. Python accounted for 11 of the 12 net additional correct
answers. The domain counts are descriptive. Repeated templates limit
generalization beyond this panel.

The scorer retained [all 256 pairs](heldout_receipt.json). Each of the
10,000 paired bootstrap draws resampled 64 items with replacement within
each domain using seed 571. The interval uses the 2.5th and 97.5th
percentiles. Both anchor perplexity ratios met the 1.01 cap
(1.0 for lexicon and 1.001654531477136 for 4-choice).

## What the comparison can establish

This two-arm Stage 2 comparison measures paired accuracy for Shared UTF-8
Lexicon CLR minus 4-choice byte NLL at rank 8. Each arm used its own
frozen observation budget.

On Stage 1 validation, the lexicon and shuffled donor edits each matched
the unmodified receiver on 128/128 argmax choices. The 4-choice edit changed
20 choices and scored 66/128 against 69/128 for the unmodified receiver.
Even a positive contrast could reflect better preservation of the
receiver's choices. These two arms cannot establish positive transfer
above the unmodified receiver. That claim requires a direct comparison
with the unmodified receiver, as in the separate
[high-rank multilayer coupled GSVD decoding study](../../../../04_weight_decoding/E_empirical_large_experiments/coupled_multilayer_gsvd_decoding/).

[Summary](heldout_summary.json) | [Single-use claim record](unseal_start_receipt.json)
