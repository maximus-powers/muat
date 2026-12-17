# Held-out last-digit classification at 1.7B

The fused edit failed the joint gate. It changed three of Base's 128 digit
choices, all on questions both arms missed. Both classified the same 13
questions correctly. Forced four-gram repetition rose by 2.87 percentage
points, exceeding the 1.00 point limit. Natural-stop repetition fell by
2.35 points, and the prose perplexity ratio stayed below 1.010.

Accuracy measures immediate-next-token digit classification. On each prompt,
the scorer picks the highest logit among the ten bare digits and compares it
with the last digit of the arithmetic result. This metric does not measure
free-form chain-of-thought reasoning accuracy.

| Arm | Correct | Accuracy | Forced (pp) | Natural (pp) | Prose PPL ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 13/128 | 10.16% | +0.00 | +0.00 | 1.00000 |
| Last two blocks | 13/128 | 10.16% | -1.35 | +0.33 | 1.00588 |
| Cold unregularized split | 13/128 | 10.16% | -1.89 | -0.82 | 167.07017 |
| Global convex average | 13/128 | 10.16% | +1.15 | -2.17 | 0.99381 |
| Twelve high-leverage blocks | 12/128 | 9.38% | -1.37 | -2.06 | 0.99717 |
| Parallel S0 | 13/128 | 10.16% | +0.06 | +0.52 | 1.00024 |
| One S1 sweep | 13/128 | 10.16% | +1.51 | +2.09 | 0.99636 |
| Greedy S2 | 13/128 | 10.16% | +1.26 | -0.70 | 0.99753 |
| Four S1 sweeps | 13/128 | 10.16% | +2.20 | +2.12 | 0.99517 |
| Fused, best of four | 13/128 | 10.16% | +2.87 | -2.35 | 0.99372 |
| Mamba functional target | 13/128 | 10.16% | +1.67 | -1.21 | 0.98917 |
| Mamba terminal alignment | 13/128 | 10.16% | +1.85 | +0.05 | 0.99673 |

Repetition columns show changes from Base on 32 prompts. Forced uses all
256 generated tokens with the end token suppressed. Natural uses the prefix
before the first greedy end token, or all 256 tokens if none appeared.
Perplexity ratios compare each arm with Base on the 16 sealed prose passages
in `G_heldout`.

Only the fused arm had a preregistered joint gate. The paired lower bounds
on its gain in correct answers were 0 against Base, 0 against the last two
blocks, -3 against the cold split and 0 against the global average. All four
had to be positive. Each bound is the 100th smallest gain in 10,000 bootstrap
draws of 32 four-question groups. The frozen numerical checks passed.

The [paired observations and decision](heldout.json) can be verified by
running `python -S score_frozen.py` from the [study directory](../README.md).
