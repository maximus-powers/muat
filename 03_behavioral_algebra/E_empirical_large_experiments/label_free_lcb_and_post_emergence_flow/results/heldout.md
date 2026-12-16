# Held-out routing and scale forecasts

The prompt-only router solved 213 of 250 items (85.2%), compared with 197 (78.8%) for the best single specialist. The gain of 6.4 percentage points passed the adjusted test. The damped forecast lost to unchanged 3B on forward KL. Its adjusted interval fell entirely below zero on the registered improvement scale.

## Primary contrasts

Positive effects favor the proposed method. A contrast passes only if its adjusted lower bound exceeds zero. The [saved summary](heldout_summary.json) supplies all estimates and intervals below.

| Contrast | Effect | Paired 95% interval | Bonferroni 97.5% interval | Decision |
| --- | ---: | --- | --- | --- |
| A. Accuracy gain as a proportion | 0.06399999999999995 | [0.03599999999999992, 0.09599999999999986] | [0.03200000000000003, 0.09999999999999998] | Pass |
| B. Reduction in forward KL in nats | -0.0008028139700781813 | [-0.0011373776113448877, -0.0005079734012266064] | [-0.0011960909590763922, -0.00046927551513323946] | Does not pass |

Both contrasts use the same 10,000 paired bootstrap draws with seed 571. Each draw resamples within domains. The two clinical wordings of each association stay together, yielding 25 paired units for the 50 clinical items. The equal-tailed adjusted intervals use the 1.25th and 98.75th percentiles for 95% familywise coverage across two contrasts.

Each domain column counts correct answers out of 50. Negative log likelihood (NLL) and forward KL are means in nats over four choices. Forward KL uses observed Qwen2.5-7B as the reference. All comparisons beyond A and B are exploratory. Repeated templates limit generalization beyond this panel.

## A. Specialist routing

The router uses only the prompt at inference, with no test-time domain tags. Item correctness on the screen and probe splits determined the default specialist and which specialist could replace it in each cluster. Validation labels selected K = 8 and z = 1.281552. The oracle-tag and soft mixture controls use domain tags.

Contrast A subtracts the accuracy of Qwen2.5-Coder-1.5B from router accuracy. The router gained 9 correct answers in mathematics and 7 in clinical recall. The other three domain counts were unchanged.

| Method | Python | SQL | Math | Clinical | Logic | Correct | Accuracy | NLL | Forward KL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prompt-only LCB router | 50 | 50 | 40 | 43 | 30 | 213 | 85.2% | 1.27279776 | 0.0072016877 |
| Qwen2.5-Coder-1.5B | 50 | 50 | 31 | 36 | 30 | 197 | 78.8% | 1.28984922 | 0.0079866074 |
| Oracle-tag point estimate | 50 | 50 | 41 | 36 | 30 | 207 | 82.8% | 1.28652024 | 0.0079542555 |
| Soft routed mixture | 43 | 50 | 39 | 40 | 39 | 211 | 84.4% | 1.27791736 | 0.0072527393 |
| Uniform log opinion pool | 42 | 50 | 36 | 36 | 39 | 203 | 81.2% | 1.29940557 | 0.0091191362 |
| Shuffled cluster assignments | 45 | 50 | 33 | 34 | 27 | 189 | 75.6% | 1.30021624 | 0.0122663509 |

## B. Forecasting Qwen2.5-7B

The scorer froze the Qwen2.5-7B forecast before any 7B weight download or endpoint access. It retained the prediction and observation separately. The two forecast entries in the summary describe the same prediction and appear once below.

Within each bootstrap draw, contrast B takes the lower of the two aggregate mean KL losses for unchanged and temperature-scaled 3B, then subtracts the damped forecast's mean KL. The control is selected once per draw across all items. On the full panel the forecast (0.0044222138) improved on temperature scaling (0.0071361483) but fell short of unchanged 3B (0.0036193998). The reversed direction had lower KL than either control in an exploratory comparison.

| Method | Python | SQL | Math | Clinical | Logic | Correct | Accuracy | NLL | Forward KL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Damped flow forecast | 49 | 50 | 37 | 46 | 22 | 204 | 81.6% | 1.23814497 | 0.0044222138 |
| Unchanged 3B | 49 | 50 | 37 | 46 | 23 | 205 | 82.0% | 1.24407969 | 0.0036193998 |
| Temperature-scaled 3B | 49 | 50 | 37 | 46 | 23 | 205 | 82.0% | 1.21341317 | 0.0071361483 |
| Unclamped secant | 41 | 50 | 34 | 46 | 20 | 191 | 76.4% | 1.20572274 | 0.0177191091 |
| Reversed flow | 49 | 50 | 37 | 47 | 25 | 208 | 83.2% | 1.25033629 | 0.0031384676 |
| Observed Qwen2.5-7B | 37 | 50 | 43 | 48 | 22 | 200 | 80.0% | 1.24299213 | 0.0000000000 |
