# Cross-family synthesis on 192 held-out choices

None of the three comparisons met the prespecified decision rule. The
[scored tables](../results/heldout.md) show every control and receiver prefix.
The [saved observations](../results/heldout_summary.json) retain the paired
components in split order.

| Comparison | Mean difference | Paired 95% interval | Family-adjusted interval |
| --- | ---: | ---: | ---: |
| A. Routed target minus Coder, accuracy | -0.020833 | [-0.052083, 0.005208] | [-0.057292, 0.010417] |
| B. Cyclic analogy minus SmolLM2, accuracy | 0.005208 | [-0.026042, 0.036458] | [-0.031250, 0.041667] |
| C. Temperature minus directional KL, nats | 0.007376 | [0.001073, 0.014436] | [-0.000125, 0.016013] |

The 10,000 paired bootstrap draws resampled each domain separately and kept
the four readings of each prose fact together. Passing required a positive
lower bound after Bonferroni adjustment across the three comparisons.
B also required an anchor perplexity ratio at most 1.01.

## What changed on held-out items

- **Routing.** The routed target solved 164 items and Coder solved 168.
  The switch to Math reduced correct symbolic answers from 24 to 20 out
  of 48. Both solved all items in the other three domains. The soft mixture
  solved 164. The linear and TIES weight merges solved 74 and 39.
- **Analogy.** The combined target solved 138 items. Its eight-atom cyclic
  realization solved 101 compared with 100 for SmolLM2-360M. The perplexity
  ratio was 1.006440 on the same 64 anchors used to gate development edits.
  That check gives limited evidence about collateral effects elsewhere.
- **Scale.** Against observed Pythia-1.4B, forward KL was 0.007605 for
  the directional forecast and 0.014981 for temperature scaling. The
  unadjusted interval excluded zero, but the adjusted interval included it.
  Unchanged Pythia-410M had lower KL (0.007145) than either forecast.
  The same ordering held at 1B (0.007020, 0.007388 and 0.013333 for
  unchanged, directional and temperature predictions).

## Standalone receivers

These exploratory counts use the merged weights at eight atoms. Each row
uses the same 192 items. The target column counts correct choices from the
compiled distribution. The final row targets the directional forecast.

| Receiver | Target | Base | Target correct | Greedy | Cyclic | Joint | Parallel | Shuffled fit | Domain swap |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolLM2-360M | Routed | 100 | 164 | 122 | 109 | 125 | 151 | 99 | 103 |
| SmolLM2-360M | Combined | 100 | 138 | 100 | 101 | 102 | 105 | 98 | 98 |
| Qwen2.5-0.5B | Routed | 155 | 164 | 153 | 154 | 156 | 157 | 164 | 160 |
| Pythia-410M | 1.4B forecast | 116 | 105 | 115 | 116 | 113 | 116 | 116 | 116 |

The separate code and math parallel edits to SmolLM2 solved 108 and 98
items. On Qwen, shuffled fit targets matched the routed target's accuracy
despite higher divergence than any of the four fitted schedules. Accuracy
alone cannot establish faithful transfer. Shared templates, four fixed
choices, and reuse of algorithms across splits limit generalization to
new tasks or free-form generation. No receiver schedule was reselected.
