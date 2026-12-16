# Causal subject routing | 0.5.1

The [lead comparison](results/pre_scoring_lead_comparison.json) was recorded
before the [single scoring start](results/unseal_4c_start_receipt.json).
It compares bounded EarlyMidRoute and LateRoute on the fraction of paraphrases
that changed from a Base miss to a target hit at 32 edits, separately by model.
The [summary](results/eval_4c_summary.json) is derived from the six linked
batch files and includes their SHA-256 digests.

## Held-out evaluation

**At 32 edits, moving the bounded writes gave no clear paraphrase
advantage on either model.** Pythia tied at 8/64 flips and 29/32 strict
leave-one-edit-out (LOEO) successes. Its paired flip difference was 0 pp
[0, 0]. SmolLM2 gained four flips (15/64 versus 11/64), or 6.25 pp
[-1.56, 14.06]. Six subjects gained a hit and two lost one (exact
any-hit p = 0.2890625). Neither model had a subject with both paraphrases
correct under either bounded route. Both-hit p was 1 for each model,
and Pythia's any-hit p was 1.

SmolLM2 showed a larger exact-prompt effect under strict omission replay,
29/32 versus 21/32 (+25 pp [3.125, 46.875]). Early and late bounded
writes caused 0 and 1 new intrusions per 896 eligible pairs, respectively.
Pythia had 0/896 under each. All four bounded fits preserved 32/32
control predictions with 0/32 new color intrusions (0%). Mean control KL
still reached 0.10303 and 0.10374 on Pythia and 0.00669 and 0.07858 on
SmolLM2, in early and late order. Anchor PPL stayed near Base on this
panel. Pythia rose from 138.868 to 142.617 and 142.401, while SmolLM2
moved from 55.192 to 54.981 and 55.460. These changes and the nonzero
KL rule out a claim of zero drift.

At 32 edits both bounded routes improved paraphrase flips over their
matched direct targets. Removing the activation cap gave no additional
flips on either model. The smaller batches show why the routing result
needs qualification. SmolLM2 early bounded trailed late by one flip at
8 edits and tied at 16. Pythia preserved only 30/32 controls under both
bounded routes at 16 edits. Different subjects at each size prevent
attributing these differences to batch size alone.

On Pythia-70M, EarlyMidRoute `[3, 4]` and LateRoute `[3, 5]` share block 3.
The bounded comparison isolates replacing the second ordered write at
terminal block 5 with a write at nonterminal block 4. SmolLM2 moves all
eight writes, including the site used to optimize the subject target.

### Reading the tables

The 56 subjects were held out of this development search but reused from
0.5.0. Each size uses different subjects and one joint fit per arm. All
seven comparisons are paired and exploratory, conditional on those fits.
The intervals describe variation over the observed subjects or windows.
They omit variation from refitting, selecting routes and drawing new batches.
There is no pooling across sizes, multiplicity adjustment or independent
replication. A point interval at zero can arise from identical paired outcomes.

- **Exact** counts new exact-prompt hits. **LOEO** counts only those lost
  when that edit is omitted and all remaining writes are refit from Base.
  **Flips** counts newly correct paraphrases. **Both** and **Any** count
  subjects with two or at least one correct paraphrase after editing,
  including retained Base hits.
- **PPL** is token-weighted perplexity on 64 held-out anchor windows.
  **Bleed** counts ordered pairs with $y_j \ne y_i$ where adding edit $i$
  makes its color the top prediction for subject $j$ relative to omitting $i$.
- **Kept** and **New** count top-1 preservation and new edited-color
  intrusions on 32 held-out unedited controls. Divide by 32 for rates.
  **Mean KL** is $D_{\mathrm{KL}}(\mathrm{Base} \Vert \mathrm{edited})$
  in nats. The historical Combined record lacks these control and bleed
  measurements. Missing cells have no implied value.

Every bracket gives a 95% percentile interval from 10,000 paired draws.
We resample subjects with both paraphrases together and independently
resample paired anchor windows, recomputing token-weighted PPL each time.
Changes in rates use percentage points (pp). The two p columns give
two-sided exact McNemar tests on the binary subject indicators only.
The four-arm interaction has no pairwise McNemar test.

| Contrast | Signed comparison |
| --- | --- |
| `route_bounded` | early_opt - late_opt |
| `external_combined` | early_opt - combined_050 (external 0.5.0 Combined) |
| `route_direct` | early_direct - late_direct |
| `solver_early` | early_opt - early_direct |
| `solver_late` | late_opt - late_direct |
| `interaction` | (early_opt - late_opt) - (early_direct - late_direct) |
| `uncapped_minus_bounded` | early_uncapped - early_opt on EarlyMidRoute |

### Pythia-70M, [32 edits](results/eval_pythia-70m_32.json)

Base anchor PPL was 138.868.

| Arm | Exact /32 | LOEO /32 | Flips /64 | Both /32 | Any /32 | PPL | Bleed /896 | Kept /32 | New /32 | Mean KL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `early_opt` | 31 | 29 | 8 | 0 | 8 | 142.617 | 0 | 32 | 0 | 0.10303 |
| `late_opt` | 31 | 29 | 8 | 0 | 8 | 142.401 | 0 | 32 | 0 | 0.10374 |
| `early_direct` | 2 | 0 | 0 | 0 | 0 | 142.295 | 22 | 32 | 0 | 0.01336 |
| `late_direct` | 4 | 2 | 0 | 0 | 0 | 141.619 | 51 | 32 | 0 | 0.01193 |
| `early_uncapped` | 31 | 29 | 8 | 0 | 8 | 142.574 | 0 | 32 | 0 | 0.10007 |
| `combined_050` | 31 | 29 | 8 | 0 | 8 | 142.357 | n/a | n/a | n/a | n/a |

| Contrast | Flip change (pp) | LOEO change (pp) | PPL change | Both p | Any p |
| --- | ---: | ---: | ---: | ---: | ---: |
| `route_bounded` | 0 [0, 0] | 0 [0, 0] | 0.2163 [-0.4157, 0.8994] | 1 | 1 |
| `external_combined` | 0 [0, 0] | 0 [0, 0] | 0.2601 [-0.3821, 0.949] | 1 | 1 |
| `route_direct` | 0 [0, 0] | -6.25 [-15.625, 0] | 0.6751 [0.1954, 1.1852] | 1 | 1 |
| `solver_early` | 12.5 [6.25, 20.3125] | 90.625 [78.125, 100] | 0.3223 [-3.6392, 4.5094] | 1 | 0.0078125 |
| `solver_late` | 12.5 [6.25, 20.3125] | 84.375 [68.75, 96.875] | 0.7811 [-3.0032, 4.772] | 1 | 0.0078125 |
| `interaction` | 0 [0, 0] | 6.25 [0, 15.625] | -0.4588 [-1.1498, 0.2894] | n/a | n/a |
| `uncapped_minus_bounded` | 0 [0, 0] | 0 [0, 0] | -0.0426 [-0.1126, 0.0312] | 1 | 1 |

### SmolLM2-135M, [32 edits](results/eval_SmolLM2-135M_32.json)

Base anchor PPL was 55.192.

| Arm | Exact /32 | LOEO /32 | Flips /64 | Both /32 | Any /32 | PPL | Bleed /896 | Kept /32 | New /32 | Mean KL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `early_opt` | 31 | 29 | 15 | 0 | 15 | 54.981 | 0 | 32 | 0 | 0.00669 |
| `late_opt` | 25 | 21 | 11 | 0 | 11 | 55.460 | 1 | 32 | 0 | 0.07858 |
| `early_direct` | 1 | 1 | 1 | 0 | 1 | 55.490 | 0 | 32 | 0 | 0.00881 |
| `late_direct` | 2 | 1 | 2 | 0 | 2 | 54.973 | 11 | 31 | 0 | 0.01139 |
| `early_uncapped` | 32 | 30 | 15 | 0 | 15 | 54.976 | 0 | 32 | 0 | 0.00722 |
| `combined_050` | 26 | 22 | 12 | 0 | 12 | 55.498 | n/a | n/a | n/a | n/a |

| Contrast | Flip change (pp) | LOEO change (pp) | PPL change | Both p | Any p |
| --- | ---: | ---: | ---: | ---: | ---: |
| `route_bounded` | 6.25 [-1.5625, 14.0625] | 25 [3.125, 46.875] | -0.4798 [-0.989, -0.0068] | 1 | 0.2890625 |
| `external_combined` | 4.6875 [-3.125, 12.5] | 21.875 [0, 43.75] | -0.517 [-1.0527, -0.0306] | 1 | 0.453125 |
| `route_direct` | -1.5625 [-6.25, 3.125] | 0 [-9.375, 9.375] | 0.5167 [0.0765, 1.0009] | 1 | 1 |
| `solver_early` | 21.875 [14.0625, 31.25] | 87.5 [71.875, 100] | -0.5089 [-1.002, -0.0293] | 1 | 0.000122070312 |
| `solver_late` | 14.0625 [6.25, 21.875] | 62.5 [43.75, 78.125] | 0.4875 [0.0004, 1.1173] | 1 | 0.00390625 |
| `interaction` | 7.8125 [-1.5625, 17.1875] | 25 [3.125, 46.875] | -0.9964 [-1.7343, -0.3258] | n/a | n/a |
| `uncapped_minus_bounded` | 0 [0, 0] | 3.125 [0, 9.375] | -0.0043 [-0.0288, 0.02] | 1 | 1 |

### Pythia-70M, [8 edits](results/eval_pythia-70m_8.json)

Base anchor PPL was 138.868.

| Arm | Exact /8 | LOEO /8 | Flips /16 | Both /8 | Any /8 | PPL | Bleed /56 | Kept /32 | New /32 | Mean KL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `early_opt` | 8 | 8 | 8 | 2 | 6 | 142.568 | 0 | 32 | 0 | 0.20705 |
| `late_opt` | 8 | 8 | 8 | 2 | 6 | 142.563 | 0 | 32 | 0 | 0.20695 |
| `early_direct` | 0 | 0 | 0 | 0 | 0 | 138.192 | 2 | 32 | 0 | 0.00718 |
| `late_direct` | 0 | 0 | 0 | 0 | 0 | 138.148 | 2 | 32 | 0 | 0.00713 |
| `early_uncapped` | 8 | 8 | 8 | 2 | 6 | 142.568 | 0 | 32 | 0 | 0.20705 |
| `combined_050` | 8 | 8 | 8 | 2 | 6 | 142.563 | n/a | n/a | n/a | n/a |

| Contrast | Flip change (pp) | LOEO change (pp) | PPL change | Both p | Any p |
| --- | ---: | ---: | ---: | ---: | ---: |
| `route_bounded` | 0 [0, 0] | 0 [0, 0] | 0.0053 [-0.018, 0.0292] | 1 | 1 |
| `external_combined` | 0 [0, 0] | 0 [0, 0] | 0.0053 [-0.018, 0.0292] | 1 | 1 |
| `route_direct` | 0 [0, 0] | 0 [0, 0] | 0.0447 [0.0227, 0.0724] | 1 | 1 |
| `solver_early` | 50 [25, 75] | 100 [100, 100] | 4.3759 [0.8504, 8.2881] | 0.5 | 0.03125 |
| `solver_late` | 50 [25, 75] | 100 [100, 100] | 4.4153 [0.8904, 8.3231] | 0.5 | 0.03125 |
| `interaction` | 0 [0, 0] | 0 [0, 0] | -0.0394 [-0.0721, -0.0096] | n/a | n/a |
| `uncapped_minus_bounded` | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 1 | 1 |

### SmolLM2-135M, [8 edits](results/eval_SmolLM2-135M_8.json)

Base anchor PPL was 55.192.

| Arm | Exact /8 | LOEO /8 | Flips /16 | Both /8 | Any /8 | PPL | Bleed /56 | Kept /32 | New /32 | Mean KL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `early_opt` | 7 | 7 | 3 | 0 | 4 | 55.112 | 0 | 32 | 0 | 0.00137 |
| `late_opt` | 6 | 6 | 4 | 0 | 5 | 55.223 | 0 | 31 | 0 | 0.04352 |
| `early_direct` | 0 | 0 | 0 | 0 | 1 | 55.210 | 0 | 32 | 0 | 0.00138 |
| `late_direct` | 0 | 0 | 0 | 0 | 1 | 55.110 | 0 | 32 | 0 | 0.00446 |
| `early_uncapped` | 7 | 7 | 3 | 0 | 4 | 55.106 | 0 | 32 | 0 | 0.00150 |
| `combined_050` | 6 | 6 | 6 | 0 | 7 | 55.224 | n/a | n/a | n/a | n/a |

| Contrast | Flip change (pp) | LOEO change (pp) | PPL change | Both p | Any p |
| --- | ---: | ---: | ---: | ---: | ---: |
| `route_bounded` | -6.25 [-25, 12.5] | 12.5 [0, 37.5] | -0.1108 [-0.3364, 0.1214] | 1 | 1 |
| `external_combined` | -18.75 [-37.5, -6.25] | 12.5 [0, 37.5] | -0.1113 [-0.3484, 0.1324] | 1 | 0.25 |
| `route_direct` | 0 [0, 0] | 0 [0, 0] | 0.1004 [-0.1068, 0.3404] | 1 | 1 |
| `solver_early` | 18.75 [6.25, 37.5] | 87.5 [62.5, 100] | -0.0977 [-0.3673, 0.1702] | 1 | 0.25 |
| `solver_late` | 25 [6.25, 43.75] | 75 [37.5, 100] | 0.1136 [-0.0898, 0.3539] | 1 | 0.125 |
| `interaction` | -6.25 [-25, 12.5] | 12.5 [0, 37.5] | -0.2113 [-0.4991, 0.0456] | n/a | n/a |
| `uncapped_minus_bounded` | 0 [0, 0] | 0 [0, 0] | -0.006 [-0.0168, 0.0045] | 1 | 1 |

### Pythia-70M, [16 edits](results/eval_pythia-70m_16.json)

Base anchor PPL was 138.868.

| Arm | Exact /16 | LOEO /16 | Flips /32 | Both /16 | Any /16 | PPL | Bleed /224 | Kept /32 | New /32 | Mean KL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `early_opt` | 15 | 14 | 8 | 0 | 8 | 143.801 | 0 | 30 | 0 | 0.19178 |
| `late_opt` | 15 | 14 | 8 | 0 | 8 | 143.845 | 0 | 30 | 0 | 0.19186 |
| `early_direct` | 2 | 2 | 0 | 0 | 0 | 138.799 | 17 | 32 | 0 | 0.01736 |
| `late_direct` | 2 | 2 | 0 | 0 | 0 | 138.755 | 16 | 32 | 0 | 0.01726 |
| `early_uncapped` | 15 | 14 | 8 | 0 | 8 | 143.902 | 0 | 30 | 0 | 0.19343 |
| `combined_050` | 15 | 14 | 8 | 0 | 8 | 143.949 | n/a | n/a | n/a | n/a |

| Contrast | Flip change (pp) | LOEO change (pp) | PPL change | Both p | Any p |
| --- | ---: | ---: | ---: | ---: | ---: |
| `route_bounded` | 0 [0, 0] | 0 [0, 0] | -0.0436 [-0.0788, -0.0083] | 1 | 1 |
| `external_combined` | 0 [0, 0] | 0 [0, 0] | -0.148 [-0.2405, -0.0647] | 1 | 1 |
| `route_direct` | 0 [0, 0] | 0 [0, 0] | 0.0438 [0.0059, 0.0806] | 1 | 1 |
| `solver_early` | 25 [12.5, 37.5] | 75 [50, 93.75] | 5.0026 [0.7385, 9.8059] | 1 | 0.0078125 |
| `solver_late` | 25 [12.5, 37.5] | 75 [50, 93.75] | 5.09 [0.8402, 9.8937] | 1 | 0.0078125 |
| `interaction` | 0 [0, 0] | 0 [0, 0] | -0.0874 [-0.1395, -0.0367] | n/a | n/a |
| `uncapped_minus_bounded` | 0 [0, 0] | 0 [0, 0] | 0.1005 [0.0179, 0.187] | 1 | 1 |

### SmolLM2-135M, [16 edits](results/eval_SmolLM2-135M_16.json)

Base anchor PPL was 55.192.

| Arm | Exact /16 | LOEO /16 | Flips /32 | Both /16 | Any /16 | PPL | Bleed /224 | Kept /32 | New /32 | Mean KL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `early_opt` | 15 | 15 | 6 | 0 | 7 | 54.998 | 0 | 32 | 0 | 0.00627 |
| `late_opt` | 14 | 14 | 6 | 0 | 7 | 55.325 | 0 | 32 | 0 | 0.04323 |
| `early_direct` | 0 | 0 | 0 | 0 | 1 | 55.393 | 0 | 32 | 0 | 0.00373 |
| `late_direct` | 0 | 0 | 0 | 0 | 0 | 55.215 | 2 | 31 | 0 | 0.00760 |
| `early_uncapped` | 16 | 16 | 7 | 0 | 8 | 54.996 | 0 | 32 | 0 | 0.00711 |
| `combined_050` | 14 | 14 | 7 | 0 | 8 | 55.341 | n/a | n/a | n/a | n/a |

| Contrast | Flip change (pp) | LOEO change (pp) | PPL change | Both p | Any p |
| --- | ---: | ---: | ---: | ---: | ---: |
| `route_bounded` | 0 [-12.5, 12.5] | 6.25 [0, 18.75] | -0.3279 [-0.762, 0.0332] | 1 | 1 |
| `external_combined` | -3.125 [-15.625, 9.375] | 6.25 [0, 18.75] | -0.3435 [-0.7999, 0.0412] | 1 | 1 |
| `route_direct` | 0 [0, 0] | 0 [0, 0] | 0.1781 [-0.1451, 0.5618] | 1 | 1 |
| `solver_early` | 18.75 [6.25, 31.25] | 93.75 [81.25, 100] | -0.3953 [-0.851, -0.0443] | 1 | 0.03125 |
| `solver_late` | 18.75 [6.25, 31.25] | 87.5 [68.75, 100] | 0.1107 [-0.3419, 0.6296] | 1 | 0.015625 |
| `interaction` | 0 [-12.5, 12.5] | 6.25 [0, 18.75] | -0.5061 [-1.1176, 0.0108] | n/a | n/a |
| `uncapped_minus_bounded` | 3.125 [0, 9.375] | 6.25 [0, 18.75] | -0.0018 [-0.0193, 0.018] | 1 | 1 |

## Development and frozen choices

The following selection results use only the 12 development edits, 32
development anchors and 16 development controls.

| Model | EarlyMidRoute | LateRoute | Activation rho | Damping lambda | Feasible |
| --- | --- | --- | ---: | ---: | --- |
| Pythia-70M | 3, 4 | 3, 5 | 1.25 | 0.001 | Yes |
| SmolLM2-135M | 5 through 12 | 22 through 29 | 1.25 | 0.1 | Yes |

The selected bounded arms both achieved 12/12 strict leave-one-edit-out
(LOEO) successes. Both preserved all 16 control predictions, with zero new
edited-color intrusions on those controls or the 124 eligible cross-edit pairs.
The controls are city-to-country completion prompts. Top-1 agreement alone
can hide distribution changes, particularly on Pythia.

| Model | Route | Target | Strict LOEO /12 | Paraphrase flips /24 | Anchor PPL | Cross intrusions /124 | Mean control KL |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Pythia | EarlyMid | Direct | 0 | 1 | 149.511 | 4 | 0.00648 |
| Pythia | Late | Direct | 0 | 1 | 149.485 | 4 | 0.00645 |
| Pythia | EarlyMid | Bounded | 12 | 15 | 148.448 | 0 | 0.26008 |
| Pythia | Late | Bounded | 12 | 15 | 148.427 | 0 | 0.25930 |
| Pythia | EarlyMid | Uncapped | 12 | 15 | 148.623 | 0 | 0.26316 |
| SmolLM2 | EarlyMid | Direct | 0 | 0 | 72.878 | 0 | 0.00192 |
| SmolLM2 | Late | Direct | 0 | 1 | 72.563 | 0 | 0.00328 |
| SmolLM2 | EarlyMid | Bounded | 12 | 12 | 72.456 | 0 | 0.00344 |
| SmolLM2 | Late | Bounded | 5 | 2 | 72.456 | 2 | 0.03821 |
| SmolLM2 | EarlyMid | Uncapped | 12 | 12 | 72.455 | 0 | 0.00358 |

Base perplexities on the 32 development anchors were 147.727 and 72.855,
respectively. On the selected routes projection occurred on 21 and 29 of
240 item-steps. Removing the activation cap left LOEO and paraphrase counts
unchanged. Pythia's selected route shares block 3 with its late comparator.
The two bounded routes tied on both counts. SmolLM2 had two candidates with
12 paraphrase flips, zero direct flips and 12 LOEO successes. Mean sensitivity
broke the tie in favor of blocks 5 through 12 over blocks 8 through 15.

## What can affect a later token?

Let $s$ be the final subject token and $t = T - 1$ the last prompt token,
with $s < T - 1$. The zero derivative concerns a subject-only activation
injection at $\mathrm{MLP}_{L-1}$. A shared $\Delta W_{L-1}$ still acts at $T - 1$.
In both frozen architectures the final block's MLP output enters the residual
stream after the last possible cross-token mixing. The remaining residual
addition, normalization and vocabulary projection operate separately at each
position. Adding a vector at s to that output leaves the logits at t unchanged
for every vector. Hence the derivative of final-token target cross-entropy
with respect to that vector is exactly zero. A shared projection weight edit
also acts at t, where the derivative can be nonzero. Earlier MLP outputs can
reach t through subsequent self-attention.

For each unprefixed development prompt we differentiate final-token loss with
respect to the MLP output. Its gradient at a site equals the derivative for an
additive perturbation confined to that site. We sum independent row losses to
obtain per-row derivatives in one backward pass. The checks below use all 12
subjects. The positive controls give the smallest L2 norm observed.

| Model | Terminal subject, largest absolute component | Terminal final token | Penultimate subject |
| --- | ---: | ---: | ---: |
| Pythia | 0 | 1.668391 | 0.012963 |
| SmolLM2 | 0 | 0.070684 | 0.001318 |

Sensitivity at block l is the mean over subjects of the product of the subject
gradient norm and the subject MLP output norm. Values below follow zero-based
block order. [Per-subject measurements](results/dev_4c_sensitivity_profile.json)
include both factors and token positions.

| Model | Blocks | Normalized sensitivity |
| --- | --- | --- |
| Pythia | 0-5 | 4.8350, 2.3339, 1.8020, 1.3274, 0.8502, 0 |
| SmolLM2 | 0-5 | 10.4034, 2.7631, 2.4960, 2.5371, 2.1869, 2.0792 |
| SmolLM2 | 6-11 | 2.0039, 2.2398, 1.8843, 1.9200, 1.8611, 1.5121 |
| SmolLM2 | 12-17 | 1.4440, 2.3723, 1.4627, 1.6335, 1.0829, 0.8391 |
| SmolLM2 | 18-23 | 1.4282, 1.3062, 1.8521, 0.9861, 1.2670, 0.7642 |
| SmolLM2 | 24-29 | 0.7439, 0.4311, 0.3262, 0.4478, 0.4784, 0 |

## Matched interventions

The 0.5.0 Prefix and Combined arms already optimized subject interventions at
the first selected block (3 or 22) for 20 steps over six contexts. That study
changed the write site along with the target solver. Here every arm takes
the last subject token identified by tokenizer offsets and averages its six
live prefix keys. The two routes use equal block counts within a model.

At the first selected block each item's budget equals rho times the mean of
its six Base subject MLP output norms. The exact template and five prefixed
variants supply all optimization data. Neither paraphrase enters optimization.

- **DirectSubjectTarget** normalizes the unembedding direction
  `W_U^T (one_hot(target) - p0)` to the budget. Here p0 averages the six
  Base final-token probability vectors. Only subject keys enter the write.
- **BoundedSubjectOptimization** starts at zero and minimizes mean final-token
  target cross-entropy over the six contexts using one vector per item.
  The normalized gradient step starts at 0.15 times the Base norm and decays
  linearly for 20 steps. We project after every step and keep each item's
  lowest-loss iterate, including the initial point.
- **UncappedSubjectOptimization** repeats the same optimization on EarlyMidRoute
  without activation projection. All five arms retain the layer-weight cap.

For each block we use the 0.5.0 uncentered second moment C of all 11,520
unpadded tokens in 1,024 synthetic windows. The inverse metric is
`Q = (C / mean(diag(C)) + lambda I)^(-1)`. The edit ridge is the historical
multiplier (0.01 or 0.25) times `max(trace(K^T Q K) / 12, 1e-10)` using the
frozen Base exact-prompt development calibration keys. Each live fit uses
subject keys. We bound the realized weight change by 25% of the Base layer
Frobenius norm, subtract the realized float32 change times the live keys from
the residual, and recompute subsequent keys under all preceding replacements.

## Selection and specificity

The [grid](results/dev_4c_grid_results.json) crosses seven Pythia or eight
SmolLM2 nonterminal routes with rho in {0.5, 1.25}. We replayed the historical
development selection for lambda and checked the other value on the selected
bounded route as a diagnostic only. Direct paraphrase flips supply the grid
tie-break. All five selected cells receive complete omission replay.

A strict success requires a Base miss, a full edit hit and a miss when only
that edit is omitted. Every omission starts from Base, removes all six prefix
rows, retains the other item-local targets and refits every block. For each
other subject with a different target, we count a new top-1 intrusion when
the omitted color wins only in the full fit. We retain paired predictions,
log probabilities and ranks, with shifts computed as full minus omission.
Rank one is best. Control intrusion means a change from outside to inside
the active color set. Control KL uses Base as its first argument.

A bounded candidate must reach 6/12 LOEO, stay within 1.20 times Base anchor
PPL, keep both intrusion rates at or below 0.10 and preserve at least 0.85 of
control predictions. Among feasible candidates we prefer more bounded flips,
more combined bounded and direct flips, higher LOEO, higher route mean
sensitivity, lower PPL, then smaller first block. Remaining ties retain grid
order. If none qualify, mark infeasibility and prefer higher LOEO then more
bounded flips among candidates within the PPL limit.

## Evidence and reproduction

The [development freeze](results/dev_4c_freeze_manifest.json) at commit
`ecfb2b4b6e2690f0a4940be2428d5ee951ca89c8` pins the environment, model
revisions, 13 study files and historical inputs. Development used
`python -B develop.py` followed by `python -B freeze.py` on that file set.
The study version leaves the package version unchanged.

The single-use gate verified the freeze and created an exclusive receipt
before importing the evaluation module. The run used four CPU threads,
float32 weights and a disposable checkpoint cache. The receipt is consumed.
For an offline audit, check [SHA256SUMS](SHA256SUMS) from the repository
root and run the tests here. The original development inventory rejects
additions. Its test uses a temporary snapshot of the current pinned files
and manifest. The receipt tests verify the full scored study separately,
including the copied declaration, predictions, omissions and paired statistics.

The external reference is the frozen 0.5.0 Combined arm. Where a Base
paraphrase already hit, the scorer replayed Combined to recover raw hit
counts and required agreement with the archived flip fractions. Each
contrast uses seed 119 plus batch size. The raw files also give PPL ratios
(ratio of ratios for the interaction), signed rank and log-probability
shifts, and subject-level outcomes.
