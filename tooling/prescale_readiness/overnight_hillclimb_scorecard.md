# Pre-scale readiness after the paired follow-ups

| Check | Decision | Evidence on the evaluated panels |
| --- | --- | --- |
| B1 four-choice accuracy | BLOCK | No reserved arm beat the development mean in either cohort. |
| Continuous profiles | Mixed | Raw ridge predicted T3 contrasts. Open observations predicted text loss levels. The pre-registered 2B combined ridge missed relative text loss. |
| Relative byte-NLL (2C) | Exploratory | Post-lockbox normalized ridge scored 0.9273 full and 0.8602 parent-deduplicated on the same four families. |
| CIFAR-100 residual layout | PASS | Probe ridge and both skip variants beat zero weights on Split 2. |
| Compositional byte NLL | PASS | Locked refinement beat Linear on 2/4 pairs at each size. Selected 410M refinement beat Base on 4/4. |
| Exact compositional answers | HOLD | At 410M, locked and selected OwnProbe refinement scored 5/256 and 2/256, all on S0+S4. |
| Paraphrase transfer | HOLD | At 32 edits, all ten routes scored 0/32 on both wordings together. |

## CIFAR-100 decoding

**Split 2 calibration changed from BLOCK to PASS.** The validation-selected decoder must beat zero weights on unseen residual tasks. The follow-up reused the original tasks.

| Method | Split 1 KL | Accuracy | Split 2 KL | Accuracy |
| --- | ---: | ---: | ---: | ---: |
| SANE-ChunkParallel | 1.15885 | 24.11% | 2.09561 | 13.14% |
| Origin-ZeroBase | 1.47993 | 10.00% | 1.68192 | 10.00% |
| HybridTrunk-ClosedFormProbeRidge | 0.83655 | 36.45% | 1.25847 | 28.94% |
| ReZero-StrictUnseenSkip | 0.83655 | 36.45% | 1.24865 | 29.69% |
| ReZero-SkipAugmented | 0.83521 | 36.54% | 1.25013 | 30.15% |

On Split 1, the paired change from SANE to SkipAugmented was -0.32364 KL (two-sided p = 0.0078125). Probe ridge alone beat zero weights on Split 2. Augmented minus strict was +0.00148 KL (95% interval -0.00401 to +0.00604). These comparisons do not isolate a gain from skip augmentation over probe ridge.

## Pythia-70M adapter decoding

The original 0.5.0 operator bank scored 7.00689 disjoint byte NLL. With separate CPU fits, the v2 forced mixture scored 40.75490 and its zero gate scored 2.65354. The fits and training loss changed together.

At cap 1 in 0.5.2, the byte NLL check compares six steps with Base. Exact answers require all tokens to match. Zero exact answers block that check.

| Panel | Operator L_min, Pos0 to six steps | Base NLL | Pos0 NLL | Six-step NLL | NLL check | Six-step token accuracy | Exact answers |
| --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| Disjoint | 2.50111 to 1.47382 | 2.51969 | 3.46009 | 2.14051 | PASS | 37.60% | 0% BLOCK |
| Compositional | 2.77610 to 0.87381 | 2.81516 | 2.95177 | 2.95077 | BLOCK | 30.54% | 0% BLOCK |

Six steps abstained on 6/8 disjoint fits. Mean byte NLL changed by -0.37918 against Base and -1.31958 against Pos0. Unit conversion supplied the entire gain over Base, yet six-step loss there was 0.05539 higher than Pos0. Horizon and token support changed together, and the disjoint penalty changed. Proposition 1 gives a finite lower bound on the 16 training adapters. Its decrease does not establish recovery on new tasks.

### Probe KL refinement (3B-v4)

OwnProbe at cap 1 adjusts the finite-secant weights to reduce six-step probe KL. The NLL check compares the refined adapter with Base. The frozen refinement contrast compares it with the linear fit on the same four units.

| Panel | Base NLL | Linear NLL | Refined NLL | Change vs linear | NLL vs Base | Token accuracy | Exact answers |
| --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| Disjoint | 2.519686 | 2.140510 | 2.228964 | +0.088454 | PASS | 37.42% | 0% HOLD |
| Compositional | 2.815157 | 2.950766 | 2.667683 | -0.283083 | PASS | 36.38% | 0% HOLD |

Refinement lowered answer loss on 2/4 skill pairs and raised it on the others. S1+S5 supplied 93.3% of the net gain over linear. Disjoint answer loss rose despite better probe fit. Both panels reuse earlier tasks.

## Pythia-410M compositional LoRA scale gate (0.6.0)

Paired exploratory lineage scaling. Both teacher and receiver change size. Two seeds share the same 128 prompts. Exact completion requires every teacher-forced answer token to match. The direct reference fits each pair for 24 steps.

| Arm | Lambda | Nats/byte | Token accuracy | Exact answers | Pairs with hits |
| --- | ---: | ---: | ---: | ---: | --- |
| Base | - | 1.965126 | 27.851% | 0/256 | None |
| ConditionalPrefix | - | 2.230790 | 32.963% | 0/256 | None |
| Direct pair teacher | - | 1.565985 | 51.004% | 2/256 | S3+S7 |
| OwnProbe locked Linear | 10 | 1.723252 | 44.896% | 5/256 | S0+S4 |
| OwnProbe locked Top4Refined | 10 | 1.607325 | 45.605% | 5/256 | S0+S4 |
| OwnProbe selected Top4Refined | 100 | 1.389223 | 50.369% | 2/256 | S0+S4 |
| MeanProbe selected Top4Refined | 100 | 1.873230 | 33.511% | 6/256 | S3+S7 |

At the locked 70M penalty (lambda = 10), refinement gained +0.115927 nats/byte over Linear on average and won 2/4 pairs. Both arms improved in answer loss and token accuracy from 70M to 410M. Direct-teacher answer scores played no role in selection. Validation teachers supplied the probe KL targets. Validation-selected OwnProbe (lambda = 100) beat 410M Base on byte NLL in 4/4 pairs.

**HOLD for exact completion across pairs.** OwnProbe produced exact hits only on S0+S4. The MeanProbe and direct pair teacher hits came only from S3+S7. The lowest mean loss still yielded just two exact answers.

## Editing at 32 edits

Anchor perplexity returned near Base with bounded writes. Strict leave-one-edit-out (LOEO) counts exact-prompt flips lost on refitting without that edit. Paraphrase flips count new hits on two held-out phrasings per subject.

| Model | Stage | Base perplexity | Anchor perplexity | Strict LOEO | Paraphrase flips |
| --- | --- | ---: | ---: | ---: | ---: |
| Pythia-70M | SingleBlock | 138.87 | 1261.73 | 25/32 | 3/64 |
| Pythia-70M | 0.4.0 | 138.87 | 1906.89 | 27/32 | 9/64 |
| Pythia-70M | 0.5.0 | 138.87 | 142.36 | 29/32 | 8/64 |
| Pythia-70M | 0.5.1 | 138.87 | 142.62 | 29/32 | 8/64 |
| Pythia-70M | 0.5.2 | 138.87 | 142.53 | 28/32 | 5/64 |
| SmolLM2-135M | SingleBlock | 55.19 | 599.69 | 6/32 | 0/64 |
| SmolLM2-135M | 0.4.0 | 55.19 | 510.66 | 21/32 | 2/64 |
| SmolLM2-135M | 0.5.0 | 55.19 | 55.50 | 22/32 | 12/64 |
| SmolLM2-135M | 0.5.1 | 55.19 | 54.98 | 29/32 | 15/64 |
| SmolLM2-135M | 0.5.2 | 55.19 | 55.22 | 25/32 | 11/64 |

**HOLD for relation-invariant transfer below 150M parameters.** With 0.5.1 EarlyMidRoute, neither model got both paraphrases right for any subject. The routing comparison reused the 0.5.0 subjects.

In 4D (0.5.2), replacing five post-subject verbs together reduced paraphrase flips on both models relative to the replayed 4C (0.5.1) control. The result contradicts the predicted gain for these substitutions. The split was reused and some evaluation names were visible in source before fitting.

| Model | Change in flips (percentage points) | Paired 95% interval |
| --- | ---: | ---: |
| pythia-70m | -4.6875 | -10.9375 to +1.5625 |
| SmolLM2-135M | -6.2500 | -12.5000 to -1.5625 |

## SmolLM2-360M and Pythia-410M 32-edit paraphrase scale gate (0.6.0)

**HOLD for two-wording generalization.** Across all ten arms, every flip occurred on the second template (index 1), `For {subject}, the designated color is`. The first template (index 0), `{subject} uses the official color`, scored 0/32 in each arm. All Base prompts missed. Every arm had both_hit = 0/32 and both_new = 0/32. With zero discordant subjects on both_hit, exact McNemar p = 1.0 provides no evidence of equivalence.

Any-hit counts subjects with at least one correct wording. R/G/L counts retained, gained and lost subjects for the left route against the right. The two-sided exact McNemar p-values compare subject outcomes. Prompt gains use all 64 prompts and are in percentage points (pp). Comparisons are exploratory and unadjusted for multiplicity.

| Left vs right | Any-hit subjects | Any p | R/G/L | Prompt flips | Prompt gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| SmolLM2-360M (8 writes) early vs SmolLM2-135M early | 26/32 vs 15/32 | 0.00097656 | 15/11/0 | 26/64 vs 15/64 | +17.19 pp |
| SmolLM2-360M (8 writes) early vs SmolLM2-360M (8 writes) late | 26/32 vs 25/32 | 1.0 | 25/1/0 | 26/64 vs 25/64 | +1.56 pp |
| Pythia-410M (2 writes) early vs Pythia-70M early | 24/32 vs 8/32 | 0.00003052 | 8/16/0 | 24/64 vs 8/64 | +25.00 pp |
| Pythia-410M (2 writes) early vs Pythia-410M (2 writes) late | 24/32 vs 24/32 | 1.0 | 24/0/0 | 24/64 vs 24/64 | +0.00 pp |
| Pythia-410M (4 writes) early vs Pythia-70M early | 30/32 vs 8/32 | 4.76837e-7 | 8/22/0 | 30/64 vs 8/64 | +34.38 pp |
| Pythia-410M (4 writes) early vs Pythia-410M (4 writes) late | 30/32 vs 19/32 | 0.00097656 | 19/11/0 | 30/64 vs 19/64 | +17.19 pp |

SmolLM2-360M [23..30] shares 7 of 8 sites with its late control [24..31] (26/32 vs 25/32, any p = 1.0). Pythia-410M [14, 18] matches the relative depth and two-write budget of 70M and ties [14, 23] at 24/32. The [17..20] route doubles the 70M budget from two to four writes. Its within-scale late control uses [20..23].

Anchor perplexity stayed within 1% of Base on the larger models, yet 2 to 4 of 32 unedited predictions changed (28-30/32 preserved). Intrusions count new target colors on controls. Cross-edit bleed counts new intrusions relative to omission refits among eligible ordered pairs.

| Route | Block sites | Strict LOEO | Preserved | Intrusions | Cross-edit bleed | Anchor PPL / Base |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| SmolLM2-135M early | [5..12] | 29/32 | 32/32 | 0/32 | 0/896 | 0.99616 |
| SmolLM2-360M (8 writes) early | [23..30] | 26/32 | 29/32 | 0/32 | 2/896 | 0.99982 |
| SmolLM2-135M late | [22..29] | 21/32 | 32/32 | 0/32 | 1/896 | 1.00486 |
| SmolLM2-360M (8 writes) late | [24..31] | 26/32 | 30/32 | 0/32 | 0/896 | 1.00652 |
| Pythia-70M early | [3, 4] | 29/32 | 32/32 | 0/32 | 0/896 | 1.02700 |
| Pythia-410M (2 writes) early | [14, 18] | 27/32 | 29/32 | 0/32 | 0/896 | 1.00460 |
| Pythia-70M late | [3, 5] | 29/32 | 32/32 | 0/32 | 0/896 | 1.02544 |
| Pythia-410M (2 writes) late | [14, 23] | 27/32 | 29/32 | 0/32 | 0/896 | 1.00464 |
| Pythia-410M (4 writes) early | [17..20] | 27/32 | 28/32 | 0/32 | 0/896 | 1.00789 |
| Pythia-410M (4 writes) late | [20..23] | 24/32 | 30/32 | 0/32 | 0/896 | 1.00335 |

This exploratory comparison reused the causal_subject_routing_v3 (0.5.1) panel. Earlier source inspection exposed the first line of evaluation subject names and all 32 control names.

**Protocol deviation.** The frozen scale_gate_paraphrase_v5 procedure called for separate human approval of the freeze digest. Execution relied on standing overnight user authorization and independent automated scientific review. No separate per-digest human approval occurred. The start receipt (unseal_5a_start_receipt.json) attests only to the manifest digest and start timestamp.

## Behavioral fingerprinting

B1 used 512 probes. The paired development analysis used 12 families. T1 measures four-choice accuracy. T3 uses continuous contrasts on 256 items. Development R² uses nested leave-one-family-out predictions. Permutation p values use parent representatives.

| Cohort | B1 R² | B1 gate | T1 split-half r | T1 R² | T3 R² | T3 p |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| full | -0.07911 | BLOCK | 0.069 | -0.0084 | 0.8664 | 0.001 |
| parent deduplicated | -0.09581 | BLOCK | 0.149 | -0.0094 | 0.8776 | 0.001 |

### Paired follow-up on 4 reserved families

B1 previously evaluated all 16 families. Each arm uses its fixed development fit. Columns show pooled R². The last two columns use the selected 2B arm on one row per parent. The 1,000 permutations test target assignment within size strata conditional on fixed development fits. They do not compare arms.

#### Full

B1 includes 37 rows from 20 parents and 4 families. Open text includes 35 eligible rows from 19 parents and 4 families.

| Target | Col 0 | 2A | Mask only | Selected 2B | 2B pooled | 2B rep. R² | 2B rep. p |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| T1 accuracy | -0.0646 | -0.0048 | -0.0027 | fixed/ridge | -0.0642 | -0.0615 | 0.0889 |
| T2 relative NLL | -0.2339 | 0.0043 | -0.0051 | fixed/ridge | -0.0270 | -0.0223 | 0.2577 |
| T3 choice contrasts | 0.8660 | 0.8660 | 0.0224 | internal/ridge | -0.6133 | -1.3245 | 0.5924 |
| B1 uncentered NLL | -0.3900 | 0.8792 | 0.0157 | control/ridge | 0.7884 | 0.4903 | 0.0010 |
| Open relative NLL | -12.9941 | 0.1627 | -0.0819 | combined/ridge | -0.9938 | -2.4815 | 0.0240 |
| Open uncentered NLL | -12.9840 | -13.8607 | -0.1078 | open/ridge | 0.9981 | 0.9979 | 0.0010 |
| Open item NLL | -12.9812 | -12.9812 | -0.1077 | open/ridge | 0.9937 | 0.9934 | 0.0010 |

#### Parent deduplicated

B1 includes 20 rows from 20 parents and 4 families. Open text includes 19 eligible rows from 19 parents and 4 families.

| Target | Col 0 | 2A | Mask only | Selected 2B | 2B pooled | 2B rep. R² | 2B rep. p |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| T1 accuracy | -0.0422 | -0.0004 | -0.0063 | greedy/ridge | -0.0367 | -0.0367 | 0.2428 |
| T2 relative NLL | -0.0289 | -0.0093 | -0.0033 | fixed/ridge | -0.0060 | -0.0060 | 0.1748 |
| T3 choice contrasts | 0.8626 | 0.8626 | 0.0251 | greedy/ridge | 0.0117 | 0.0117 | 0.5614 |
| B1 uncentered NLL | -0.5726 | 0.4286 | 0.0196 | control/ridge | 0.5678 | 0.5678 | 0.0010 |
| Open relative NLL | -2.9606 | -0.0441 | -0.0731 | combined/ridge | -3.0464 | -3.0464 | 0.0040 |
| Open uncentered NLL | -2.6932 | 0.0013 | -0.1118 | open/ridge | 0.9939 | 0.9939 | 0.0010 |
| Open item NLL | -2.6966 | -2.6966 | -0.1115 | open/ridge | 0.9871 | 0.9871 | 0.0010 |

No arm beat the development mean for T1. Raw ridge retained strong T3 prediction. The open channel predicted uncentered domain and individual text byte NLL. The combined arm failed to beat the mean on relative open NLL in either cohort. The predictor and penalty changed between domain fits, so this comparison cannot isolate centering. The 32 open items measure byte loss, while T3 measures choice contrasts.

### Relative domain byte-NLL on the same reserved families

2C selected `ScaleNormalizedNLLOnly-OpenRidge` on development after observing the 2B results. This exploratory post-lockbox diagnostic provides no independent cohort confirmation. Each pooled R² uses the frozen development mean on identical eligible rows.

| Cohort | Rows | Pre-registered 2B combined R² | Post-lockbox 2C normalized R² | 2C raw NLL R² |
| --- | ---: | ---: | ---: | ---: |
| full | 35 | -0.9938 | 0.9273 | 0.9181 |
| parent deduplicated | 19 | -3.0464 | 0.8602 | 0.8870 |

Raw NLL ridge scored higher after deduplication. The development choice stays fixed.

## Provenance

The JSON companion lists SHA-256 hashes for all committed inputs. These retrospective checks leave the original study decisions unchanged.

Regenerate from the repository root after new results are committed.

```sh
python -m tooling.prescale_readiness build-post-hillclimb --output-dir tooling/prescale_readiness
```
