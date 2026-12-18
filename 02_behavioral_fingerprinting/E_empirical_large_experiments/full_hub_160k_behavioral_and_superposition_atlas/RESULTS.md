# Nine validation bridges test transfer

The stitched atlas had lower coordinate error than both named comparators,
shuffled pairing and variance truncation. Independent charts and a random
fit draw both had lower error than stitching. Every R squared was negative.
These data support the narrow comparison with the two named controls.
They give no evidence for reliable absolute coordinate prediction.

## Cross-modal prediction

Nine validation checkpoints from eight ancestry components supplied 22
ordered pairs. Each prediction uses a source view and targets two principal
coordinates of the destination. Several pairs share a checkpoint. With a
single validation VLM bridge and two audio bridges, individual cases can
strongly influence the pooled estimate.

| Arm | R squared | Cosine | MSE | Cycle RMSE |
| --- | ---: | ---: | ---: | ---: |
| Full subspace | -2.26291 | 0.14629 | 138.61857 | 5.94718 |
| Shuffled | -3.54194 | 0.18198 | 192.95559 | 7.93387 |
| Top two | -258.85515 | 0.14456 | 11039.44552 | 0.00053 |
| Independent | -1.00128 | 0.12378 | 85.02033 | n/a |
| Random | -2.04826 | 0.09579 | 129.49935 | 17.25190 |

The top-two control nearly returned its input after a cycle and produced
the highest prediction error. A reversible map can still predict the wrong
destination. The independent baseline has no learned return map. All arms
remain in the confirmation rule.

## What the atlas measures

Across 160,000 repository names, 158 checkpoints had direct observations.
The other rows are 145,665 header predictions, 14,163 exact weight aliases
and 14 NF4 parent surrogates. There were zero cached adapter runs. An alias
copies its canonical row, which can itself be a header prediction. The
repository count therefore greatly exceeds the behavioral sample size.

| Chart | Repositories | Live by family | Fit bridges | Validation bridges | Reserved bridges | Fit rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| causal_text_llm | 73,235 | 89 | 34 | 7 | 8 | 2 |
| vision_language_vlm | 11,554 | 10 | 7 | 1 | 2 | 2 |
| vision_encoder_diffusion | 18,858 | 20 | 20 | 3 | 4 | 2 |
| audio_speech | 14,694 | 13 | 9 | 2 | 2 | 2 |
| ssm_recurrent | 742 | 11 | 7 | 2 | 2 | 2 |
| bidirectional_encoder | 40,917 | 15 | 24 | 4 | 4 | 2 |

The live column counts each checkpoint once in its primary family.
Bridge columns count each chart observed on a multi-view checkpoint.
There were 47 fit bridges from 36 components. Ten reserved bridges remain
sealed. All charts used the same 256 fit-selected counterfactual pairs.

| Split | Repositories | Components | Live checkpoints | Live components |
| --- | ---: | ---: | ---: | ---: |
| Fit | 115,060 | 53,830 | 111 | 49 |
| Validation | 22,390 | 11,536 | 23 | 14 |
| Held out | 22,550 | 11,536 | 24 | 15 |

Of 165,965 single-file inspections, 253 failed range or header checks.
After excluding unparented declared adapters and merges, 165,365 remained
available. The deterministic sample also included pinned reference models.
Alias contraction exposed ancestry cycles. The sampling rule excluded
75 contributing uploads and replenished their places. No recorded parent,
shared external parent or weight alias crossed a split. The 79,723 recorded
edges cannot rule out unreported ancestry.

Seven public repository records carried a gating flag. Availability and
download rank influenced inclusion. The largest live models were the two
Qwen2.5-72B variants. DeepSeek-R1 and V3, SDXL and FLUX provided metadata.
The survey did not measure diffusion denoising or 671B inference.

## Donor retrieval

The 2,400,000 Boolean entries contain 777 positive decisions. Direct
evidence covered 123 next-token models and six masked encoders, including
92 checkpoints with at least one billion parameters across the two methods.
The other 159,871 rows have no direct evidence and are ineligible. A false
entry can reflect missing data, a failed screen or inherited exclusion.
It does not establish training contamination.

The export contains 48 fit donors from 20 components. Of these, 45 have
at least one billion parameters. Only Pythia-70M passed all 15 screens.
MBPP admits only that donor, so the retrieval arms coincide there. The
exported vectors must be filtered separately for every suite.

The table gives mean utility in nats per source byte on the third prompt
excerpt. Larger is better. Views count validation queries with an eligible
within-chart donor. The macro means are -0.77182 for stitching, -0.75984
for shuffled pairing, -0.78445 for the top-two control, -0.76503 for
independent charts and -0.84260 for random retrieval. Shuffling improved
the mean over stitching. These measurements concern prompt prediction.
They do not establish answer accuracy, editing gains or training-set
cleanliness. The visual suite screens use question text alone.

| Suite | Fit donors | Views | Full subspace | Shuffled | Top two | Independent | Random |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| math_500 | 10 | 9 | -0.76410 | -0.76410 | -0.76665 | -0.79664 | -0.94057 |
| aime_2024_2025 | 31 | 15 | -0.48337 | -0.47363 | -0.53334 | -0.49940 | -0.52893 |
| minerva_math | 35 | 13 | -0.82544 | -0.81329 | -0.71438 | -0.67305 | -1.04032 |
| mmlu_pro | 47 | 15 | -0.60719 | -0.59740 | -0.65874 | -0.60153 | -0.66006 |
| ifeval | 47 | 15 | -0.64758 | -0.64454 | -0.67691 | -0.68114 | -0.69430 |
| leaderboard_bbh | 6 | 9 | -1.28351 | -1.19355 | -1.27828 | -1.28528 | -1.35381 |
| leaderboard_musr | 46 | 15 | -1.10228 | -1.11802 | -1.12877 | -1.12856 | -1.11667 |
| mbpp | 1 | 7 | -1.34058 | -1.34058 | -1.34058 | -1.34058 | -1.34058 |
| humaneval | 38 | 15 | -0.57277 | -0.57541 | -0.62297 | -0.57304 | -0.60601 |
| livecodebench | 34 | 15 | -0.45476 | -0.44716 | -0.49162 | -0.46263 | -0.45957 |
| bigcodebench | 45 | 15 | -0.51658 | -0.51835 | -0.54229 | -0.53257 | -0.55731 |
| mmmu | 48 | 15 | -0.63430 | -0.62431 | -0.65580 | -0.67748 | -0.69335 |
| mathvista | 39 | 15 | -1.24229 | -1.17202 | -1.22993 | -1.08790 | -1.42629 |
| chartqa | 26 | 15 | -0.56228 | -0.57638 | -0.59289 | -0.59110 | -0.67835 |
| docvqa | 45 | 15 | -0.54020 | -0.53893 | -0.53368 | -0.54461 | -0.54283 |

## Measurement checks and limitations

The first streaming trial exceeded the 0.5 log-probability tolerance.
Matching native masks and batches gave zero maximum token error and
minimum hidden cosine above 0.999999 on 578 Qwen2.5-0.5B inputs. Both
72B runs verified 37 weight files and peaked at 2,860,861,952 allocated
GPU bytes each. A failed 32B transfer was discarded and rerun. The
successful cohort comprises 156 L40S and two A100 runs. The GPU workers
used Python 3.11 or 3.13 with the same PyTorch and Transformers versions.

In a fit-only pilot on a partial cohort, the encoder chart had rank zero
when standalone bidirectional encoders supplied assignment text alone.
Before validation, all 15 were measured again on both assignments and
reasoning questions. The minimum cosine between repeated assignment
readings was 0.999845. Only the paired run enters the analysis. This
development decision and the shared wording across views limit inference.
The Jacobian spectra describe local readout sensitivity to a common
representation perturbation. They do not identify interference in weights.

A network-isolated L40S worker reproduced the synthetic decision rule on
one case. Production claim, intent, worker entry, output and export were
all absent at freeze. No reserved prediction errors or utilities were scored.
