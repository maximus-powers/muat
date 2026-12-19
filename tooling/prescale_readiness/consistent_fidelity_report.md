# Single-pass checkpoint fidelity

ProbeKLRefined matched 93.13% of teacher predictions. Across all 3,203 tokens its continuous KL swap advantage was -0.00138 [-0.00462, +0.00153]. On the 258 teacher-disagreement tokens D alone (8.05%), it was -0.03308 [-0.07357, +0.00292]. Brackets show recorded 95% sequence-bootstrap intervals. The discrete matched advantage on D was +2.13 percentage points overall and -25.00 points on SQL. Overall agreement alone cannot establish that the decoder recovered individual subjects.

Each model sees every held-out sequence once in parallel with the true prefix. We exclude padding and the last position without a label. KL and NLL use natural logs. Shared-frame scores use block outputs before the final normalization.

## Weight decoding on Pythia-70M

On templated validation sequences, 0/4 weak teachers passed (mean relative NLL change expressed as a gain of -59.00%), versus 24/24 four-block specialists (+86.10%). All six comparisons share the same eight held-out teachers and the same validation gate. Each teacher must improve domain NLL by at least 0.15 nats/token and 10%.

| Group | Passing | Mean gain | Min gain | Mean fraction saved | Min fraction saved |
| --- | --- | --- | --- | --- | --- |
| Weak | 0/4 | -1.92438 | -4.98232 | -0.59003 | -1.62699 |
| All multi-layer | 24/24 | 3.28125 | 2.50125 | 0.86095 | 0.72650 |
| Test only | 8/8 | 3.29709 | 2.50125 | 0.86442 | 0.81679 |

| Domain | Base validation NLL | Weak | Bank 1 | Bank 2 | Bank 3 | Validation | Test A | Test B |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| JSON | 3.06230 | 8.04462 | 0.42740 | 0.44344 | 0.48300 | 0.42226 | 0.56104 | 0.48098 |
| SQL | 3.47138 | 4.44320 | 0.51387 | 0.57643 | 0.52585 | 0.48944 | 0.45521 | 0.63578 |
| Python | 3.50715 | 4.75797 | 0.55183 | 0.95919 | 0.53923 | 0.42003 | 0.50624 | 0.41468 |
| Science | 5.10172 | 5.59426 | 0.51711 | 0.45755 | 0.46280 | 0.40736 | 0.41193 | 0.44253 |

Both regimes use rank 8 and alpha 16. Weak teachers fit six-token endings for 24 AdamW steps at 0.003 with batches of eight on block 5 (Q, V and MLP). Specialists fit complete sequences for a fixed 160 steps at 0.0015 with one example per step on MLP outputs in blocks 2 through 5. We did not test asymptotic convergence. This contrast changes the objective and budget together. The weak self-comparison is the identity ceiling. Its NLL measures the cost of perfect imitation.

Three style mixtures per domain form the bank. Separate seeds and mixture draws supply one validation teacher and two test teachers per domain. The 32 stratified probes each supply six continuation positions. Four validation teachers select the nonnegative log-probability secant ridge penalty (0.05) and the top-four coordinate step (0.25) by mean refined probe KL (0.44173). We keep Base if ridge fails to improve probe KL. Refinement accepts only an improvement.

CrossDomainProbeControl uses the ridge solution from the next domain in the cycle JSON, SQL, Python, Science, JSON. Test A supplies A and B supplies B. SameDomainSiblingProbeControl exchanges the A and B ridge solutions within each domain. Both controls keep the target teacher and evaluation prefixes fixed.

The training, probe, validation and test identifiers occupy disjoint ranges. After a length audit, we extended the JSON and SQL templates and reserved fresh test identifiers 600 through 631. The summary retains the earlier pilot separately. All eight decodes were fixed before constructing the new evaluation sequences. The 128 evaluation sequences use fresh IDs within shared templated formats, 32 per domain.

### Held-out subject means

Each subject has equal weight. Top 5 overlap is the intersection size divided by five. CKA uses the first block reaching each depth fraction.

| Comparison | Forward KL | Reverse KL | JS | Top 1 | Top 5 overlap | Top 1 in 5 | Target NLL | Candidate NLL |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Weak vs Base | 2.78382 | 5.63096 | 0.35058 | 0.30940 | 0.38373 | 0.65508 | 5.62360 | 3.77440 |
| Weak self | 0.00000 | 0.00000 | 0.00000 | 1.00000 | 1.00000 | 1.00000 | 5.62360 | 5.62360 |
| Base | 3.47699 | 12.97676 | 0.47454 | 0.36799 | 0.29808 | 0.55779 | 0.70485 | 3.77440 |
| MeanAdapter | 1.06445 | 5.06454 | 0.20626 | 0.67826 | 0.42042 | 0.79360 | 0.70485 | 1.58320 |
| SameDomainSiblingProbeControl | 0.04130 | 0.07889 | 0.00988 | 0.92971 | 0.62964 | 0.96334 | 0.70485 | 0.69191 |
| ClosedFormProbeRidge | 0.04300 | 0.07269 | 0.00962 | 0.92840 | 0.62973 | 0.96997 | 0.70485 | 0.69191 |
| ProbeKLRefined | 0.04243 | 0.07355 | 0.00954 | 0.93133 | 0.63026 | 0.96997 | 0.70485 | 0.68359 |
| CrossDomainProbeControl | 4.62286 | 12.71200 | 0.45013 | 0.33631 | 0.23853 | 0.48262 | 0.70485 | 5.07646 |

| Comparison | Cosine | Relative L2 | Token relative L2 | CKA 25% | 50% | 75% | 100% | Mean CKA |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Weak vs Base | 0.99484 | 0.04837 | 0.04840 | 1.00000 | 1.00000 | 1.00000 | 0.85028 | 0.96257 |
| Weak self | 1.00000 | 0.00000 | 0.00000 | 1.00000 | 1.00000 | 1.00000 | 1.00000 | 1.00000 |
| Base | 0.87496 | 0.34327 | 0.50857 | 1.00000 | 0.99976 | 0.93552 | 0.21103 | 0.78658 |
| MeanAdapter | 0.92007 | 0.23302 | 0.31434 | 1.00000 | 0.99979 | 0.94629 | 0.63713 | 0.89580 |
| SameDomainSiblingProbeControl | 0.95166 | 0.17106 | 0.23782 | 1.00000 | 0.99982 | 0.96823 | 0.89852 | 0.96664 |
| ClosedFormProbeRidge | 0.95336 | 0.16538 | 0.23063 | 1.00000 | 0.99982 | 0.96980 | 0.90833 | 0.96949 |
| ProbeKLRefined | 0.95388 | 0.16512 | 0.23037 | 1.00000 | 0.99983 | 0.96979 | 0.90720 | 0.96920 |
| CrossDomainProbeControl | 0.88449 | 0.29380 | 0.40618 | 1.00000 | 0.99973 | 0.93225 | 0.36850 | 0.82512 |

ClosedFormProbeRidge yielded mean forward KL 0.04300 nats/token. Its matched CrossDomainProbeControl raised this to 4.62286 nats/token. SameDomainSiblingProbeControl yielded 0.04130. Changing domains reduced top-1 agreement from 92.84% to 33.63%, residual cosine from 0.95336 to 0.88449 and mean CKA from 0.96949 to 0.82512.

### Within-domain swaps

The two teachers disagreed on 8.05% of positions (D). With three operators per domain, the refined decoder's all-token KL interval includes zero. This study does not establish reliable discrimination between siblings. The pooled row weights tokens equally. Brackets give 95% percentile intervals from 1,000 paired sequence resamples with seed 0. These intervals condition on the fitted subjects and omit uncertainty from retraining or choosing new domains.

| Panel | Arm | D / tokens | Rate | Matched | Swapped | Advantage | KL advantage, all | KL advantage, D |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Pooled | Base | 258/3203 | 0.08055 | 0.00000 | 0.00000 | 0.00000 | 0.00000 [0.00000, 0.00000] | 0.00000 [0.00000, 0.00000] |
| Pooled | MeanAdapter | 258/3203 | 0.08055 | 0.06589 | 0.06589 | 0.00000 | 0.00000 [0.00000, 0.00000] | 0.00000 [0.00000, 0.00000] |
| Pooled | SameDomainSiblingProbeControl | 258/3203 | 0.08055 | 0.12984 | 0.11240 | 0.01744 | 0.00180 [-0.00106, 0.00492] | 0.03722 [0.00182, 0.07642] |
| Pooled | ClosedFormProbeRidge | 258/3203 | 0.08055 | 0.11240 | 0.12984 | -0.01744 | -0.00180 [-0.00492, 0.00106] | -0.03722 [-0.07642, -0.00182] |
| Pooled | ProbeKLRefined | 258/3203 | 0.08055 | 0.15116 | 0.12984 | 0.02132 | -0.00138 [-0.00462, 0.00153] | -0.03308 [-0.07357, 0.00292] |
| JSON | Base | 64/810 | 0.07901 | 0.00000 | 0.00000 | 0.00000 | 0.00000 [0.00000, 0.00000] | 0.00000 [0.00000, 0.00000] |
| JSON | MeanAdapter | 64/810 | 0.07901 | 0.00000 | 0.00000 | 0.00000 | 0.00000 [0.00000, 0.00000] | 0.00000 [0.00000, 0.00000] |
| JSON | SameDomainSiblingProbeControl | 64/810 | 0.07901 | 0.10156 | 0.06250 | 0.03906 | -0.00760 [-0.00791, -0.00727] | -0.09133 [-0.09430, -0.08850] |
| JSON | ClosedFormProbeRidge | 64/810 | 0.07901 | 0.06250 | 0.10156 | -0.03906 | 0.00760 [0.00727, 0.00791] | 0.09133 [0.08850, 0.09430] |
| JSON | ProbeKLRefined | 64/810 | 0.07901 | 0.21875 | 0.10156 | 0.11719 | 0.00698 [0.00667, 0.00727] | 0.08373 [0.08093, 0.08646] |
| SQL | Base | 64/810 | 0.07901 | 0.00000 | 0.00000 | 0.00000 | 0.00000 [0.00000, 0.00000] | 0.00000 [0.00000, 0.00000] |
| SQL | MeanAdapter | 64/810 | 0.07901 | 0.00000 | 0.00000 | 0.00000 | 0.00000 [0.00000, 0.00000] | 0.00000 [0.00000, 0.00000] |
| SQL | SameDomainSiblingProbeControl | 64/810 | 0.07901 | 0.25000 | 0.00000 | 0.25000 | 0.03069 [0.03011, 0.03131] | 0.40852 [0.40846, 0.40859] |
| SQL | ClosedFormProbeRidge | 64/810 | 0.07901 | 0.00000 | 0.25000 | -0.25000 | -0.03069 [-0.03131, -0.03011] | -0.40852 [-0.40859, -0.40846] |
| SQL | ProbeKLRefined | 64/810 | 0.07901 | 0.00000 | 0.25000 | -0.25000 | -0.03085 [-0.03150, -0.03025] | -0.41148 [-0.41152, -0.41143] |
| Python | Base | 66/794 | 0.08312 | 0.00000 | 0.00000 | 0.00000 | 0.00000 [0.00000, 0.00000] | 0.00000 [0.00000, 0.00000] |
| Python | MeanAdapter | 66/794 | 0.08312 | 0.01515 | 0.01515 | 0.00000 | 0.00000 [0.00000, 0.00000] | 0.00000 [0.00000, 0.00000] |
| Python | SameDomainSiblingProbeControl | 66/794 | 0.08312 | 0.00758 | 0.26515 | -0.25758 | -0.01463 [-0.01544, -0.01387] | -0.14255 [-0.14404, -0.14057] |
| Python | ClosedFormProbeRidge | 66/794 | 0.08312 | 0.26515 | 0.00758 | 0.25758 | 0.01463 [0.01387, 0.01544] | 0.14255 [0.14057, 0.14404] |
| Python | ProbeKLRefined | 66/794 | 0.08312 | 0.26515 | 0.00758 | 0.25758 | 0.01665 [0.01556, 0.01786] | 0.16300 [0.16135, 0.16549] |
| Science | Base | 64/789 | 0.08112 | 0.00000 | 0.00000 | 0.00000 | 0.00000 [0.00000, 0.00000] | 0.00000 [0.00000, 0.00000] |
| Science | MeanAdapter | 64/789 | 0.08112 | 0.25000 | 0.25000 | 0.00000 | 0.00000 [0.00000, 0.00000] | 0.00000 [0.00000, 0.00000] |
| Science | SameDomainSiblingProbeControl | 64/789 | 0.08112 | 0.16406 | 0.11719 | 0.04688 | -0.00167 [-0.00191, -0.00145] | -0.02016 [-0.02271, -0.01779] |
| Science | ClosedFormProbeRidge | 64/789 | 0.08112 | 0.11719 | 0.16406 | -0.04688 | 0.00167 [0.00145, 0.00191] | 0.02016 [0.01779, 0.02271] |
| Science | ProbeKLRefined | 64/789 | 0.08112 | 0.11719 | 0.16406 | -0.04688 | 0.00216 [0.00194, 0.00239] | 0.02629 [0.02375, 0.02893] |

## Weight editing with 32 simultaneous edits

The historical subject-routing panel supplies the last 32 subject-color associations for editing. We scored preservation on 64 reused evaluation anchors from multiblock_editing_and_merging/panels.py (48 English sentences and 16 code snippets). Each omission removes one edit and refits all ordered writes from Base. Strict success requires a Base miss, a full hit and an omission miss. The intervention score averages the change in natural log probability on the exact prompts.

Hard uses a late-route hard-nullspace solver with 32 final-token vectors, uncapped writes and a zero cutoff on both models. The original SmolLM2 configuration used 0.01. Soft uses early-mid routing and soft Tikhonov regularization with 11,520 unpadded tokens across 1,024 windows, damping 0.001 for Pythia and 0.1 for SmolLM2, a 25% weight cap, and 20 bounded optimization steps over six prefixes per item. The activation budget is 1.25 times the mean Base norm. Route, solver, context, and covariance change together. Small differences from historical perplexities can arise from batching and float64 scoring.

| Model and arm | Blocks | Base PPL | Edited PPL | Mean log p shift | Exact /32 | Strict LOEO /32 |
| --- | --- | --- | --- | --- | --- | --- |
| pythia-70m Hard | 3, 5 | 138.87114 | 1906.94129 | 4.61994 | 32 | 27 |
| pythia-70m Soft | 3, 4 | 138.87114 | 142.61976 | 4.12997 | 31 | 29 |
| SmolLM2-135M Hard | 22, 23, 24, 25, 26, 27, 28, 29 | 55.19408 | 501.90163 | -1.05091 | 24 | 21 |
| SmolLM2-135M Soft | 5, 6, 7, 8, 9, 10, 11, 12 | 55.19408 | 54.98232 | 3.04567 | 31 | 29 |

| Comparison | Forward KL | Reverse KL | JS | Top 1 | Top 5 overlap | Top 1 in 5 | Target NLL | Candidate NLL |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pythia-70m Hard | 2.39786 | 3.14933 | 0.33937 | 0.20306 | 0.35153 | 0.35371 | 4.93355 | 7.55326 |
| pythia-70m Soft | 0.03141 | 0.03174 | 0.00762 | 0.87773 | 0.89432 | 0.99563 | 4.93355 | 4.96018 |
| SmolLM2-135M Hard | 2.48239 | 2.67530 | 0.23716 | 0.42418 | 0.50857 | 0.61319 | 4.01086 | 6.21840 |
| SmolLM2-135M Soft | 0.00217 | 0.00216 | 0.00054 | 0.97802 | 0.97714 | 1.00000 | 4.01086 | 4.00701 |

| Comparison | Cosine | Relative L2 | Token relative L2 | CKA 25% | 50% | 75% | 100% | Mean CKA |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pythia-70m Hard | 0.89250 | 0.21726 | 0.40232 | 1.00000 | 1.00000 | 0.98032 | 0.51052 | 0.87271 |
| pythia-70m Soft | 0.99727 | 0.02447 | 0.04085 | 1.00000 | 1.00000 | 0.99909 | 0.96790 | 0.99175 |
| SmolLM2-135M Hard | 0.97966 | 0.02879 | 0.09238 | 1.00000 | 1.00000 | 1.00000 | 0.86307 | 0.96577 |
| SmolLM2-135M Soft | 0.99967 | 0.00578 | 0.01930 | 1.00000 | 1.00000 | 1.00000 | 0.99960 | 0.99990 |

## Block measurements

Block numbers are zero-based. Relative L2 divides the Frobenius norm of the difference by the target norm. Token relative L2 averages individual ratios.

| Comparison | Block | Cosine | Relative L2 | Token relative L2 |
| --- | --- | --- | --- | --- |
| Weak vs Base | 0 | 1.00000 | 0.00000 | 0.00000 |
| Weak vs Base | 1 | 1.00000 | 0.00000 | 0.00000 |
| Weak vs Base | 2 | 1.00000 | 0.00000 | 0.00000 |
| Weak vs Base | 3 | 1.00000 | 0.00000 | 0.00000 |
| Weak vs Base | 4 | 1.00000 | 0.00000 | 0.00000 |
| Weak vs Base | 5 | 0.96903 | 0.29020 | 0.29039 |
| Weak self | 0 | 1.00000 | 0.00000 | 0.00000 |
| Weak self | 1 | 1.00000 | 0.00000 | 0.00000 |
| Weak self | 2 | 1.00000 | 0.00000 | 0.00000 |
| Weak self | 3 | 1.00000 | 0.00000 | 0.00000 |
| Weak self | 4 | 1.00000 | 0.00000 | 0.00000 |
| Weak self | 5 | 1.00000 | 0.00000 | 0.00000 |
| Base | 0 | 1.00000 | 0.00000 | 0.00000 |
| Base | 1 | 1.00000 | 0.00000 | 0.00000 |
| Base | 2 | 0.97359 | 0.13969 | 0.20813 |
| Base | 3 | 0.85408 | 0.29159 | 0.51074 |
| Base | 4 | 0.67020 | 0.61276 | 0.74515 |
| Base | 5 | 0.75191 | 1.01558 | 1.58743 |
| MeanAdapter | 0 | 1.00000 | 0.00000 | 0.00000 |
| MeanAdapter | 1 | 1.00000 | 0.00000 | 0.00000 |
| MeanAdapter | 2 | 0.97922 | 0.12235 | 0.18540 |
| MeanAdapter | 3 | 0.90142 | 0.23925 | 0.41624 |
| MeanAdapter | 4 | 0.80530 | 0.47961 | 0.57635 |
| MeanAdapter | 5 | 0.83445 | 0.55692 | 0.70806 |
| SameDomainSiblingProbeControl | 0 | 1.00000 | 0.00000 | 0.00000 |
| SameDomainSiblingProbeControl | 1 | 1.00000 | 0.00000 | 0.00000 |
| SameDomainSiblingProbeControl | 2 | 0.98372 | 0.10243 | 0.16733 |
| SameDomainSiblingProbeControl | 3 | 0.93305 | 0.19799 | 0.34959 |
| SameDomainSiblingProbeControl | 4 | 0.88957 | 0.37531 | 0.45298 |
| SameDomainSiblingProbeControl | 5 | 0.90364 | 0.35064 | 0.45703 |
| ClosedFormProbeRidge | 0 | 1.00000 | 0.00000 | 0.00000 |
| ClosedFormProbeRidge | 1 | 1.00000 | 0.00000 | 0.00000 |
| ClosedFormProbeRidge | 2 | 0.98311 | 0.10220 | 0.17079 |
| ClosedFormProbeRidge | 3 | 0.93297 | 0.19779 | 0.34903 |
| ClosedFormProbeRidge | 4 | 0.88974 | 0.37339 | 0.44926 |
| ClosedFormProbeRidge | 5 | 0.91437 | 0.31889 | 0.41471 |
| ProbeKLRefined | 0 | 1.00000 | 0.00000 | 0.00000 |
| ProbeKLRefined | 1 | 1.00000 | 0.00000 | 0.00000 |
| ProbeKLRefined | 2 | 0.98313 | 0.10202 | 0.17063 |
| ProbeKLRefined | 3 | 0.93312 | 0.19764 | 0.34871 |
| ProbeKLRefined | 4 | 0.89019 | 0.37242 | 0.44821 |
| ProbeKLRefined | 5 | 0.91685 | 0.31861 | 0.41468 |
| CrossDomainProbeControl | 0 | 1.00000 | 0.00000 | 0.00000 |
| CrossDomainProbeControl | 1 | 1.00000 | 0.00000 | 0.00000 |
| CrossDomainProbeControl | 2 | 0.97191 | 0.15091 | 0.21974 |
| CrossDomainProbeControl | 3 | 0.85424 | 0.29457 | 0.51395 |
| CrossDomainProbeControl | 4 | 0.71189 | 0.58364 | 0.70608 |
| CrossDomainProbeControl | 5 | 0.76890 | 0.73370 | 0.99732 |
| pythia-70m Hard | 0 | 1.00000 | 0.00000 | 0.00000 |
| pythia-70m Hard | 1 | 1.00000 | 0.00000 | 0.00000 |
| pythia-70m Hard | 2 | 1.00000 | 0.00000 | 0.00000 |
| pythia-70m Hard | 3 | 0.73145 | 0.30756 | 0.99677 |
| pythia-70m Hard | 4 | 0.64783 | 0.66527 | 1.11196 |
| pythia-70m Hard | 5 | 0.97575 | 0.33073 | 0.30520 |
| pythia-70m Soft | 0 | 1.00000 | 0.00000 | 0.00000 |
| pythia-70m Soft | 1 | 1.00000 | 0.00000 | 0.00000 |
| pythia-70m Soft | 2 | 1.00000 | 0.00000 | 0.00000 |
| pythia-70m Soft | 3 | 0.99569 | 0.02533 | 0.08048 |
| pythia-70m Soft | 4 | 0.98862 | 0.07653 | 0.12434 |
| pythia-70m Soft | 5 | 0.99932 | 0.04498 | 0.04026 |
| SmolLM2-135M Hard | 0 | 1.00000 | 0.00000 | 0.00000 |
| SmolLM2-135M Hard | 1 | 1.00000 | 0.00000 | 0.00000 |
| SmolLM2-135M Hard | 2 | 1.00000 | 0.00000 | 0.00000 |
| SmolLM2-135M Hard | 3 | 1.00000 | 0.00000 | 0.00000 |
| SmolLM2-135M Hard | 4 | 1.00000 | 0.00000 | 0.00000 |
| SmolLM2-135M Hard | 5 | 1.00000 | 0.00000 | 0.00000 |
| SmolLM2-135M Hard | 6 | 1.00000 | 0.00000 | 0.00000 |
| SmolLM2-135M Hard | 7 | 1.00000 | 0.00000 | 0.00000 |
| SmolLM2-135M Hard | 8 | 1.00000 | 0.00000 | 0.00000 |
| SmolLM2-135M Hard | 9 | 1.00000 | 0.00000 | 0.00000 |
| SmolLM2-135M Hard | 10 | 1.00000 | 0.00000 | 0.00000 |
| SmolLM2-135M Hard | 11 | 1.00000 | 0.00000 | 0.00000 |
| SmolLM2-135M Hard | 12 | 1.00000 | 0.00000 | 0.00000 |
| SmolLM2-135M Hard | 13 | 1.00000 | 0.00000 | 0.00000 |
| SmolLM2-135M Hard | 14 | 1.00000 | 0.00000 | 0.00000 |
| SmolLM2-135M Hard | 15 | 1.00000 | 0.00000 | 0.00000 |
| SmolLM2-135M Hard | 16 | 1.00000 | 0.00000 | 0.00000 |
| SmolLM2-135M Hard | 17 | 1.00000 | 0.00000 | 0.00000 |
| SmolLM2-135M Hard | 18 | 1.00000 | 0.00000 | 0.00000 |
| SmolLM2-135M Hard | 19 | 1.00000 | 0.00000 | 0.00000 |
| SmolLM2-135M Hard | 20 | 1.00000 | 0.00000 | 0.00000 |
| SmolLM2-135M Hard | 21 | 1.00000 | 0.00000 | 0.00000 |
| SmolLM2-135M Hard | 22 | 0.97346 | 0.01016 | 0.20426 |
| SmolLM2-135M Hard | 23 | 0.93895 | 0.01890 | 0.31272 |
| SmolLM2-135M Hard | 24 | 0.92635 | 0.02588 | 0.34460 |
| SmolLM2-135M Hard | 25 | 0.92309 | 0.02940 | 0.34843 |
| SmolLM2-135M Hard | 26 | 0.91731 | 0.03257 | 0.36131 |
| SmolLM2-135M Hard | 27 | 0.92140 | 0.03690 | 0.34655 |
| SmolLM2-135M Hard | 28 | 0.92462 | 0.18584 | 0.34285 |
| SmolLM2-135M Hard | 29 | 0.86474 | 0.52402 | 0.51055 |
| SmolLM2-135M Soft | 0 | 1.00000 | 0.00000 | 0.00000 |
| SmolLM2-135M Soft | 1 | 1.00000 | 0.00000 | 0.00000 |
| SmolLM2-135M Soft | 2 | 1.00000 | 0.00000 | 0.00000 |
| SmolLM2-135M Soft | 3 | 1.00000 | 0.00000 | 0.00000 |
| SmolLM2-135M Soft | 4 | 1.00000 | 0.00000 | 0.00000 |
| SmolLM2-135M Soft | 5 | 0.99930 | 0.01116 | 0.03100 |
| SmolLM2-135M Soft | 6 | 0.99922 | 0.01289 | 0.03247 |
| SmolLM2-135M Soft | 7 | 0.99929 | 0.01374 | 0.03066 |
| SmolLM2-135M Soft | 8 | 0.99939 | 0.01663 | 0.02829 |
| SmolLM2-135M Soft | 9 | 0.99944 | 0.03086 | 0.02714 |
| SmolLM2-135M Soft | 10 | 0.99950 | 0.03565 | 0.02650 |
| SmolLM2-135M Soft | 11 | 0.99951 | 0.00068 | 0.02633 |
| SmolLM2-135M Soft | 12 | 0.99950 | 0.00068 | 0.02627 |
| SmolLM2-135M Soft | 13 | 0.99956 | 0.00070 | 0.02506 |
| SmolLM2-135M Soft | 14 | 0.99960 | 0.00071 | 0.02384 |
| SmolLM2-135M Soft | 15 | 0.99962 | 0.00072 | 0.02306 |
| SmolLM2-135M Soft | 16 | 0.99965 | 0.00074 | 0.02245 |
| SmolLM2-135M Soft | 17 | 0.99963 | 0.00075 | 0.02289 |
| SmolLM2-135M Soft | 18 | 0.99965 | 0.00076 | 0.02228 |
| SmolLM2-135M Soft | 19 | 0.99969 | 0.00080 | 0.02106 |
| SmolLM2-135M Soft | 20 | 0.99971 | 0.00084 | 0.02021 |
| SmolLM2-135M Soft | 21 | 0.99973 | 0.00092 | 0.01951 |
| SmolLM2-135M Soft | 22 | 0.99973 | 0.00102 | 0.01954 |
| SmolLM2-135M Soft | 23 | 0.99971 | 0.00118 | 0.02002 |
| SmolLM2-135M Soft | 24 | 0.99977 | 0.00128 | 0.01775 |
| SmolLM2-135M Soft | 25 | 0.99979 | 0.00140 | 0.01725 |
| SmolLM2-135M Soft | 26 | 0.99977 | 0.00156 | 0.01795 |
| SmolLM2-135M Soft | 27 | 0.99977 | 0.00186 | 0.01800 |
| SmolLM2-135M Soft | 28 | 0.99978 | 0.00906 | 0.01754 |
| SmolLM2-135M Soft | 29 | 0.99966 | 0.02682 | 0.02191 |

## Reproduction

Run `python -B -m tooling.prescale_readiness.consistent_fidelity_benchmark` from the repository root with four CPU threads and MPS available. The [summary](consistent_fidelity_summary.json) records model file digests, teacher seeds, selection scores, coefficients, per-subject results and per-edit outcomes.

- `EleutherAI/pythia-70m@a39f36b100fe8a5377810d56c3f4789b9c53ac42`
- `HuggingFaceTB/SmolLM2-135M@93efa2f097d58c2a74874c7e644dbc9b0cee75a2`
