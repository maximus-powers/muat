# Whole-model development results

**Development measurements frozen. Certification failed. Confirmation closed.**

## Width 1,536 before mixing

**None of the four projected teachers passed the required PPL below 25.**
All four source checkpoints passed on the same 128 WikiText-2 suffixes.
Each source used its own tokenizer. The projected checkpoints used the
same 13,854 scored tokens as the original development panel.

| Fit checkpoint | Width | Layers | Native PPL | Energy retained | Projected PPL (Transformers) | Projected PPL (vLLM) |
| --- | --- | --- | --- | --- | --- | --- |
| HuggingFaceTB/SmolLM-1.7B | 2048 | 24 | 18.91 | 97.82% | 39,247.84 | 39,281.37 |
| tiiuae/Falcon3-1B-Base | 2048 | 18 | 16.68 | 97.15% | 48,799.74 | 48,963.83 |
| Qwen/Qwen2.5-3B | 2048 | 36 | 15.58 | 97.80% | 2,814.23 | 2,813.73 |
| microsoft/Phi-3.5-mini-instruct | 3072 | 32 | 12.05 | 97.74% | 42,441.14 | 42,786.35 |

Energy measures the fraction of squared length retained on normalized
calibration activations. It did not predict whether the projected model
could continue prose. Even Qwen, which shared the evaluation tokenizer,
lost fluency. The projection also changed the attention layout and rotary
frequencies. These results do not isolate the cause of the loss.

### Independent blank

The 16-layer random control has 1,429,882,368 parameters. It scored
**207,356.39 PPL**, stopped naturally on 0/128 prompts and recovered
0/32 induction tokens across eight offsets. It answered 6/74 primary items.

| MMLU-Pro | BBH | Minerva | GSM8K | IFEval | MATH-500 | HumanEval+ | MBPP+ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0/12 | 5/12 | 0/14 | 0/12 | 1/12 | 0/12 | 0/12 | 0/12 |

### What remains unmeasured

The teacher prerequisite stopped the naive average, static transport,
four-sweep compiler, code, math, mean and two blind transfers before
mixing. There are no sweep residuals, specialization scores, similarity
peaks, deletion shares or certificates for those candidates. The
experiment cannot establish whether transport or the compiler works.

The two Validation fingerprints share one component outside Fit. The
math input is a reasoning proxy. Both recurrent fingerprints are held
out. All eight masks assigned zero weight to excluded addresses. This
checks routing only. The four teacher checkpoints do not cover the
20 operator lineages. GSM8K admits no retrieved donor and MBPP+ admits
one lineage. Confirmation remains closed.

## Earlier width-64 and width-1,024 cohorts

The full-probe 16-layer circuit answered 5/74 primary items.
Its perplexity was 151,163.49, compared with
154,272.23 for the width-matched blank.
Across 24 new prints, 0 of 3072 continuations stopped naturally
and 0 of 768 induction trials recovered the next token.
These panels give no evidence of fluent whole-model synthesis.

All correct answers across the new prints came from BBH (94)
and IFEval (33). Neither the uniformity of the other scores nor
the small differences on these two tasks support a claim of transfer.
Development questions recur across prints, so the pooled counts are
descriptive. The two Mamba fingerprints yielded 6/74 and 4/74.
The constant mean scored 7/74 and the matched blank scored
5/74.

## Scaling on the open panel

Each slope fits log prose perplexity to log axis value by ordinary least
squares. Every series includes the same full-probe, 16-layer, 115,060-Fit
anchor. Single-seed coefficients describe these points only. No exponent
is extrapolated.

The five probe budgets span only 14.94 perplexity points.
For 13 closed-loop prints, the four recorded sweeps had identical
layer second moments and EOS norms within each print. The extra
passes provide no evidence of further improvement. The 80-layer
print reached 177,851.62 perplexity. At depth 96 it was
160,992.96. Output variance grew from
5.18 at depth 16 to 915.79 at depth 96.
The larger Fit cohorts did not consistently reduce perplexity.

| Axis | Points | Slope | R squared |
| --- | --- | --- | --- |
| corpus | 4 | -0.0051071 | 0.61810 |
| depth | 6 | 0.0614666 | 0.42799 |
| probes | 5 | 0.0000098 | 0.59923 |

## Fingerprint contrasts

The code total pools HumanEval+ and auxiliary MBPP+. Math pools
MATH-500 and Minerva. A flip requires both strict directional wins.
The recorded outcome is no flip.

| Target | Code | Math |
| --- | --- | --- |
| code | 0/24 | 0/26 |
| math | 0/24 | 0/26 |
| mean | 0/24 | 0/26 |
| pareto | 0/24 | 0/26 |

## Audits and residuals

The primary column pools MMLU-Pro, BBH, Minerva, IFEval, MATH-500 and
HumanEval+. CUDA peak covers the streaming print, including resident
tensors. Variance averages the last residual across coordinates after
taking sample variance across 128 token positions, before bfloat16 export.
Similarity compares exported weights with four projected Fit teachers.
Each column gives the largest observed score. The strict threshold also
applies to normalization gains. An above-threshold gain is a gate failure
and does not by itself identify a copied trunk. Of the 24 new prints,
5 passed all three projected similarity thresholds.

| Print | Primary | Variance at output | CUDA peak (MiB) | Raw | Aligned | Gauge | All below 0.9999 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| matched-blank | 5/74 | 63.8422 | - | 0.999860857 | 0.999950827 | 0.998500257 | no |
| neural-code | 5/74 | 5.26974 | - | 0.999802885 | 0.999912723 | 0.998275435 | no |
| neural-math | 5/74 | 4.75024 | - | 0.999795288 | 0.999911200 | 0.998341012 | no |
| neural-pareto | 5/74 | 5.1803 | - | 0.999797158 | 0.999905722 | 0.998443323 | no |
| neural-mean | 7/74 | 38.6026 | - | 0.999540794 | 0.999716537 | 0.998143621 | yes |
| blind-1.4b | 6/74 | 17.738 | - | 0.999828458 | 0.999945968 | 0.998487476 | no |
| blind-2.8b | 4/74 | 0.00393837 | - | 0.999829269 | 0.999940600 | 0.998343335 | no |
| closed | 5/74 | 5.17782 | 519.1 | 0.999797158 | 0.999905499 | 0.998371053 | no |
| probe-256 | 5/74 | 5.18372 | 477.0 | 0.999797158 | 0.999905499 | 0.998371053 | no |
| probe-4096 | 5/74 | 5.17864 | 477.3 | 0.999797158 | 0.999905499 | 0.998371053 | no |
| probe-65536 | 5/74 | 5.17808 | 507.4 | 0.999797158 | 0.999905499 | 0.998371053 | no |
| probe-262144 | 5/74 | 5.178 | 517.7 | 0.999797158 | 0.999905499 | 0.998371053 | no |
| depth-32 | 6/74 | 20.3184 | 578.5 | 0.999763152 | 0.999893520 | 0.998306968 | yes |
| depth-48 | 6/74 | 63.2558 | 637.8 | 0.999797158 | 0.999905499 | 0.998411001 | no |
| depth-64 | 6/74 | 614.259 | 697.1 | 0.999831650 | 0.999957388 | 0.998633888 | no |
| depth-80 | 6/74 | 667.855 | 756.4 | 0.999831650 | 0.999957388 | 0.998537143 | no |
| depth-96 | 5/74 | 915.794 | 815.8 | 0.999831650 | 0.999957388 | 0.998633888 | no |
| fit-24 | 5/74 | 3.83818e-05 | 519.1 | 0.999887147 | 0.999991575 | 0.998822857 | no |
| fit-1000 | 7/74 | 0.171259 | 519.1 | 0.999780142 | 0.999923801 | 0.998584011 | no |
| fit-10000 | 6/74 | 0.291967 | 519.1 | 0.999782668 | 0.999902438 | 0.998094170 | no |
| open-loop | 5/74 | 5.11728 | 445.4 | 0.999797158 | 0.999905499 | 0.998371053 | no |
| naive-average | 5/74 | 0.0070234 | - | 0.996921460 | 0.996320337 | 0.989555278 | yes |
| ghn3 | 3/74 | 2.62355e-07 | - | 0.998046617 | 0.998417496 | 0.994635797 | yes |
| pdiff | 5/74 | 0.00137391 | - | 0.994390183 | 0.994995307 | 0.989030216 | yes |

The full-probe print used 20 operator lineages. Their direct
block-deletion shares ranged from 3.574% to 18.156%.
The package rejected the retrieved prints because the projected teacher
inventory does not contain all operator ancestors. The three peaks for
those prints use the same package comparisons against the available
teachers only. Deletion shares measure changes to weights. They cannot
establish benchmark benefit. See [scoreboard.json](scoreboard.json)
for per-lineage values and [development.json.gz](development.json.gz)
for the corresponding deletion hashes.

The initial screen used a synthetic target label for the non-Mamba
prints. Repeating the package audit with the actual Atlas component
of the code and math fingerprints rejected all 17 affected prints,
including the neural contrasts. This component occurs among the
projected teachers and in every retrieved operator bank. No synthetic
label establishes target independence. The two blind Mamba components
were absent from both sets.

## Upstream tasks

Entries are correct items over scored items. A dash indicates an unscored
cell. Retrieval arms exclude GSM8K. Code scores require both
the base and additional tests. Each contrast uses the same task IDs.
The first 24 rows use width 64. The final 20 rows are the original
width-1024 controls. The blind and Mamba rows score the printed Transformers.
GHN-3 and P-Diff are language-model adaptations of upstream modules.

| Print | MMLU-Pro | BBH | Minerva | GSM8K | IFEval | MATH-500 | HumanEval+ | MBPP+ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| matched-blank | 0/12 | 3/12 | 0/14 | 0/12 | 2/12 | 0/12 | 0/12 | 0/12 |
| neural-code | 0/12 | 4/12 | 0/14 | 0/12 | 1/12 | 0/12 | 0/12 | 0/12 |
| neural-math | 0/12 | 4/12 | 0/14 | 0/12 | 1/12 | 0/12 | 0/12 | 0/12 |
| neural-pareto | 0/12 | 4/12 | 0/14 | 0/12 | 1/12 | 0/12 | 0/12 | 0/12 |
| neural-mean | 0/12 | 6/12 | 0/14 | 0/12 | 1/12 | 0/12 | 0/12 | 0/12 |
| blind-1.4b | 0/12 | 4/12 | 0/14 | 0/12 | 2/12 | 0/12 | 0/12 | 0/12 |
| blind-2.8b | 0/12 | 3/12 | 0/14 | 0/12 | 1/12 | 0/12 | 0/12 | 0/12 |
| closed | 0/12 | 4/12 | 0/14 | - | 1/12 | 0/12 | 0/12 | 0/12 |
| probe-256 | 0/12 | 4/12 | 0/14 | - | 1/12 | 0/12 | 0/12 | 0/12 |
| probe-4096 | 0/12 | 4/12 | 0/14 | - | 1/12 | 0/12 | 0/12 | 0/12 |
| probe-65536 | 0/12 | 4/12 | 0/14 | - | 1/12 | 0/12 | 0/12 | 0/12 |
| probe-262144 | 0/12 | 4/12 | 0/14 | - | 1/12 | 0/12 | 0/12 | 0/12 |
| depth-32 | 0/12 | 4/12 | 0/14 | - | 2/12 | 0/12 | 0/12 | 0/12 |
| depth-48 | 0/12 | 4/12 | 0/14 | - | 2/12 | 0/12 | 0/12 | 0/12 |
| depth-64 | 0/12 | 4/12 | 0/14 | - | 2/12 | 0/12 | 0/12 | 0/12 |
| depth-80 | 0/12 | 4/12 | 0/14 | - | 2/12 | 0/12 | 0/12 | 0/12 |
| depth-96 | 0/12 | 4/12 | 0/14 | - | 1/12 | 0/12 | 0/12 | 0/12 |
| fit-24 | 0/12 | 4/12 | 0/14 | - | 1/12 | 0/12 | 0/12 | 0/12 |
| fit-1000 | 0/12 | 5/12 | 0/14 | - | 2/12 | 0/12 | 0/12 | 0/12 |
| fit-10000 | 0/12 | 4/12 | 0/14 | - | 2/12 | 0/12 | 0/12 | 0/12 |
| open-loop | 0/12 | 4/12 | 0/14 | - | 1/12 | 0/12 | 0/12 | 0/12 |
| naive-average | 0/12 | 3/12 | 0/14 | 0/12 | 2/12 | 0/12 | 0/12 | 0/12 |
| ghn3 | 0/12 | 2/12 | 0/14 | 0/12 | 1/12 | 0/12 | 0/12 | 0/12 |
| pdiff | 0/12 | 4/12 | 0/14 | 0/12 | 1/12 | 0/12 | 0/12 | 0/12 |
| dense-16 | 0/12 | 4/12 | 0/14 | 0/12 | 2/12 | 0/12 | 0/12 | 0/12 |
| dense-24 | - | 2/12 | - | - | - | - | - | - |
| dense-32 | - | 4/12 | - | - | - | - | - | - |
| dense-48 | - | 5/12 | - | - | - | - | - | - |
| dense-64 | - | 3/12 | - | - | - | - | - | - |
| dense-80 | - | 3/12 | - | - | - | - | - | - |
| dense-96 | - | 3/12 | - | - | - | - | - | - |
| circuit-16 | 0/12 | 4/12 | 0/14 | 0/12 | 2/12 | 0/12 | 0/12 | 0/12 |
| circuit-24 | - | 2/12 | - | - | - | - | - | - |
| circuit-32 | - | 4/12 | - | - | - | - | - | - |
| circuit-48 | - | 5/12 | - | - | - | - | - | - |
| circuit-64 | - | 3/12 | - | - | - | - | - | - |
| circuit-80 | - | 3/12 | - | - | - | - | - | - |
| circuit-96 | - | 3/12 | - | - | - | - | - | - |
| mamba-1.4b | 0/12 | 4/12 | 0/14 | 0/12 | 1/12 | 0/12 | 0/12 | 0/12 |
| mamba-2.8b | 0/12 | 3/12 | 0/14 | 0/12 | 2/12 | 0/12 | 0/12 | 0/12 |
| condition-code | 0/12 | 4/12 | 0/14 | 0/12 | 2/12 | 0/12 | 0/12 | 0/12 |
| condition-math | 0/12 | 4/12 | 0/14 | 0/12 | 0/12 | 0/12 | 0/12 | 0/12 |
| condition-pareto | 0/12 | 4/12 | 0/14 | 0/12 | 2/12 | 0/12 | 0/12 | 0/12 |
| condition-mean | 0/12 | 4/12 | 0/14 | 0/12 | 2/12 | 0/12 | 0/12 | 0/12 |

## Generation

Each retention record uses 128 passages and 13,854 suffix tokens.
Repetition is the mean fraction of repeated token four-grams.
Recall counts successful next-token retrievals at eight offsets.
See [scoreboard.json](scoreboard.json) for unrounded values and
offset-specific results.

| Print | Parameters | Prose PPL | Natural stops | Repetition | Recall |
| --- | --- | --- | --- | --- | --- |
| matched-blank | 23,481,408 | 154,272.227 | 0/128 | 0.998035 | 0/32 |
| neural-code | 23,481,408 | 151,499.501 | 0/128 | 0.997099 | 0/32 |
| neural-math | 23,481,408 | 151,126.885 | 0/128 | 0.994505 | 0/32 |
| neural-pareto | 23,481,408 | 151,282.181 | 0/128 | 0.998035 | 0/32 |
| neural-mean | 23,481,408 | 459,207.677 | 0/128 | 0.998035 | 0/32 |
| blind-1.4b | 23,481,408 | 452,384.696 | 0/128 | 0.998035 | 0/32 |
| blind-2.8b | 23,481,408 | 169,722.150 | 0/128 | 0.998035 | 0/32 |
| closed | 23,481,408 | 151,163.488 | 0/128 | 0.998035 | 0/32 |
| probe-256 | 23,481,408 | 151,150.158 | 0/128 | 0.998035 | 0/32 |
| probe-4096 | 23,481,408 | 151,164.234 | 0/128 | 0.998035 | 0/32 |
| probe-65536 | 23,481,408 | 151,164.514 | 0/128 | 0.998035 | 0/32 |
| probe-262144 | 23,481,408 | 151,165.102 | 0/128 | 0.998035 | 0/32 |
| depth-32 | 27,498,560 | 151,283.519 | 0/128 | 0.979955 | 0/32 |
| depth-48 | 31,515,712 | 153,308.650 | 0/128 | 0.988366 | 0/32 |
| depth-64 | 35,532,864 | 155,422.880 | 0/128 | 0.995856 | 0/32 |
| depth-80 | 39,550,016 | 177,851.621 | 0/128 | 0.998020 | 0/32 |
| depth-96 | 43,567,168 | 160,992.962 | 0/128 | 0.997652 | 0/32 |
| fit-24 | 23,481,408 | 157,480.413 | 0/128 | 0.998035 | 0/32 |
| fit-1000 | 23,481,408 | 159,501.389 | 0/128 | 0.998035 | 0/32 |
| fit-10000 | 23,481,408 | 154,496.324 | 0/128 | 0.998035 | 0/32 |
| open-loop | 23,481,408 | 151,173.364 | 0/128 | 0.998035 | 0/32 |
| naive-average | 20,318,272 | 199,244.042 | 0/128 | 0.983270 | 0/32 |
| ghn3 | 20,318,272 | 160,968.836 | 0/128 | 0.969579 | 0/32 |
| pdiff | 20,318,272 | 34,353,993.433 | 0/128 | 0.998035 | 0/32 |
| dense-16 | 504,423,424 | 199,733.142 | 0/128 | 0.998035 | 0/32 |
| dense-24 | 600,921,088 | 225,570.811 | 0/128 | 0.998035 | 0/32 |
| dense-32 | 697,418,752 | 189,869.669 | 0/128 | 0.998035 | 0/32 |
| dense-48 | 890,414,080 | 167,999.749 | 0/128 | 0.998035 | 0/32 |
| dense-64 | 1,083,409,408 | 192,417.382 | 0/128 | 0.998035 | 0/32 |
| dense-80 | 1,276,404,736 | 172,031.367 | 0/128 | 0.998035 | 0/32 |
| dense-96 | 1,469,400,064 | 218,485.799 | 0/128 | 0.998035 | 0/32 |
| circuit-16 | 510,772,224 | 199,762.415 | 0/128 | 0.998035 | 0/32 |
| circuit-24 | 610,444,288 | 225,667.527 | 0/128 | 0.998035 | 0/32 |
| circuit-32 | 710,116,352 | 189,971.659 | 0/128 | 0.998035 | 0/32 |
| circuit-48 | 909,460,480 | 167,954.285 | 0/128 | 0.998035 | 0/32 |
| circuit-64 | 1,108,804,608 | 192,319.853 | 0/128 | 0.998035 | 0/32 |
| circuit-80 | 1,308,148,736 | 171,948.346 | 0/128 | 0.998035 | 0/32 |
| circuit-96 | 1,507,492,864 | 218,669.031 | 0/128 | 0.998035 | 0/32 |
| mamba-1.4b | 510,772,224 | 499,350.093 | 0/128 | 0.998035 | 0/32 |
| mamba-2.8b | 510,772,224 | 19,680,901.274 | 0/128 | 0.998035 | 0/32 |
| condition-code | 510,772,224 | 231,826.363 | 0/128 | 0.998035 | 0/32 |
| condition-math | 510,772,224 | 208,322.964 | 0/128 | 0.998035 | 0/32 |
| condition-pareto | 510,772,224 | 216,577.621 | 0/128 | 0.998035 | 0/32 |
| condition-mean | 510,772,224 | 359,709.049 | 0/128 | 0.998035 | 0/32 |

## Original recurrent controls

Entropy is in nats. Both models see the same 128 prompt strings through
their own tokenizers. The printed weights were measured before conversion.

| Target size | Mean target entropy | Mean print entropy | Mean absolute error |
| --- | --- | --- | --- |
| 1.4b | 4.581640 | 10.622245 | 6.040604 |
| 2.8b | 1.628580 | 5.411613 | 3.783033 |

## Original lexical diagnostic

One fixed dense print supplies all embedding and output rows. The
accumulator holds 8,396,800 bytes of sufficient statistics.

| Draws | Distinct IDs | Participation ratio | Peak RSS in KiB |
| --- | --- | --- | --- |
| 256 | 256 | 4.02755 | 4,604,260 |
| 4,096 | 4,052 | 3.94675 | 4,642,980 |
| 65,536 | 53,292 | 3.91338 | 4,642,980 |
| 262,144 | 124,956 | 3.91300 | 4,642,980 |
| 1,048,576 | 151,935 | 3.91168 | 4,642,980 |

## Coverage

The maximum observed process overlap was 8 for the new GPU work
and 10 for the original controls.
Counts are based on the logged process start and finish times.
Checkpoint digests and per-suite eligible lineage counts are in the
machine-readable scoreboard.
