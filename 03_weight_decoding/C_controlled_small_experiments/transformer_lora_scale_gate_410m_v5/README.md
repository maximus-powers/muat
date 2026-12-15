# Pythia-410M compositional LoRA scale gate

On four held-out pairs, locked Top4Refined lowered mean answer loss from
1.723252 to 1.607325 nats per byte. Both it and locked Linear scored
**5/256 exact**, all on S0+S4. The validation-selected Top4Refined pipeline
had the lowest mean loss (1.389223) but scored only **2/256 exact**.
Lower probe KL and lower answer loss did not translate into more exact hits.

Study 0.6.0 is a paired exploratory lineage scaling comparison. Both teacher
and receiver grow from Pythia-70M to Pythia-410M. These four pairs cannot
isolate a receiver-size effect or establish a general scaling result.

## Held-out answers

The a/b seed replicates share the same 32 answer examples per pair. Each arm
therefore has 128 distinct answer prompts and 256 seed-prompt evaluations.
Exact means all teacher-forced answer-token argmaxes are correct, with no EOS
requirement. Answer bytes include the leading space. Each replicate pools
token NLL over both skills and divides by their total answer bytes. We average
a and b within each pair, then give the four pairs equal weight.

Only the **Locked 70M-Ref Linear** versus **Locked 70M-Ref Top4Refined**
comparison holds the ridge penalty fixed at $\lambda = 10$ for refinement.
**Selected Linear** ($\lambda = 1$) versus **Selected Top4Refined**
($\lambda = 100$) compares two validation-selected pipelines. The difference
includes a change in regularization.

The first 13 rows are Base and the 12 mixtures. The last two are separate
references. Own, Mean and Shuffled denote OwnProbe, MeanProbe and ShuffledProbe. Pair columns show exact hits for a/b, each out of 32. Probe KL
uses the assigned signal in the [emissions](results/emissions_5b_manifest.json).
Base uses each pair's own teacher. Mean uses the training mean. Shuffled
uses the next pair at the same seed, so its mean KL matches Own by permutation.
These control KLs measure different targets from the own-teacher KLs in the
validation table. The direct teacher's self-KL is zero by definition. The
frozen runner recorded no held-out prefix KL. All [answer scores](results/results_5b.json)
use the recipient's prompts.

| Arm | Probe KL | Nats/byte | Token accuracy | Exact | S0+S4 | S1+S5 | S2+S6 | S3+S7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 3.544795 | 1.965126 | 27.851% | 0/256 | 0/0 | 0/0 | 0/0 | 0/0 |
| Own Locked Linear | 1.348582 | 1.723252 | 44.896% | 5/256 | 2/3 | 0/0 | 0/0 | 0/0 |
| Own Locked Top4Refined | 0.938551 | 1.607325 | 45.605% | 5/256 | 1/4 | 0/0 | 0/0 | 0/0 |
| Own Selected Linear | 1.361543 | 1.754551 | 44.924% | 5/256 | 2/3 | 0/0 | 0/0 | 0/0 |
| Own Selected Top4Refined | 0.947036 | 1.389223 | 50.369% | 2/256 | 1/1 | 0/0 | 0/0 | 0/0 |
| Mean Locked Linear | 2.870644 | 2.092018 | 25.142% | 0/256 | 0/0 | 0/0 | 0/0 | 0/0 |
| Mean Locked Top4Refined | 2.666709 | 1.870823 | 29.567% | 0/256 | 0/0 | 0/0 | 0/0 | 0/0 |
| Mean Selected Linear | 2.916737 | 2.193568 | 24.473% | 0/256 | 0/0 | 0/0 | 0/0 | 0/0 |
| Mean Selected Top4Refined | 2.502829 | 1.873230 | 33.511% | 6/256 | 0/0 | 0/0 | 0/0 | 3/3 |
| Shuffled Locked Linear | 1.348582 | 2.844186 | 26.431% | 0/256 | 0/0 | 0/0 | 0/0 | 0/0 |
| Shuffled Locked Top4Refined | 0.938551 | 2.816368 | 29.557% | 1/256 | 0/0 | 0/0 | 0/0 | 0/1 |
| Shuffled Selected Linear | 1.361543 | 3.005728 | 24.580% | 0/256 | 0/0 | 0/0 | 0/0 | 0/0 |
| Shuffled Selected Top4Refined | 0.947036 | 2.542754 | 31.104% | 0/256 | 0/0 | 0/0 | 0/0 | 0/0 |
| ConditionalPrefix | Unavailable | 2.230790 | 32.963% | 0/256 | 0/0 | 0/0 | 0/0 | 0/0 |
| Direct teacher | 0.000000 | 1.565985 | 51.004% | 2/256 | 0/0 | 0/0 | 0/0 | 1/1 |

Seven of the eight validation hits by selected Own Top4Refined came from
S4+S6. Both held-out hits came from S0+S4. Selected Mean Top4Refined
scored six hits on S3+S7 alone, three per seed on shared prompts. A positive
count breaks the observed 0% exact accuracy on this panel only. Hits from
controls also show why a positive count alone cannot establish an advantage
from the pair's own probe.

## Byte-NLL gains

Each entry is **comparator minus Own Top4Refined** in nats per byte,
computed before rounding. Positive values favor refinement. Both comparisons
with Linear improved on S1+S5 and S2+S6 and worsened on S0+S4 and S3+S7.
S2+S6 contributed the largest gain in each comparison.

| Refined pipeline | Comparator | S0+S4 | S1+S5 | S2+S6 | S3+S7 | Mean |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Locked | Base | +0.400237 | +0.187436 | +0.557911 | +0.285618 | +0.357800 |
| Locked | Own Locked Linear | -0.057953 | +0.146395 | +0.657224 | -0.281958 | +0.115927 |
| Locked | Mean Locked Top4Refined | +0.253906 | -0.030407 | +1.036943 | -0.206452 | +0.263497 |
| Locked | Shuffled Locked Top4Refined | +2.264897 | +0.394134 | +2.399078 | -0.221940 | +1.209043 |
| Locked | ConditionalPrefix | +0.733466 | +0.405598 | +0.961857 | +0.392938 | +0.623464 |
| Locked | Direct teacher | +0.339970 | +0.046624 | -0.382493 | -0.169463 | -0.041341 |
| Selected | Base | +0.384964 | +0.198453 | +1.197352 | +0.522844 | +0.575903 |
| Selected | Own Selected Linear | -0.087739 | +0.238435 | +1.359277 | -0.048661 | +0.365328 |
| Selected | Mean Selected Top4Refined | +0.308934 | +0.007809 | +1.612442 | +0.006846 | +0.484008 |
| Selected | Shuffled Selected Top4Refined | +1.991375 | +0.519320 | +2.109142 | -0.005712 | +1.153531 |
| Selected | ConditionalPrefix | +0.718193 | +0.416615 | +1.601297 | +0.630164 | +0.841567 |
| Selected | Direct teacher | +0.324697 | +0.057641 | +0.256947 | +0.067762 | +0.176762 |

## Matched Pythia-70M comparison

The [3B-v4 compositional results](../transformer_lora_secant_kl_v4/results/compositional_v4_results.json)
at `334d282f` use the same fit and answer digests, seeds and shuffled donors.
We compare OwnProbe FiniteSecant at cap 1 and ridge penalty 10. The table
expresses both gains as Linear minus Top4Refined, reversing the original
70M report's subtraction order.

| Pair | 70M Linear | 70M refined | 70M gain | 410M Linear | 410M refined | 410M gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S0+S4 | 2.780902 | 2.536743 | +0.244160 | 1.339901 | 1.397854 | -0.057953 |
| S1+S5 | 4.347896 | 3.291404 | +1.056492 | 1.933532 | 1.787137 | +0.146395 |
| S2+S6 | 2.463802 | 2.593397 | -0.129595 | 2.519795 | 1.862571 | +0.657224 |
| S3+S7 | 2.210464 | 2.249189 | -0.038725 | 1.099782 | 1.381739 | -0.281958 |
| Mean | 2.950766 | 2.667683 | +0.283083 | 1.723252 | 1.607325 | +0.115927 |

Locked refined loss fell by 1.060358 nats per byte across sizes. The gain
over each size's own Linear fell by 0.167156. At 70M, Linear and refined
had probe KL 1.255798 and 0.909641, token accuracy 30.538% and 36.383%,
and zero exact hits for either arm. At 410M both arms reached five hits,
so the change in exact accuracy was shared by Linear and refinement.

## Development results

Development used 16 training teachers and four validation teachers.
Each validation pair contributes 32 examples. The table reports equal means
over the four pairs. Probe KL compares each prediction to the pair's own
teacher on 384 fixed positions. Lower KL and byte NLL are better.

| Arm | Probe KL | Nats per byte | Token accuracy | Exact answers |
| --- | ---: | ---: | ---: | ---: |
| Base | 3.5451 | 2.0075 | 21.09% | 0/128 |
| ConditionalPrefix | 2.8880 | 1.9452 | 37.98% | 0/128 |
| Locked Linear | 1.0524 | 1.4169 | 63.22% | 7/128 |
| Locked Top4Refined | 0.6415 | 1.7678 | 57.49% | 5/128 |
| Selected Linear | 1.0491 | 1.4817 | 60.62% | 7/128 |
| Selected Top4Refined | 0.5459 | 1.5574 | 60.88% | 8/128 |
| Direct validation teacher | 0 | 1.1265 | 63.12% | 1/128 |

Seven of the eight selected Top4Refined successes came from S4+S6.
Its lower probe KL coincided with higher byte NLL than selected Linear.
The direct teacher had the lowest byte NLL but only one exact answer.
The directly fitted pair-teacher reference (called `Oracle` in the receipts)
retains its historical upper-bound label in the frozen manifest. A 24-step
direct fit imposes no mathematical upper bound on exact accuracy, as the
1/128 direct versus 8/128 selected refined validation hits illustrate.
Direct-teacher answer scores played no role in selection. The validation teachers' probe distributions supplied the KL targets.

## Fixed design

The 405,334,016 frozen model parameters run in FP32. Each teacher trains
73,728 parameters in rank-eight updates to the Q and V slices and the MLP
output of block 23. The fitted update is twice the product BA. Development
reuses the compositional data order, seeds, optimizer and batch schedule
from the [70M reference](../transformer_lora_secant_kl_v4/). The first eight
S0+S2 validation examples check cached and full logits with and without that
pair's adapter. Both checks agree exactly on each device. Across devices the
largest adapted logit and log probability discrepancies were 0.00423 and
0.00742. The three operator matrices agreed exactly.

Base chooses six greedy continuations for each of 64 prompts. At each position
the largest log probability across Base and the 16 training teachers determines
each token's priority. The 32 highest priority tokens and the remaining mass
form 33 bins. The single-position comparison uses Base's top 32 alone plus
remaining mass. Proposition 1 uses RMS distance across grouped log probabilities,
zero approximation error and collision tolerance 1e-12. The targets are full
operator Frobenius distance and RMS distance between four validation loss profiles.

| Adapters | Target | 64 positions | 384 positions |
| --- | --- | ---: | ---: |
| 16 | Operator | 3.4536 | 3.0636 |
| 20 | Operator | 3.5364 | 3.0636 |
| 16 | Loss profile | 0.8168 | 0.6857 |
| 20 | Loss profile | 0.8168 | 0.7098 |

These are finite-panel lower bounds. Neither panel had a collision.

Both locked arms use ridge penalty 10. The selected penalties were 1 for
Linear and 100 for Top4Refined. Both refinements use zero norm penalty and
steps 0.125 and 0.03125. The search takes up to 16 proposals after the
linear start. It keeps the other coordinates fixed and charges their mass
against the unit cap. A refinement must improve supplied-signal KL over the
start. The winner must improve on Base, with zero preferred on ties.
The mean and shuffled controls supply their own targets for both decisions.
The [validation record](results/dev_5b_validation.json) separates these
objectives from scores against each pair's own teacher.

## Reproducibility and access

Use the repository root, domain, package source and tooling on PYTHONPATH.
The development entry point is `run_dev.py`. It requires the exclusive local
MPS lease. The private download directory is removed while holding the cache
lock. The 20 factor files occupy 5,906,880 bytes. Their SHA-256 digests and
the separate conditional prefix checkpoint digest are in the
[freeze](results/dev_5b_freeze_manifest.json). The eight test factors are separate
from those 20 development files. Validation byte NLL selected the prefix
checkpoint at step 32. Prefix predictions use the saved network on CPU and move its
output to MPS. Operator mixtures use FP32 on MPS, with a double precision
ridge solve on CPU.

Run `shasum -a 256 -c SHA256SUMS` here to check the public files. With the
private checkpoints present, `python -B -c 'import seal; seal.verify()'`
also validates dependencies, factors, the grid selection and safeguards.

The frozen runner wrote an exclusive [emission start](results/unseal_5b_emit_start.json)
before fitting the eight test teachers. Commit `984e787` records that start
and the emission manifest. Scoring checked those files against Git, restored
all operators and prefixes, and verified their digests before writing the
[score start](results/unseal_5b_score_start.json) and accessing answers.
The [receipt test](tests/test_scored_5b_receipts.txt) checks the public
chain, paired examples, counts and gains without rerunning either stage.
