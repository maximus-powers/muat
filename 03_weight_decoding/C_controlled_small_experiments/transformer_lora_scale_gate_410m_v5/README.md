# Pythia-410M compositional LoRA scale gate

Study 0.6.0 freezes a paired exploratory comparison within the Pythia lineage.
The teacher and receiver both grow from 70M to 410M. This design cannot isolate
the effect of receiver size. Stage 0 used 16 training teachers and four
validation teachers. The eight test teachers and their answer prompts remain closed.

## Development results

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
The direct fit is a feasibility reference and imposes no mathematical bound
on synthesis accuracy.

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
[freeze](results/dev_5b_freeze_manifest.json). Keep both local stores for
later stages. The prefix checkpoint was chosen at step 32 on validation
byte NLL. Prefix predictions use the saved network on CPU and move its
output to MPS. Operator mixtures use FP32 on MPS, with a double precision
ridge solve on CPU.

Run `shasum -a 256 -c SHA256SUMS` here to check the public files. With the
private checkpoints present, `python -B -c 'import seal; seal.verify()'`
also validates dependencies, factors, the grid selection and safeguards.

After explicit approval, `emit_and_score_frozen_5b.py --emit-only` must
record an exclusive start before fitting any test teacher. It restores
training factors and commits each prediction by digest, including the direct
pair teacher. Commit the emission start and manifest to Git before running
`--score-committed-emissions`. Scoring verifies all operator and prefix
digests before writing an exclusive score start and requesting any answers.
The direct pair teacher is an upper-bound reference only and cannot select
or revise an arm.

Exact accuracy requires every answer token to win under teacher forcing,
without an EOS test. Include the leading space, sum NLL and answer bytes
across both component skills within each replicate, then divide. Average
the two replicates before giving the four pairs equal weight. Report exact
counts and comparator minus refined byte NLL for each pair against Base,
the corresponding Linear, mean and shuffled controls, ConditionalPrefix
and the direct teacher. A positive difference favors refinement.
