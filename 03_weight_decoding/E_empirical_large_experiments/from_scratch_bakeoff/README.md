# Weight decoding from a common image panel

This comparison measures behavioral adaptations of seven parameter generators.
It does not reproduce the original systems. Every generated classifier starts
without a pretrained base. Independent task units are ten-class sets with a
fixed random slot order. Individual classes recur across tasks.

## Frozen design

Use only the pinned CIFAR-100 training parquet in [the split specification](design.py).
Average nonoverlapping two by two RGB blocks and divide by 255. Reserve 256
unlabeled probes and 50 validation images per seen class before teacher fitting.
Each teacher uses the remaining rows of its own classes, a batch of 128, a seeded
shuffle each epoch, and 15 epochs of AdamW at 0.002. Save only weights and
temperature-two probe log probabilities. Replicate all evaluation teachers and
the first 32 training tasks for the weight-loss comparison.

Compare the seven [decoder architectures](../../weight-decoding/src/weight_decoding/from_scratch_heads.py)
at four million parameters, within five percent. Train on the first 32 tasks
crossed with three topologies. In each of 1,200 steps choose one seen topology
uniformly and sample eight tasks uniformly with replacement. Use identical
batches and initialization seeds for both learning rates and matched recurrent
arms. Use seed 20261215, AdamW with default weight decay, and cosine decay from
0.0003 or 0.001 to zero. Minimize four times the teacher to student KL at
temperature two, averaged over tasks and probes. The weight regression arm
alternates paired training seeds and minimizes mean squared parameter error.
Compare checkpoints every 200 steps on the mean unscaled temperature-one KL
of the 24 validation teachers on their reserved images. Break ties by lower
initial rate, earlier step, then listed arm order.

Use zero weights as the origin control. Feed the validation winner either the
mean log probabilities over the 96 training subjects or the next task's probes
in a cyclic shift within each eight-task stratum and topology. Keep the true
assignment for the exact assignment test. Evaluate its full matrix of costs
using a shared task permutation across topologies. The primary difference is
live handoff minus state only on eight unseen tasks, averaging over topologies
first. Report the two-sided sign-flip test with ties included and 1,000 seeded
percentile bootstrap samples. Report accuracy, KL, agreement and agreement on
teacher disagreements. Show both residual strata separately.

## Capacity and data

Reuse the selected operator-basis learning rate for all 28 cells, with the
nested prefixes, seeds and ordering in the split manifest. Use the final
step of 1,000, batch size eight, FP32 weights and arithmetic. The additional
64 million parameter, 96 subject sensitivity run rounds the basis bank to FP16
between updates and computes in FP32. Keep optimizer moments in memory.
Record the parameter digest and persist compact emitted students conditioned
only on training probes. Restart an interrupted condition from its seed.

Seal all choices, students and digests before opening any official test
images. Score only the 20 interior cells on the first unseen panel. Use
[the preregistered nonnegative fit](inference.py) on nominal decimal capacities
and subject counts. Commit the law and its eight predictions with a SHA-256
digest before scoring the frontier or any other comparison. Report frontier
RMSE and MAE separately on the original and fresh unseen panels, and report
all 28 cells on the fresh panel. The sensitivity run stays outside this fit.

Record exact parameter counts and binary MiB. Host-staged layer-sharded
streaming has no measured overlap claim. Process RSS and Metal counters may
overlap. These are empirical comparisons with no theorem implied.
