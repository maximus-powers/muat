# Does following the subject help reconstruct its behavior?

Proposed protocol. No language model has been scored under this comparison.
The earlier four-choice Pythia study concerns label accuracy. Here the
question is whether a fingerprint identifies a particular subject among
others trained for the same task. A weak subject can still be copied.

## Smallest useful test

Start with binary next-token tables of depth three. Enumerate all 128 tables
and the eight possible generated words. For each observation protocol,
group tables with identical transcripts. Within a group count distinct
words, treating duplicate words as one. If the count is m, the best worst
total variation error over probability predictions is 1 − 1/m. Check the
answer against exhaustive enumeration of all three-prefix fixed panels.

Compare three queries at once with three rounds of one. Next, replay paths
chosen by a separate reference model and account for the cost of building
the bank. In a negative control, all prefixes give the same next bit within
a subject. The first reading then suffices. Any apparent universal advantage
from generating more tokens on this control signals an implementation error.
This finite test checks the information limit. It cannot establish an
advantage on natural text.

## Proposed language study

1. **Split before generating.** Use independent subjects per task with one
   vocabulary, tokenizer and prompt format. Group related fine-tunes by
   lineage. Keep subject lineages and prompt sources disjoint across fit,
   selection and final evaluation. Within each held-out task, preassign
   subject pairs before inspecting predictions. Freeze the banks, model
   revisions, splits, decoding rules, random seeds and score definitions
   in a run manifest. Keep previously reserved test panels sealed.
2. **Reproduce the fixed-choice baseline.** First replay the existing
   training-only scorer and its byte normalization on development data.
   Then use the same next-token readout at each scored prefix in all arms.
   Keep continuation likelihood, full distributions and hidden-state
   features as separate ablations. Avoid giving one arm hidden states or
   more logits. Feed the same ordered feature format to the same
   hypernetwork. Only its generated output weights may serve fresh prompts.
3. **Vary the histories.** Use the same starting prompts. Score prescribed
   text, draws from the current subject and a common bank of draws from
   fit-only subjects. Freeze that bank before validation. Every subject
   scores every assigned shared path. Include a prompt-only control with
   additional distinct starts at matched prefix count. On the self-generated
   arm compare paths alone with paths plus probabilities. Preserve the
   prefixes when comparing responses across subjects.
4. **Separate budgets.** Fix the number of next-token positions read per
   subject, counting a reused position once if its response is cached.
   Record model sweeps, dependency rounds, input tokens processed, cache
   policy, peak workspace, wall time and separate bank construction cost.
   Repeat under equal forward-token cost on development data. A batched
   teacher-forced pass may expose many positions. One pass and one
   conditional observation are different units.
5. **Fix the comparison.** Use the same architecture, emission rank,
   training examples, optimization steps, validation choices and paired
   seeds. Include a constant code and a within-task fingerprint swap.
   Before any held-out run, use only training and validation variability to
   set replication counts and a minimum meaningful improvement. Register
   them with the frozen manifest. Treat a training failure as a result.

## What would change our mind?

Sample directly from each subject distribution P on new prompts, applying
the same finite horizon and stopping at the first EOS, including its log
probability. Use no temperature changes or truncation. Rescore each sampled
path under the subject and the matched and swapped output laws. For
common support the expected sum of log P minus log Q on P paths is the
forward sequence KL. Report nats per sequence, retaining individual
lengths. An impossible sampled path under Q has infinite loss. Keep raw
sequence scores separate from normalized byte scores.

The primary statistic is the within-task increase in log loss after a swap,
averaged symmetrically over each subject pair. Compare this increase between
acquisition arms on the same evaluation draws. Resample independent task
families together with their nested pairs for paired intervals. Report
individual differences if there are too few families for stable intervals.
Also report absolute matched loss, reverse KL on each output model's own
paths, disagreement by prefix depth, and downstream accuracy separately.

Advance a trajectory arm only if the prespecified improvement over fixed
text survives the matched-cost comparison, the paired uncertainty criterion
and the absolute matched-loss check. A larger swap effect driven only by
worse swapped models is insufficient. If shared paths tie self-generated
paths within the registered equivalence margin, prefer the reusable bank.
If neither improves over fixed text, retain that null finding. Gains on
observed prefixes alone do not establish reconstruction.

[Agarwal et al., ICLR 2024](https://openreview.net/forum?id=3zKtaqxLhW)
study training on student-generated histories. Here the varied histories
are the observations supplied to the hypernetwork. The held-out scoring
rule stays fixed across arms.
