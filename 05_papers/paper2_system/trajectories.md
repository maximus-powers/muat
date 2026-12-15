# Does following the subject help reconstruct its behavior?

## Completed checks

In Appendix B.1 of [Paper 1](https://github.com/maximus-powers/muat/blob/65c780d1eea76788a20a2559dbb6cd8545dd34c5/05_papers/paper1_muat/main.pdf), the unnumbered paragraph *Uncertainty after the last round* treats every binary next-bit table. At depth three, [the replay](evidence.py) enumerates all 128 tables and all 35 fixed panels of three distinct prefixes. It groups subjects by transcript and counts distinct generated words per group. The best fixed panel leaves two possibilities in the worst case. A uniform prediction on that pair attains total variation 1/2. Three sequential queries following the answers determine the word. This checks a finite information bound.

The [Pythia-70M study](../../tooling/prescale_readiness/consistent_fidelity_report.md) compared two subjects per domain on the same held-out records. The teachers disagreed at 258 of 3,203 positions. Refined decoding gained 2.13 percentage points in matched agreement on those positions. The symmetric all-token KL advantage was -0.00138 nats per token with a paired 95% interval of [-0.00462, +0.00153]. This comparison used prescribed histories. It did not vary who generated the histories.

The [adapter horizon comparison](../../03_weight_decoding/C_controlled_small_experiments/transformer_lora_conic_multitoken_v3/README.md) used fixed Base continuations. Horizon and vocabulary support changed together.

## Proposed experiment on 1B to 3B specialists

Use the Qwen2.5 and Llama-3.2 backbones and competence thresholds in Section 7 of the [manuscript](main.pdf). Sweep one, two, four and eight bank members per domain. Before training, compare 128 and 256 passages at six and sixteen continuation positions per passage. Freeze the panel on the development separation, spectral sizing and grouped profile checks. Hold the bank and panel budget fixed within each paired comparison.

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

## Primary evaluation

Keep acquisition and evaluation separate. Freeze each output before scoring either new natural text or cached trajectories sampled from the held-out subjects. For each path, score both subjects and both generated models on identical histories in one parallel teacher-forced pass per model. Count the cost of building the cache separately. Report forward and reverse KL, Jensen-Shannon divergence, top-choice agreement, top-five overlap, shared-frame residual cosine and relative error, and centered linear CKA at depth quartiles.

On positions where the two subjects disagree, subtract swapped agreement from matched agreement. Average the two directions. For the continuous statistic subtract matched from swapped forward KL in the same way, both over all valid positions and on disagreements. Give each independent pair equal weight. Resample pairs and then sequences within pairs. Require positive lower paired 95% bounds on both primary advantages (discrete on disagreements, continuous on all tokens) on each prefix panel before claiming individual identification. Report empty disagreement sets as undefined. Report composition and disjoint abstention separately. Short greedy samples are qualitative checks.

With a shared alphabet, full support and a common stopping rule, summing the expected conditional forward KL along subject paths gives sequence KL. Keep that sum distinct from a per-token or per-byte average. Paper 1, Appendix B.1, fixes a common alphabet, horizon $h$ and decoding rule. If the conditional next-token laws differ in total variation by at most $\epsilon \in [0, 1]$ at every common reachable prefix, coupling bounds the total variation between rollout laws by $1-(1-\epsilon)^h$. Mean loss on a finite cache cannot supply it.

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
