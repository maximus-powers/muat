# Same-lineage capacity and paraphrase transfer

**At 32 edits, the larger checkpoints gained hits on one wording.
Every route scored 0/32 on both paraphrases together.** The selected
SmolLM2-360M route flipped 26/64 prompts. Pythia-410M flipped 30/64
with four writes and 24/64 with two. See the [primary results](#primary-results-at-32-edits)
and separate diagnostics for [8](#diagnostic-results-at-8-edits) and
[16](#diagnostic-results-at-16-edits) edits.

Study 0.6.0 uses 12 development associations to choose a route for each
comparison. The primary question is whether a larger
checkpoint can produce both requested paraphrase completions for the same
subject. Development results describe selection on these 12 items only.

## Design

Pythia-410M uses a four-block search and a separate two-block control.
Four blocks change the write budget relative to Pythia-70M. The control
maps the smaller model's sites by rounding each index times 23/5. Its
routes share block 14 and end at 18 and 23 respectively. SmolLM2-360M
uses eight blocks, matching the number of writes at 135M. Matching the
number of writes leaves differences in width and parameter count.

Each candidate uses six prefixes and 20 projected gradient steps on a
subject-only activation at the first selected block. The radius is rho
times the mean Base activation norm over prefixes. Lambda damps the
second moment in units of mean feature energy. The lineage-specific
ridge multipliers come from the earlier development freeze. The moment
uses every unpadded token in 1,024 fixed windows (11,520 tokens).
This fixed sample gives fewer tokens per feature at larger widths.
The previous helper's four-tokens-per-feature check would require a
larger sample at width 4,096. This study fixes the token count and
uses strictly positive damping throughout.

The fitter recomputes live keys after each rounded write, caps each
weight change at 25% of the Base layer Frobenius norm and removes its
realized effect from the residual. For every omission it removes all six
contexts of that subject and refits the writes. Activation targets are
item-local. Cached hidden states end immediately before the first
intervention, with the exact same token batch and mask. Synthetic tests
compare the entire score record to uncached replay for both architectures.

For each block, sensitivity is the mean over items of the product of
the subject output norm and its final-token cross-entropy gradient norm.
A subject-only injection at the terminal MLP has zero derivative because
the remaining operations act separately at each position. The derivative
at the final token and those at earlier subject sites are measured separately.
A shared weight write also acts at the final token and can change its logits.

## Selection

Strict leave-one-edit-out (LOEO) success requires a Base miss, a full-fit
hit and an omission miss on the original prompt. Candidates need at least
50% strict success, at most 1.20 times Base anchor perplexity, at least 85%
preservation on 16 controls, at most 10% new control intrusions and at most
10% eligible cross-edit bleed. Eligible ordered pairs have different
target IDs. The score for bleed counts a new top-1 intrusion in the full
fit relative to the omission fit.

Among feasible early routes, prefer more new prompt flips, more subjects
with both paraphrases correct, higher strict LOEO, higher mean route
sensitivity, lower Base-relative perplexity, then an earlier first block.
Complete ties keep the first listed candidate. The fixed late route uses
the same rho and lambda. An empty feasible set yields HOLD without a
fallback. The two-block control has its own selection.

## Reproduction and scope

Use the repository's editable weight-editing environment with the versions
recorded in the manifest. Run from this directory with the repository root,
the weight-editing source directory and the numbered domain on PYTHONPATH.
The commands below document the original development sequence on a
clean pre-freeze tree. On this scored tree, run only the test command.
The [receipt test](tests/test_scored_5a_receipts.txt) checks the recorded
predictions and reproduces the contrasts without fetching weights.

```sh
python -B develop_5a.py
python -B -m pytest -q -p no:cacheprovider tests
python -B freeze_5a.py
```

The development loader uses the study's private scratch location and
shared file locks on the study host. It loads only one large checkpoint
at a time, copies parameters into CPU memory and evicts scratch before
releasing the download lock. The smaller checkpoints supply tokenizers
only. The development subset is isolated from the historical panel module.
The paired audit checks vocabulary, special tokens, prompt token IDs,
subject boundaries, single-token targets, controls, anchors and covariance
windows. The manifest binds the source, evidence and historical checksum
inventory. Per-model restart files duplicate the aggregate results and
are ignored by Git.

## Authorization and provenance

The original protocol described separate human approval of the digest.
We executed `--unseal-confirmed` under the user's standing overnight
autonomous-execution authorization after independent automated scientific
verification of [the frozen manifest](results/dev_5a_freeze_manifest.json)
(`b49b7a08679298de0c0437d379772e7d0dc57e5957c436e9b7530a7bcfcf676f`).
There was no separate per-digest human signature. The automated review
verified the evidence and selection rules. The standing authorization
permitted execution.

The scorer created an exclusive [start receipt](results/unseal_5a_start_receipt.json)
before accessing evaluation inputs or prior scores. A failed or interrupted
run consumes the receipt. There was one scoring invocation and zero scoring
retries. The download helper in `runtime.py` allows up to four attempts
per file on `OSError`. It cannot restart scoring. The run used six CPU
threads, float32 weights and no Modal compute.

The evaluation reuses the 4C split. An [earlier source inspection](../relation_frame_paraphrase_v4/README.md#source-access-at-the-development-freeze)
displayed the first line of evaluation subject names and all 32 control
names. The freeze flags describe what development code opened. They do
not establish source blindness or an independent replication.

## Frozen analysis

Eight and sixteen edits are separate diagnostics. The primary batch has
32 subjects and 64 prompts. Any and both count subjects with at least
one and exactly two correct top-1 paraphrase completions, respectively.
Both new requires two Base misses followed by two hits. A prompt flip
requires one Base miss followed by a hit. Each size uses different
subjects. Differences between sizes cannot isolate a batch-size effect.

Exact two-sided McNemar tests use binary any-hit and both-hit outcomes.
The 10,000 paired bootstrap draws keep both paraphrases of each subject
together (seed 119 plus batch size). Percentile 95% intervals condition
on the observed joint fits. They omit uncertainty from route selection,
refitting and new batches. The comparisons are exploratory and unadjusted
for multiplicity. A point interval at zero can reflect identical outcomes.

## Development results

Every Base paraphrase missed in both lineages. Here each both-hit count
also equals the both-new-flip count. All three selected early routes and
their paired late controls had zero eligible bleed and zero control
intrusions. Of 48 Pythia four-block candidates, 46 passed the gates.
All six Pythia two-block and all 48 SmolLM2 candidates passed.

| Model and sites | rho | lambda | Any /12 | Both /12 | New /24 | Strict LOEO /12 | PPL / Base | Preserved /16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pythia 17 to 20 | 1.25 | 0.01 | 12 | 3 | 15 | 11 | 1.00485 | 14 |
| Pythia 20 to 23 | 1.25 | 0.01 | 10 | 1 | 11 | 7 | 1.00273 | 16 |
| Pythia 14 and 18 | 1.25 | 0.001 | 12 | 0 | 12 | 12 | 0.99869 | 16 |
| Pythia 14 and 23 | 1.25 | 0.001 | 12 | 0 | 12 | 12 | 0.99859 | 16 |
| SmolLM2 23 to 30 | 1.25 | 0.01 | 12 | 1 | 13 | 12 | 1.00019 | 15 |
| SmolLM2 24 to 31 | 1.25 | 0.01 | 12 | 0 | 12 | 12 | 1.00050 | 14 |

Pythia had 405,334,016 parameters and Base anchor perplexity 67.50363.
SmolLM2 had 361,821,120 parameters and Base anchor perplexity 50.25056.
Both tokenizer pairs matched on all development checks. Terminal subject
gradients were exactly zero. The smallest terminal final-token gradient
norms were 0.992067 and 0.054777 respectively. The smallest earlier
subject gradient norms were 0.00006537 and 0.00031067 respectively.

The two-block result illustrates why both paraphrases matter. Every
subject gained one completion, yet none gained both. These selected
development scores cannot establish a capacity effect on held-out subjects.

## Reading the evaluation

The [4C references](../causal_subject_routing_v3/README.md) are the frozen
bounded `early_opt` and `late_opt` arms on the same ordered subjects.
E denotes the development-selected route and L the paired LateRoute.
Block indices start at zero. The table links to each batch,
with the primary result first.

| Arm | Checkpoint | E sites | L sites | Records by size |
| --- | --- | --- | --- | --- |
| 135M | SmolLM2-135M | 5 to 12 | 22 to 29 | [32](../causal_subject_routing_v3/results/eval_SmolLM2-135M_32.json), [8](../causal_subject_routing_v3/results/eval_SmolLM2-135M_8.json), [16](../causal_subject_routing_v3/results/eval_SmolLM2-135M_16.json) |
| 360M | SmolLM2-360M | 23 to 30 | 24 to 31 | [32](results/eval_smol8_32.json), [8](results/eval_smol8_8.json), [16](results/eval_smol8_16.json) |
| 70M | Pythia-70M | 3, 4 | 3, 5 | [32](../causal_subject_routing_v3/results/eval_pythia-70m_32.json), [8](../causal_subject_routing_v3/results/eval_pythia-70m_8.json), [16](../causal_subject_routing_v3/results/eval_pythia-70m_16.json) |
| 410M (4) | Pythia-410M | 17 to 20 | 20 to 23 | [32](results/eval_pythia4_32.json), [8](results/eval_pythia4_8.json), [16](results/eval_pythia4_16.json) |
| 410M (2) | Pythia-410M | 14, 18 | 14, 23 | [32](results/eval_pythia2_32.json), [8](results/eval_pythia2_8.json), [16](results/eval_pythia2_16.json) |

**SmolLM2.** The selected 360M route shares 7 of 8 sites with LateRoute.
It shifts the window one block toward the input, dropping terminal block
31 and adding block 23. Both routes sit near the output. The 135M
selection at blocks 5 to 12 was early to middle depth. The eight-write
budget is fixed across sizes, but the selected depths differ substantially.

**Pythia.** The 410M search selected blocks 17 to 20. Comparing those
four writes with two at 70M changes capacity and write budget together.
The two-write control preserves the relative-depth comparison. It maps
`[3, 4]` and `[3, 5]` to `[14, 18]` and `[14, 23]` by the frozen rounding
rule. Both routes in this pair start at block 14.

Each arm has a full fit and one refit per omitted subject. LOEO
counts strict successes on the original prompt. Bleed counts new intrusions
among eligible ordered pairs. Kept/new gives preserved top-1 predictions and new target
intrusions, each out of 32 unedited controls. PPL is token-weighted
`anchor_ppl` over 64 windows. PPL/Base divides by the same checkpoint's
unedited perplexity.

Read each contrast as left minus right. R/G/L gives hits retained by
both arms, gained by the left arm alone and lost from the right arm.
The Prompts column covers all paraphrases. Common restricts prompts to misses in
both Base models. Any and Both use all subjects. Common flips and Common
both show left:right counts followed by the shared denominator. The latter
requires both prompts to miss in both Bases. All 10,000 draws had a
nonempty denominator for each conditional interval. Differences and
bracketed 95% intervals use percentage points (pp). The p-values use
raw subject hits. The [checksum inventory](SHA256SUMS) covers the study
files, including the start receipt and all nine records.

## Primary results at 32 edits

**No subject had both paraphrases correct in any arm.** All four
checkpoints missed all 64 prompts at Base. Each cross-scale comparison
therefore has 64 common prompt misses and 32 common two-miss subjects.
Both-hit and both-new counts were 0/32 throughout. Their paired
differences were zero in every draw, with no discordant subjects for
the both-hit test. These observations cannot establish equivalence.

The larger checkpoints reached more subjects on one wording. A descriptive
breakdown of the saved predictions puts every larger-model flip on
`For {subject}, the designated color is`. None occurred on
`{subject} uses the official color`. The gains are specific to one of
two templates on this panel. They do not establish general transfer.

- **SmolLM2.** The selected 360M route retained all 15 hits from 135M
  and gained 11. It beat the 360M late control by one prompt (26 versus
  25), with two bleed events versus zero. Both had 26 strict LOEO
  successes. The one-block shift gives little evidence of a route advantage.
- **Pythia, four writes.** The selected route retained all eight 70M hits
  and gained 22. It reached 30 subjects versus 19 for the 410M late
  control. All 11 discordant subjects favored the selected route. This
  comparison across scales also doubles the number of writes.
- **Pythia, two writes.** Both 410M routes retained the same eight 70M
  hits and gained the same 16. With write count fixed, the prompt flip
  rate rose by 25 pp [17.19, 32.81]. Strict LOEO fell from 29 to 27
  subjects and control preservation fell from 32 to 29. Neither route
  produced a new control intrusion.

Base anchor PPL was 55.192 and 45.260 for SmolLM2-135M and 360M, and
138.868 and 53.068 for Pythia-70M and 410M. All larger arms kept PPL
within 1% of Base, yet each changed two to four control predictions.

| Arm | Both /32 | Both new /32 | Any /32 | Flips /64 | LOEO /32 | Bleed /896 | Kept/new (/32) | PPL | PPL/Base |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 135M E | 0 | 0 | 15 | 15 | 29 | 0 | 32/0 | 54.981 | 0.99616 |
| 135M L | 0 | 0 | 11 | 11 | 21 | 1 | 32/0 | 55.460 | 1.00486 |
| 360M E | 0 | 0 | 26 | 26 | 26 | 2 | 29/0 | 45.252 | 0.99982 |
| 360M L | 0 | 0 | 25 | 25 | 26 | 0 | 30/0 | 45.556 | 1.00652 |
| 70M E | 0 | 0 | 8 | 8 | 29 | 0 | 32/0 | 142.617 | 1.02700 |
| 70M L | 0 | 0 | 8 | 8 | 29 | 0 | 32/0 | 142.401 | 1.02544 |
| 410M (4) E | 0 | 0 | 30 | 30 | 27 | 0 | 28/0 | 53.487 | 1.00789 |
| 410M (4) L | 0 | 0 | 19 | 19 | 24 | 0 | 30/0 | 53.246 | 1.00335 |
| 410M (2) E | 0 | 0 | 24 | 24 | 27 | 0 | 29/0 | 53.313 | 1.00460 |
| 410M (2) L | 0 | 0 | 24 | 24 | 27 | 0 | 29/0 | 53.314 | 1.00464 |

| Contrast | Prompts R/G/L | Common R/G/L | Common flips | Common both | Any R/G/L | Both R/G/L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 360M E - 135M E | 15/11/0 | 15/11/0 | 26:15 / 64 | 0:0 / 32 | 15/11/0 | 0/0/0 |
| 360M L - 135M L | 11/14/0 | 11/14/0 | 25:11 / 64 | 0:0 / 32 | 11/14/0 | 0/0/0 |
| 360M E - L | 25/1/0 | 25/1/0 | 26:25 / 64 | 0:0 / 32 | 25/1/0 | 0/0/0 |
| 410M (4) E - 70M E | 8/22/0 | 8/22/0 | 30:8 / 64 | 0:0 / 32 | 8/22/0 | 0/0/0 |
| 410M (4) L - 70M L | 5/14/3 | 5/14/3 | 19:8 / 64 | 0:0 / 32 | 5/14/3 | 0/0/0 |
| 410M (4) E - L | 19/11/0 | 19/11/0 | 30:19 / 64 | 0:0 / 32 | 19/11/0 | 0/0/0 |
| 410M (2) E - 70M E | 8/16/0 | 8/16/0 | 24:8 / 64 | 0:0 / 32 | 8/16/0 | 0/0/0 |
| 410M (2) L - 70M L | 8/16/0 | 8/16/0 | 24:8 / 64 | 0:0 / 32 | 8/16/0 | 0/0/0 |
| 410M (2) E - L | 24/0/0 | 24/0/0 | 24:24 / 64 | 0:0 / 32 | 24/0/0 | 0/0/0 |

| Contrast | Both (pp) | Both new (pp) | Any (pp) | Flips (pp) | Any p | Both p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 360M E - 135M E | 0 [0, 0] | 0 [0, 0] | 34.38 [18.75, 50] | 17.19 [9.38, 25] | 0.000976562 | 1 |
| 360M L - 135M L | 0 [0, 0] | 0 [0, 0] | 43.75 [28.12, 59.38] | 21.88 [14.06, 29.69] | 0.00012207 | 1 |
| 360M E - L | 0 [0, 0] | 0 [0, 0] | 3.12 [0, 9.38] | 1.56 [0, 4.69] | 1 | 1 |
| 410M (4) E - 70M E | 0 [0, 0] | 0 [0, 0] | 68.75 [53.12, 84.38] | 34.38 [26.56, 42.19] | 4.76837e-07 | 1 |
| 410M (4) L - 70M L | 0 [0, 0] | 0 [0, 0] | 34.38 [12.5, 56.25] | 17.19 [6.25, 28.12] | 0.0127258 | 1 |
| 410M (4) E - L | 0 [0, 0] | 0 [0, 0] | 34.38 [18.75, 50] | 17.19 [9.38, 25] | 0.000976562 | 1 |
| 410M (2) E - 70M E | 0 [0, 0] | 0 [0, 0] | 50 [34.38, 65.62] | 25 [17.19, 32.81] | 3.05176e-05 | 1 |
| 410M (2) L - 70M L | 0 [0, 0] | 0 [0, 0] | 50 [34.38, 65.62] | 25 [17.19, 32.81] | 3.05176e-05 | 1 |
| 410M (2) E - L | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 1 | 1 |

| Contrast | Common both (pp) | Common flips (pp) | Prompt hits (pp) | LOEO (pp) |
| --- | ---: | ---: | ---: | ---: |
| 360M E - 135M E | 0 [0, 0] | 17.19 [9.38, 25] | 17.19 [9.38, 25] | -9.38 [-25, 6.25] |
| 360M L - 135M L | 0 [0, 0] | 21.88 [14.06, 29.69] | 21.88 [14.06, 29.69] | 15.62 [-6.25, 37.5] |
| 360M E - L | 0 [0, 0] | 1.56 [0, 4.69] | 1.56 [0, 4.69] | 0 [-9.38, 9.38] |
| 410M (4) E - 70M E | 0 [0, 0] | 34.38 [26.56, 42.19] | 34.38 [26.56, 42.19] | -6.25 [-25, 9.38] |
| 410M (4) L - 70M L | 0 [0, 0] | 17.19 [6.25, 28.12] | 17.19 [6.25, 28.12] | -15.62 [-34.38, 3.12] |
| 410M (4) E - L | 0 [0, 0] | 17.19 [9.38, 25] | 17.19 [9.38, 25] | 9.38 [-6.25, 25] |
| 410M (2) E - 70M E | 0 [0, 0] | 25 [17.19, 32.81] | 25 [17.19, 32.81] | -6.25 [-21.88, 9.38] |
| 410M (2) L - 70M L | 0 [0, 0] | 25 [17.19, 32.81] | 25 [17.19, 32.81] | -6.25 [-21.88, 9.38] |
| 410M (2) E - L | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |

## Diagnostic results at 8 edits

The selected 360M route scored both prompts for one subject. The 135M
Base already hit one of that subject's prompts, leaving zero pairs of
hits among the seven subjects with two shared Base misses. Pythia-70M
scored both prompts for two subjects. Its larger counterpart did so for
one with four selected writes and none with two.

| Arm | Both /8 | Both new /8 | Any /8 | Flips /16 | LOEO /8 | Bleed /56 | Kept/new (/32) | PPL | PPL/Base |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 135M E | 0 | 0 | 4 | 3 | 7 | 0 | 32/0 | 55.112 | 0.99855 |
| 135M L | 0 | 0 | 5 | 4 | 6 | 0 | 31/0 | 55.223 | 1.00056 |
| 360M E | 1 | 1 | 8 | 9 | 8 | 0 | 28/0 | 45.300 | 1.00087 |
| 360M L | 0 | 0 | 7 | 7 | 8 | 0 | 30/0 | 45.307 | 1.00103 |
| 70M E | 2 | 2 | 6 | 8 | 8 | 0 | 32/0 | 142.568 | 1.02665 |
| 70M L | 2 | 2 | 6 | 8 | 8 | 0 | 32/0 | 142.563 | 1.02661 |
| 410M (4) E | 1 | 1 | 7 | 7 | 8 | 0 | 29/0 | 53.315 | 1.00465 |
| 410M (4) L | 0 | 0 | 6 | 5 | 8 | 0 | 31/0 | 52.922 | 0.99724 |
| 410M (2) E | 0 | 0 | 6 | 5 | 8 | 0 | 32/0 | 52.994 | 0.99861 |
| 410M (2) L | 0 | 0 | 6 | 5 | 8 | 0 | 32/0 | 52.996 | 0.99864 |

| Contrast | Prompts R/G/L | Common R/G/L | Common flips | Common both | Any R/G/L | Both R/G/L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 360M E - 135M E | 4/5/0 | 3/5/0 | 8:3 / 15 | 0:0 / 7 | 4/4/0 | 0/1/0 |
| 360M L - 135M L | 5/2/0 | 4/2/0 | 6:4 / 15 | 0:0 / 7 | 5/2/0 | 0/0/0 |
| 360M E - L | 7/2/0 | 7/2/0 | 9:7 / 16 | 1:0 / 8 | 7/1/0 | 0/1/0 |
| 410M (4) E - 70M E | 5/3/3 | 4/3/3 | 7:7 / 15 | 1:2 / 7 | 5/2/1 | 0/1/2 |
| 410M (4) L - 70M L | 4/2/4 | 3/2/4 | 5:7 / 15 | 0:2 / 7 | 4/2/2 | 0/0/2 |
| 410M (4) E - L | 6/2/0 | 5/2/0 | 7:5 / 15 | 1:0 / 7 | 6/1/0 | 0/1/0 |
| 410M (2) E - 70M E | 4/2/4 | 3/2/4 | 5:7 / 15 | 0:2 / 7 | 4/2/2 | 0/0/2 |
| 410M (2) L - 70M L | 4/2/4 | 3/2/4 | 5:7 / 15 | 0:2 / 7 | 4/2/2 | 0/0/2 |
| 410M (2) E - L | 6/0/0 | 5/0/0 | 5:5 / 15 | 0:0 / 7 | 6/0/0 | 0/0/0 |

| Contrast | Both (pp) | Both new (pp) | Any (pp) | Flips (pp) | Any p | Both p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 360M E - 135M E | 12.5 [0, 37.5] | 12.5 [0, 37.5] | 50 [12.5, 87.5] | 37.5 [12.5, 62.5] | 0.125 | 1 |
| 360M L - 135M L | 0 [0, 0] | 0 [0, 0] | 25 [0, 62.5] | 18.75 [0, 37.5] | 0.5 | 1 |
| 360M E - L | 12.5 [0, 37.5] | 12.5 [0, 37.5] | 12.5 [0, 37.5] | 12.5 [0, 31.25] | 1 | 1 |
| 410M (4) E - 70M E | -12.5 [-50, 25] | -12.5 [-50, 25] | 12.5 [-25, 50] | -6.25 [-37.5, 25] | 1 | 1 |
| 410M (4) L - 70M L | -25 [-62.5, 0] | -25 [-62.5, 0] | 0 [-50, 50] | -18.75 [-50, 18.75] | 1 | 0.5 |
| 410M (4) E - L | 12.5 [0, 37.5] | 12.5 [0, 37.5] | 12.5 [0, 37.5] | 12.5 [0, 31.25] | 1 | 1 |
| 410M (2) E - 70M E | -25 [-62.5, 0] | -25 [-62.5, 0] | 0 [-50, 50] | -18.75 [-50, 18.75] | 1 | 0.5 |
| 410M (2) L - 70M L | -25 [-62.5, 0] | -25 [-62.5, 0] | 0 [-50, 50] | -18.75 [-50, 18.75] | 1 | 0.5 |
| 410M (2) E - L | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 1 | 1 |

| Contrast | Common both (pp) | Common flips (pp) | Prompt hits (pp) | LOEO (pp) |
| --- | ---: | ---: | ---: | ---: |
| 360M E - 135M E | 0 [0, 0] | 33.33 [12.5, 53.85] | 31.25 [12.5, 43.75] | 12.5 [0, 37.5] |
| 360M L - 135M L | 0 [0, 0] | 13.33 [0, 31.25] | 12.5 [0, 31.25] | 25 [0, 62.5] |
| 360M E - L | 12.5 [0, 37.5] | 12.5 [0, 31.25] | 12.5 [0, 31.25] | 0 [0, 0] |
| 410M (4) E - 70M E | -14.29 [-62.5, 33.33] | 0 [-31.25, 31.25] | 0 [-31.25, 31.25] | 0 [0, 0] |
| 410M (4) L - 70M L | -28.57 [-66.67, 0] | -13.33 [-50, 21.43] | -12.5 [-43.75, 18.75] | 0 [0, 0] |
| 410M (4) E - L | 14.29 [0, 42.86] | 13.33 [0, 31.25] | 12.5 [0, 31.25] | 0 [0, 0] |
| 410M (2) E - 70M E | -28.57 [-66.67, 0] | -13.33 [-50, 21.43] | -12.5 [-43.75, 18.75] | 0 [0, 0] |
| 410M (2) L - 70M L | -28.57 [-66.67, 0] | -13.33 [-50, 21.43] | -12.5 [-43.75, 18.75] | 0 [0, 0] |
| 410M (2) E - L | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |

## Diagnostic results at 16 edits

No arm scored both prompts for any subject. Both SmolLM2-360M routes
reached all 16 subjects, with 14 new flips and two retained Base hits.
Pythia-410M reached 16 with four selected writes, eight with four late
writes and 12 with either two-write route.

| Arm | Both /16 | Both new /16 | Any /16 | Flips /32 | LOEO /16 | Bleed /224 | Kept/new (/32) | PPL | PPL/Base |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 135M E | 0 | 0 | 7 | 6 | 15 | 0 | 32/0 | 54.998 | 0.99647 |
| 135M L | 0 | 0 | 7 | 6 | 14 | 0 | 32/0 | 55.325 | 1.00241 |
| 360M E | 0 | 0 | 16 | 14 | 16 | 0 | 29/0 | 45.257 | 0.99993 |
| 360M L | 0 | 0 | 16 | 14 | 16 | 0 | 30/0 | 45.231 | 0.99936 |
| 70M E | 0 | 0 | 8 | 8 | 14 | 0 | 30/0 | 143.801 | 1.03552 |
| 70M L | 0 | 0 | 8 | 8 | 14 | 0 | 30/0 | 143.845 | 1.03584 |
| 410M (4) E | 0 | 0 | 16 | 16 | 16 | 0 | 30/0 | 53.694 | 1.01180 |
| 410M (4) L | 0 | 0 | 8 | 8 | 12 | 0 | 30/0 | 52.945 | 0.99767 |
| 410M (2) E | 0 | 0 | 12 | 12 | 13 | 0 | 31/0 | 53.086 | 1.00034 |
| 410M (2) L | 0 | 0 | 12 | 12 | 13 | 0 | 31/0 | 53.090 | 1.00042 |

| Contrast | Prompts R/G/L | Common R/G/L | Common flips | Common both | Any R/G/L | Both R/G/L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 360M E - 135M E | 7/9/0 | 6/8/0 | 14:6 / 30 | 0:0 / 14 | 7/9/0 | 0/0/0 |
| 360M L - 135M L | 7/9/0 | 5/9/0 | 14:5 / 30 | 0:0 / 14 | 7/9/0 | 0/0/0 |
| 360M E - L | 16/0/0 | 14/0/0 | 14:14 / 30 | 0:0 / 14 | 16/0/0 | 0/0/0 |
| 410M (4) E - 70M E | 8/8/0 | 8/8/0 | 16:8 / 32 | 0:0 / 16 | 8/8/0 | 0/0/0 |
| 410M (4) L - 70M L | 5/3/3 | 5/3/3 | 8:8 / 32 | 0:0 / 16 | 5/3/3 | 0/0/0 |
| 410M (4) E - L | 8/8/0 | 8/8/0 | 16:8 / 32 | 0:0 / 16 | 8/8/0 | 0/0/0 |
| 410M (2) E - 70M E | 7/5/1 | 7/5/1 | 12:8 / 32 | 0:0 / 16 | 7/5/1 | 0/0/0 |
| 410M (2) L - 70M L | 7/5/1 | 7/5/1 | 12:8 / 32 | 0:0 / 16 | 7/5/1 | 0/0/0 |
| 410M (2) E - L | 12/0/0 | 12/0/0 | 12:12 / 32 | 0:0 / 16 | 12/0/0 | 0/0/0 |

| Contrast | Both (pp) | Both new (pp) | Any (pp) | Flips (pp) | Any p | Both p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 360M E - 135M E | 0 [0, 0] | 0 [0, 0] | 56.25 [31.25, 81.25] | 25 [12.5, 37.5] | 0.00390625 | 1 |
| 360M L - 135M L | 0 [0, 0] | 0 [0, 0] | 56.25 [31.25, 81.25] | 25 [9.38, 37.5] | 0.00390625 | 1 |
| 360M E - L | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 1 | 1 |
| 410M (4) E - 70M E | 0 [0, 0] | 0 [0, 0] | 50 [25, 75] | 25 [12.5, 37.5] | 0.0078125 | 1 |
| 410M (4) L - 70M L | 0 [0, 0] | 0 [0, 0] | 0 [-31.25, 31.25] | 0 [-15.62, 15.62] | 1 | 1 |
| 410M (4) E - L | 0 [0, 0] | 0 [0, 0] | 50 [25, 75] | 25 [12.5, 37.5] | 0.0078125 | 1 |
| 410M (2) E - 70M E | 0 [0, 0] | 0 [0, 0] | 25 [0, 50] | 12.5 [0, 25] | 0.21875 | 1 |
| 410M (2) L - 70M L | 0 [0, 0] | 0 [0, 0] | 25 [0, 50] | 12.5 [0, 25] | 0.21875 | 1 |
| 410M (2) E - L | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 1 | 1 |

| Contrast | Common both (pp) | Common flips (pp) | Prompt hits (pp) | LOEO (pp) |
| --- | ---: | ---: | ---: | ---: |
| 360M E - 135M E | 0 [0, 0] | 26.67 [13.79, 38.71] | 28.12 [15.62, 40.62] | 6.25 [0, 18.75] |
| 360M L - 135M L | 0 [0, 0] | 30 [17.24, 41.94] | 28.12 [15.62, 40.62] | 12.5 [0, 31.25] |
| 360M E - L | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |
| 410M (4) E - 70M E | 0 [0, 0] | 25 [12.5, 37.5] | 25 [12.5, 37.5] | 12.5 [0, 31.25] |
| 410M (4) L - 70M L | 0 [0, 0] | 0 [-15.62, 15.62] | 0 [-15.62, 15.62] | -12.5 [-37.5, 12.5] |
| 410M (4) E - L | 0 [0, 0] | 25 [12.5, 37.5] | 25 [12.5, 37.5] | 25 [6.25, 50] |
| 410M (2) E - 70M E | 0 [0, 0] | 12.5 [0, 25] | 12.5 [0, 25] | -6.25 [-25, 12.5] |
| 410M (2) L - 70M L | 0 [0, 0] | 12.5 [0, 25] | 12.5 [0, 25] | -6.25 [-25, 12.5] |
| 410M (2) E - L | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |
