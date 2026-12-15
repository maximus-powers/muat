# Same-lineage capacity and paraphrase transfer

Study 0.6.0 uses 12 development associations to choose a route for each
comparison. The primary question for later testing is whether a larger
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
Use a clean copy for a new development pass. The scripts protect the
existing freeze from replacement.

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

## Frozen future analysis

Scoring requires separate human approval of the digest. The scorer
exclusively creates a start receipt before accessing held-out inputs or
prior evaluation records. A failed or interrupted run consumes the receipt.
It rechecks paired tokenization, source hashes, checkpoint identities and
development ridge values. Only feasible comparisons can advance.

Eight and sixteen edits are separate diagnostics. The primary batch has
32 subjects and 64 prompts. Report any hits, both hits, and both new flips
from two Base misses as separate subject counts out of 32. Report new
prompt flips out of 64. Compare the larger model to the corresponding
frozen 4C arm and compare early to late within the larger model. Report
retained, gained and lost hits on the complete panel and on common Base
misses. Both-new comparisons also use the shared two-miss denominator.
A few gains alone cannot establish general transfer.

Use exact two-sided McNemar tests on binary any-hit and both-hit outcomes.
The 10,000 paired subject bootstrap draws keep both paraphrases together.
An empty conditional denominator yields an undefined rate. Report strict
omission results, 56, 224 or 896 eligible bleed pairs by size, 32 unedited
controls and perplexity on 64 anchors relative to each model's own Base.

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
