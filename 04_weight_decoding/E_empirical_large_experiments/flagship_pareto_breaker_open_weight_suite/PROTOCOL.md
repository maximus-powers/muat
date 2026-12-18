# Study 47 confirmation protocol

## Scope and sampling

Compare each compiled Qwen2.5-Instruct checkpoint to Stock of the same
size. Study 46 screened 160,000 repositories on 15 suites. The fit
intersection for the ten suites below yields two usable donors from
one lineage, Mistral-7B-v0.3 at caa1feb0e54d415e2df31207e5f4e273e33509b1
and Mistral-7B-Instruct-v0.3 at c170c708c41dac9275d15a8fff4eca08d52bab71.
Both passed the Min-K%, AST, token and ancestry criteria. Clean provenance
describes these compiled donors under these tests. It says nothing about
unknown pretraining exposures of Stock or the external controls. No Atlas
donor meeting the 0.5B minimum cleared the legacy 2021 MBPP+ requirement.

The question-only draw used seed 472026, fixed source revisions and
flat row IDs. Exclude exact and syntax matches, common 50-character
spans, eight-word windows, eight-token windows in Qwen, Llama and Mistral,
TF-IDF similarity at least 0.50 and sliding MiniLM cosine at least 0.85.
The draw excluded canaries and synthetic fitting examples. The separate
fit audit covers 25,471 public question projections. It cannot exclude
all paraphrases. Keep the 45 fit, 128 selection and 120 calibration
items disjoint from the 575 reserved questions. Use no redraw. The
four internal fit pillars have 64 examples each. Response calibration,
guard, selection, continuation and boilerplate banks are separate from
the benchmark splits.

| Native panel | Reserved | Also in Study 45 confirmation | Fresh |
|---|---:|---:|---:|
| math_500 | 64 | 0 | 64 |
| aime24 | 11 | 11 | 0 |
| aime25 | 5 | 5 | 0 |
| minerva_math | 63 | 0 | 63 |
| mmlu_pro | 64 | 0 | 64 |
| ifeval | 64 | 0 | 64 |
| leaderboard_bbh | 60 | 0 | 60 |
| leaderboard_musr | 60 | 0 | 60 |
| humaneval | 49 | 49 | 0 |
| livecodebench | 28 | 28 | 0 |
| bigcodebench | 43 | 43 | 0 |
| mbpp | 64 | 0 | 64 |
| Total | 575 | 136 | 439 |

S_clean comprises the first eleven rows with aime24 and aime25 equally
weighted inside aime_2024_2025. Equal suite weights give ten clean suites.
Adding the auxiliary MBPP+ diagnostic gives eleven. Cross both scopes
with the full and fresh partitions. Subtract prior_ids.json by native
panel and flat ID. This removes exactly 136 items. The clean comparisons
cover 511 and 375 items. The fresh set has six represented clean suites,
seven with MBPP+. Omit absent suites and renormalize. Fresh means disjoint
from Study 45 confirmation, without a broader claim of novelty. The two
panels are nested and their effects may differ because suite mix changes.

## Development decisions

| Receiver | Primary A | Primary B1 | Primary C | Router ablation | External controls entering confirmation |
|---|---|---|---|---|---|
| 3B | A | B1 | Shrinkage | PEER | TIES*, MoE* |
| 7B | A | B1 | PEER | Shrinkage | TIES*, MoE* |
| 32B | A | Absent | PEER | Absent | None |

Each cell has one candidate except C at 3B and 7B. Retain singletons
even after a weak development result. For C require the retention gates
below on both calibration alone and the pooled selection and calibration
passages. Exactly one router passes at each contested size. At 3B PEER
fails pooled repetition. At 7B shrinkage loses 1/64 natural stops on
calibration. Keep both losing routers as ablations. Never substitute them
for a primary. No B1 checkpoint exists at 32B.

The six TIES* and MoE* arms are Unscreened External-Hub Same-Shape
Reference Controls. Study 46 supplied no eligible same-shape Qwen2.5
donors at these sizes. All six enter the development report. At 32B
only, admit an external control if at least 10% of its 128 pooled
development continuations stop naturally. TIES* had 1/128, MoE* 0/128.
Both are excluded from confirmation. This resource decision followed
development timing and precedes any reserved evaluation. It conditions
the scope of reference comparisons. It does not filter MUAT or Stock.

For 32B MoE*, the 248 benchmark items took 9,142.810 seconds from first
Modal input timestamp to last receipt modification, including queue,
parallel execution and publication. Its four-GPU language jobs individually
spanned 4,583.843 and 3,291.206 seconds. These are elapsed intervals,
not exclusive device times. See [milliseconds since epoch](timings.json).
Even development exceeded 90 minutes with panel parallelism. No 90-minute
guarantee applies to the retained 17 arms.

## Inference and sanity checks

Use the development vLLM 0.10.1.1 v1 engine with BF16, no remote model
code, pinned worker images and the same native adapters. Run lm-eval
0.4.13 and LightEval 0.13.0 with their pinned few-shot data, native
item metrics and a 2,048-token generation cap. Grade one greedy output
per code item. Require EvalPlus 0.3.1 base and plus to pass, BigCodeBench
0.2.5 hard instruct to pass its upstream judge and LiveCodeBench revision
28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24 to return the native Boolean
result. Accept only pass, fail and timeout in the string statuses. A
missing item, invalid judge, unpaired ID or infrastructure failure
invalidates the run. Never count an unexecuted cell as a loss.

For each Stock native panel pool development successes k in n trials.
With p = k/n and m the reserved count, set the non-collapse floor to
zero for k <= 4. Otherwise use max(0, min(0.65p, p - 3.5 sqrt(p(1-p)/m))).
Both annual AIME floors are zero at all sizes. Save the unrounded floors
in the freeze. A full-panel Stock rate below its floor blocks all positive
confirmatory decisions. Report the failure and measured effects.

## Retention

The original WikiText-2 raw train draw committed 16 fit, 64 selection,
64 calibration and **64 reserved** passages. To reach 128 independent
of the development banks, retain those 64 sealed passages and append
64 distinct passages from the same pinned parquet after the claim.
Order row indices by the SHA-256 of UTF-8 text `47-retention-v1/{i}`
with decimal i. Skip all original IDs. Use 85-160 words, no equals sign
or unknown token marker, and at most two at signs. Reject any eight-word
match against the public question projections, the four original prose
partitions or previously accepted supplements. Take the first 64
survivors once for all arms. This supplemental lexical screen is narrower
than the original draw. Report original, supplement and pooled metrics.
No replacement on shortfall. The two sets of 64 are disjoint.

Give the first 30 words as a continuation prefix. Use greedy decoding,
a 512-token cap and repetition penalty 1.05. A natural stop requires
finish reason stop and terminal token 151645 or 151643. Exclude that
one terminal token before counting four-grams. Average the duplicate
fraction across passages, assigning zero for fewer than four tokens.
PPL is exp of the negative pooled mean log probability of all noninitial
tokens of the remaining text. Validate every witness.

The pooled gates require natural stops on at least 50% of passages and
a loss of at most one percentage point against same-size Stock. Allow
at most 0.5% relative PPL growth. For Stock repetition below 2%, allow
an absolute increase of 0.15 percentage points, otherwise no increase.
These are operational tolerances. Passing them does not prove statistical
equivalence or a compute advantage.

## Confirmatory testing

For each of eight primaries use paired binary item outcomes against
same-size Stock. Report counts, rates, differences, wins W and losses L,
the exact upper tail P[Binomial(W+L, 1/2) >= W] and the doubled smaller
tail capped at one. Zero discordance gives p = 1. For each matched mean
difference use a pointwise 95% Hoeffding interval with half-width
sqrt(2 log(40) / n), clipped to [-1, 1]. This conservative bound assumes
independent item pairs. Common templates and benchmark clustering can
weaken that assumption. The paired tests target item-weighted accuracy.
Also report equal-suite macros to expose sensitivity to weighting.

Require improvement on both full and fresh clean panels. Take the larger
one-sided p-value as the intersection-union test for each candidate.
Apply Holm-Bonferroni at family-wise 0.05 to these eight values, including
retention failures. Require adjusted p <= 0.05, positive macro differences
on both clean panels, no Stock failure and all pooled retention gates.
This controls family-wise error under valid paired null tests without
assuming the panels are independent. Auxiliary, per-panel, ablation and
external comparisons are descriptive. No unregistered ranking, alternative
winner or secondary test can create a primary success. Report every null.

## Production custody

The input volumes muat-study46-omnimodal-160k-atlas-vol,
muat-study47-clean-flagship-vol and muat-study47-stage1-muat-vol are
read-only. Only a trusted CPU coordinator reads the reserved bank,
after authorization. It fetches upstream sources at fixed revisions,
verifies the files and question hashes, and projects evaluator inputs.
Use the scoped Hub credential only there. Network-blocked, single-use
workers see a read-only model mount and a task bundle in temporary
storage. No worker mounts production or audit data. The four code
evaluations run in separate containers. Dispatch 119 jobs, charging
two A100-80GB devices per 32B job and one device otherwise, never more
than ten concurrently. Use 14,400 seconds per worker and 86,400 for
the detached coordinator with zero retries.

Check the standing human token and require an independent decision at
muat-study47-independent-audit:/referee.json before claiming. Its exact
keys are scope, status and binding. Scope is
`flagship_pareto_breaker_open_weight_suite_stage2`, status is
`independent-pass`, and binding contains the same scope plus manifest,
scorer_binding and checksums, the lowercase SHA-256 values of
dev_freeze_manifest.json, scorer_binding.json and SHA256SUMS. Reject
a missing, stale or mismatched review.

Start muat-study47-stage2-prod-vol empty. An atomic conditional insertion
by scope excludes competing coordinators. Use exclusive files and commit
and reload each transition in order, claim, reservation, run, outputs,
commitment. The counts advance from 0/0/0/0/0 to 1/1/1/1/1. Partial
states block relaunch. Transfer compressed records in 8 KiB queue
chunks, verify the digest, and persist each in the production records
directory. Each worker returns only the chunk count and digest. Verify
the complete export from a separate read-only mount before final
commitment. Preserve receipts even when an effect fails the analysis.
The production commitment authenticates the final export hash. A local
checksum alone cannot authenticate a malicious rewrite of both files.

A separate atomic start ticket belongs to each worker call. A duplicate
delivery fails before the evaluator starts. The coordinator checks the
returned input ID against this ticket and joins native code IDs to the
same flat indices across arms.

## Post-claim amendment for the completed evaluation

The original claim at `be867e089340781da84dd548a6ff422ff4a46bfe`
reached outputs after all 17 arms completed seven jobs each. Scoring
stopped at the natural stop check before commitment. The original
production volume stays read-only at `1/1/1/1/0`. The original decision
covers the historical manifest, scorer binding and checksum list only.

The frozen worker uses two observations. The finish reason determines
the natural stop indicator. A terminal 151645 or 151643 is removed before
four-gram counting, independently of that reason. At exactly 512 tokens
the engine can report length even when the final token is one of those
two IDs. Accept that witness with a Boolean false indicator and count
zero natural stops for it. A stop always requires a true indicator and a
terminal stop token. A length finish always requires 512 tokens and a
false indicator. Interior stop tokens remain invalid. All estimators,
thresholds, partitions, contrasts and decision rules above are unchanged.

The [recovery protocol](stage2_recovery/PROTOCOL.md) binds the original
four custody files and all 119 worker hashes to one separately reviewed
CPU replay. The reviewer checks digests only while the results are
sealed. A distinct human authorization and independent decision are
required before the new claim. The replay uses no GPU workers, retries,
new draws or replacement evaluations. A separate volume receives the
commitment. Preserve null results and all partial custody records.
