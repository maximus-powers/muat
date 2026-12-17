# Public benchmark protocol

The eleventh suite is Big-Bench Hard from Open LLM Leaderboard v2.
The earlier GPQA Diamond request returned HTTP 403 because
`Idavidrein/gpqa` requires click-through access. The replacement uses
the public `SaylorTwift/bbh` test files and the unmodified
`leaderboard_bbh` group in `lm_eval` 0.4.13. That version lists 24
subtasks. Screen all 24. Score only subtasks with disjoint items on both sides,
retaining the three supplied examples, normalized multiple-choice
accuracy and upstream weighting by item count.

The other suites are LiveCodeBench, HumanEval+, MBPP+, BigCodeBench-Hard,
MATH-500, AIME, Minerva-Math, MMLU-Pro, MuSR and IFEval. AIME 2024 and
2025 have separate task records. This gives 12 records for 11 suites.
The screen reads public prompt fields, without running a scorer or
constructing a confirmation split.

## Admission

Compare the worked examples with each prompt. Reject exact matches, shared
8 to 13 word spans, shared 8 to 13 token spans, 50-character matches
and matching Python or mathematical syntax trees. Any longer shared
span also contains the shortest window. Check all three distinct tokenizer
files. Require both lexical and semantic cosine below 0.50. For semantic
similarity, mean-pool nonpadding tokens from all-MiniLM-L6-v2, normalize
each embedding and take the maximum across 256-token windows with 32 tokens
of overlap. Preserve failed screens.

The [original screen](results/original_prompt_screen.json) rejected
seven task records. Even after extending the original two templates to
2,048 examples, only 174 remained after the first eleven task records,
before MMLU-Pro. After MMLU-Pro, 31 remained. A replacement generator uses ring-buffer and sensor
indexing problems. The lexical cosine for sensor example 64 reached
0.503537 on MATH-500 and Minerva-Math. Replace it with the next unused
even example, 448, and rescreen all 448 trajectories. No benchmark
questions are removed from the screen.

Each donor also needs a verified isomorphic canary pair for each task.
Compare the mean log probabilities of the lowest 20% of tokens under
the same native instruction. For each arm and task separately, exclude that cell when any input
donor has a gap of at least two nats. Apply this to selection donors as
well as donors that contribute to the final update. The shared canary register specifies one public index, the prompt
digest and a reversible identifier or name substitution per task. These
indices are for screening only. Exclude them from both scoring splits.
A prompt screen cannot establish donor eligibility.

## Question identity

Keep the open IDs fixed. The paired [register](split.json) uses
zero-based positions within each original subtask. The confirmation
draw visits the frozen source order, including the seed-42 contest
shuffle. Cap each subtask at its original open size. Reject canaries,
every MATH-500 problem in Minerva, and matches against all 584 historical,
336 open and 330 retired confirmation items. Apply the original instance
rules only to benchmark comparisons. Require zero exact, eight-word,
eight-token under each of three tokenizers, 50-character and normalized
syntax overlaps, with maximum MiniLM cosine below 0.85. For MBPP+ also
check the complete release prompts against earlier release prompts.

Screen raw questions against worked examples, development prose,
both active retention banks and the spent retention prompts and prose.
Require zero overlap and both lexical and MiniLM cosines below 0.50.
The [audit](results/confirmation_audit.json) records counts, exclusions
and maxima. For BigCodeBench-Hard first exclude failures of the upstream
network-blocked ground-truth check. Require all selected references to
pass a separate check in that image. Retain exact pass@1 from individual
statuses and reject summary differences above 0.001.

The resulting 293 questions include 60 BBH and one AIME 2024 item.
No clean LiveCodeBench or AIME 2025 question remains. Omit both from
confirmation and compute stock floors only for positive sample sizes.

## Scoring and custody

Measure both stock checkpoints first. Require at least 25% on BBH, 20%
on MATH-500, 10% on MMLU-Pro and 15% each on MuSR, IFEval, HumanEval+
and MBPP+. Allow zero on either AIME year, LiveCodeBench, BigCodeBench-Hard
and Minerva. All cells still require complete upstream evidence. These
rules were revised after the earlier stock observations. Historical
overlapping slices remain diagnostic only.

Reuse the original BBH and MuSR item logs for the selected positions.
Use strict prompt accuracy on IFEval. Bind Minerva's built-in
`math_verify` as the primary metric on both splits. Retain the upstream
`exact_match` item vector for diagnostics. This choice followed the stock
runs and preceded all edited-arm scores. The literal answer format can
miss mathematically correct responses. The upstream group, native chat
template, few-shot settings and 2,048-token generation budget are fixed
across models. Use datasets 4.8.5 for IFEval. LightEval 0.13.0 uses
xxhash 3.5.0, a private verified checkpoint copy, and the original task
configuration filtered by question digest before the seed-42 shuffle.
Use the official EvalPlus and BigCodeBench subset overrides. For their
slow tokenizers, verify that the stock vocabulary and the exported fast
tokenizer's embedded vocabulary agree entry for entry. Supply the missing
`vocab.json` only in a separately verified private copy. Keep every
persistent checkpoint immutable. Score code
on network-disabled workers with read-only checkpoints. Require the
BigCodeBench reference solutions to pass. LiveCodeBench uses release v6
and the pinned code-generation evaluator.

The local champion selects the highest mean likelihood over 64 selection
trajectories from the three small donors. The R1-only arm fits the R1
trace. The champion and global convex ablations use the three small
donors plus R1, selecting one or averaging all four. The compiled
blueprint adds the 72B minus 32B log likelihood contrast to the selected
trace. All blueprints use the same four sweeps. When both selectors
choose the same donor and the checkpoint inventories match byte for byte,
reuse scores on the intersection of eligible tasks. Require identical
rollout and perplexity evidence and preserve each selection roster. Score all eligible cells
even after a failed calibration. Preserve the verdict for confirmation.
The seven full-model comparisons use the pinned mergekit YAML files.

Compare each candidate with 1.5B stock on matched items using 2,000
paired bootstrap draws and a two-sided exact sign test excluding ties.
Report accuracy per billion stored parameters including padded channels.
Calibration uses 64 separate natural-stop rollouts and disjoint prose
for perplexity. Require perplexity ratio at most 1.005, no increase in
repeated four-grams, and at least 50% natural completions with a drop
of at most one percentage point from stock.

## Confirmation and replay

Confirmation requires separate authorization and an atomic claim. Reload
the persisted lock and verify the claim, owner, approval, binding and
checkpoint inventory before accessing any reserved items. Development
offers read-only inspection of confirmation state.

For each stock checkpoint and task, let p be the measured open accuracy
and n the actual reserved count. The confirmation floor is zero through
four open successes, or for a zero-floor hard task with n at most 16.
Otherwise use `max(0, min(0.65*p, p - 3.5*sqrt(p*(1-p)/n)))`. No threshold
guarantees zero false alarms.

### Execution

A human approver issues a lowercase RFC 4122 UUIDv4 prefixed with
`human:`. In the independent Modal Dict `muat-blueprint-independent-approvals`,
the approver records the SHA-256 of the exact ASCII token under the tuple
of the study reservation key, development manifest SHA-256 and scorer
binding SHA-256. The active reservation key ends in `:confirmed_panel:stage2`.
Use `confirmed_panel/stage2` relative to the development root for
custody. Leave the spent reservation and its files intact.
The runner never creates or updates this entry.
`python stage2_cli.py confirm` prompts for the token without echoing it.
The detached coordinator binds its Modal input and function call IDs to
the claim. An atomic insert at the execution key consumes the claim before
any scoring worker starts. A second exclusive file on the study Volume
records the execution. Failure after consumption burns the authorization.
No function retries. No approval token is included in the export.

All workers use read-only checkpoint mounts and rehash the models before
and after use. Each arm groups the two likelihood tasks on Hugging Face
and the other three lm_eval tasks on vLLM. LightEval selects by digest
from the pinned source and checks each shuffled question against its log.
Code workers have no network access and transfer artifacts through a
separate Volume. The coordinator preserves raw logs and receipts under
`confirmed_panel/confirmation_evidence` by coordinator call, arm and worker call. It
reconstructs pass@1 from individual outcomes. A rounded display never
replaces the exact score.

### Held-out retention

Use four passages and 64 short writing prompts from the
[retention bank](retention_bank.py), crossing eight forms with eight
topics. Preserve indices 513 through 576. Retire the earlier four
passages and all worked-generator prompts at indices 449 through 512.
Compute perplexity from the mean log probability over all predicted
passage tokens. Generate greedily to the first native EOS or 2,048 tokens.
Count natural stops and average each continuation's fraction of repeated
token four-grams before EOS. Preserve the passage token IDs, log
probabilities and continuation IDs. Reuse the identical champion trace.
Following the shared retention rule, require a perplexity ratio at most
1.010, at most a 0.005 increase in repetition, at least half of rollouts
ending naturally and at most a one percentage point drop in completions.
A failed calibration still vetoes the combined verdict.

### Export

After authorized confirmation, independently commit the SHA-256 of the
canonical JSON map from each export filename to its SHA-256 in
`heldout_commitment.sha256`. The export in `results/stage2` contains
`claim.json`, `lock.json`, `execution.json` and `measurements.json`.
`python stage2_cli.py export` checks the independent registry commitment
before copying the files. The measurements file binds stage 2,
the claim digest, checkpoint inventory, eligibility, original calibration
verdicts, held-out measurements under `heldout` and retention evidence
under `G_heldout`. Run `python -S score_frozen.py` without flags. Replay checks
the development binding first, then the export, custody fields, item
alignment, stock chronology, sampling margins and paired statistics.
Only successful confirmation replay prints `Held-out replay verified.`.
