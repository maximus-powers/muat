# Public benchmark protocol

The eleventh suite is Big-Bench Hard from Open LLM Leaderboard v2.
The earlier GPQA Diamond request returned HTTP 403 because
`Idavidrein/gpqa` requires click-through access. The replacement uses
the public `SaylorTwift/bbh` test files and the unmodified
`leaderboard_bbh` group in `lm_eval` 0.4.13. That version lists 24
subtasks. Keep all 24, the three supplied examples per task, normalized
multiple-choice accuracy and the upstream weighting by item count.

The other suites are LiveCodeBench, HumanEval+, MBPP+, BigCodeBench-Hard,
MATH-500, AIME, Minerva-Math, MMLU-Pro, MuSR and IFEval. AIME 2024 and
2025 have separate task records. This gives 12 records for 11 suites.
The screen reads public prompt fields, without running a scorer or
constructing a confirmation split.

## Admission

Compare the worked examples with each prompt. Reject exact matches, shared
8 to 13 word spans, shared 10 to 13 token spans, 50-character matches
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
the same native instruction. Quarantine a donor if any gap exceeds two
nats. The shared canary register specifies one public index, the prompt
digest and a reversible identifier or name substitution per task. These
indices are for screening only. Exclude them from both scoring splits.
A prompt screen cannot establish donor eligibility.

## Scoring and custody

Before scoring, bind disjoint open items, cached task versions, complete
checkpoint hashes and published floors for each stock model. Run stock
first and stop if any floor fails. Use isolated work directories and
preserve original receipts and per-item scores. Compare matched items
with 2,000 paired bootstrap draws and a two-sided exact sign test that
excludes ties. Check 64 natural completions, token four-gram repetition
and perplexity on separate prose before admitting a candidate.

The open stock check uses zero-based positions 1 through 8 within each
of the 24 BBH and three MuSR subtasks, and 1 through 8 on IFEval. The
BBH canary occupies position 0 of the five-object tracking task. The
other two canaries also fall outside these ranges. Keep the upstream
sample logs, require the exact selected indices and compare arms using
the document hash. IFEval uses strict prompt accuracy. Its dataset
requires a reader that supports the Json feature. The first attempt
stopped before inference on datasets 3.6.0. The successful run used
datasets 4.8.5 with the same task, model and item indices.

Use Git and xxhash 3.5.0 in the LightEval image. Version 4.1.0 of
xxhash rejected strings in the upstream details logger. Use a private
verified checkpoint copy to isolate the cache, bfloat16, batch size one
and a 4,096-token context on the L4.

LightEval 0.13.0 shuffles documents using seed 42. Use the first eight
documents of the resulting order with a 2,048-token generation budget.
For AIME the zero-based source indices are 19, 14, 10, 26, 22, 6, 5 and
12. This excludes the screening canary at position 0. A zero on either
AIME year fails the nonzero stock requirement.

The same-size champion control excludes donors that exceeded the Min-K
limit. It selects the highest mean on the 64 selection trajectories and
fits to that donor alone. It has no frontier contrast. The four prose
passages used for perplexity are separate from the 64 generation prompts.

A freeze requires complete open evidence. Confirmation needs separate
authorization and an atomic claim. After committing the lock, reload the
volume, compare the claim, owner, authorization and binding, then verify
the persisted shards before accessing reserved items. Development exposes
only a read-only custody check.

## Confirmation margins and replay

Keep the published development floors separate. For each stock model
and task, use the same item count on both splits. Given open accuracy
`p` and count `n`, set the confirmation floor to zero through 24 items.
For larger samples use `max(0, min(0.65*p, p - 3.5*sqrt(p*(1-p)/n)))`.
A zero floor still requires complete, disjoint per-item observations.
No threshold guarantees a zero false-alarm probability.

After authorized confirmation, independently commit the SHA-256 of the
canonical JSON map from each export filename to its SHA-256 in
`heldout_commitment.sha256`. The export in `results/stage2` contains
`claim.json`, `lock.json` and `measurements.json`. The last binds stage 2,
the claim digest, checkpoint inventory and held-out measurements under
`heldout`. Run `python -S score_frozen.py` without flags. Replay checks
the development binding first, then the export, custody fields, item
alignment, stock chronology, sampling margins and paired statistics.
Only successful confirmation replay prints `Held-out replay verified.`.
