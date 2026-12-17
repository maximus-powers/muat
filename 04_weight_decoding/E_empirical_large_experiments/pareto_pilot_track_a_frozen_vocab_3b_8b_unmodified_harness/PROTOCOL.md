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
before MMLU-Pro. A replacement generator uses ring-buffer and sensor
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

A freeze requires complete open evidence. Confirmation needs separate
authorization and an atomic claim. After committing the lock, reload the
volume, compare the claim, owner, authorization and binding, then verify
the persisted shards before accessing reserved items. Development exposes
only a read-only custody check.
