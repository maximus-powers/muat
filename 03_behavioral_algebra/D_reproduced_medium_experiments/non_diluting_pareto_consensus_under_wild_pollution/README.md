# Can a router keep the strongest donor under heavy pollution?

This is a synthetic stress test. All numbers in [the open report](results/validation_report.md)
come from development data. They describe simulated emissions, with no inference
about the prevalence of faulty uploads or measured behavior of public models.

## Which evidence reaches the router?

Each split has 120 independent generator seeds. Each family shares difficulty
across six four-choice questions about Python, SQL, arithmetic, registers,
logic and function composition. One item per domain comes from each seed.
The templates recur. Different keys separate probe, fit and query prompts.
Only the simulator sees the solution while drawing responses from a noisy
ability model with correlated distractors. Divide simulated continuation log
likelihood by answer byte length before normalizing over the four options.

The same 100 black boxes answer all three splits within a regime. Ten are
genuine. A has a nominal 70% generalist and B has six disjoint specialists.
The rest include a mediocre parent and 20 spherical interpolations, ten
rounded twins with at most 1.1% multiplicative jitter, 36 hot weak models,
five repetitive, five constant, five nearly uniform and eight sharply
confident wrong models. A new authorized evaluation would draw a new
roster, independent task seeds and a new atlas after claiming the run.

Fit six spherical clusters from hashed prompt trigrams on probe alone with
the behavioral-algebra package. Route from prompt bytes without tags.
Reject invalid distributions, mean repeated character four-gram fraction
above 0.5, entropy within 0.00001 nats of the maximum or an option occupying
at least 98% of probe responses. Use connected components below 0.002
cosine distance on concatenated probe CLR vectors. Keep the earliest roster
entry in each component. Both panels retain 55 representatives from 85
admissions. In particular all 21 related merges share one representative.

Within each cluster use five family folds. Fixed donor predictions require
no fit. Rank them by the fifth percentile of 1,000 family bootstrap totals.
Fit the probability simplex on four folds by minimizing log loss with four
Frank-Wolfe updates and line search in steps of 1/32. Use the remaining fold
for paired correctness. Pool all five excluded folds and bootstrap family
differences against the selected vertex. Only a strictly positive fifth
percentile permits the full-fit mixture. A tie returns a unit vertex.
This selection heuristic gives no distribution-free guarantee.

## Comparators and frozen tests

The prior reproduces the cluster-only logit pool in
[the earlier fusion experiment](../../E_empirical_large_experiments/generalist_manifold_denoising_and_fusion/constructors.py)
at repository revision a9aedb83f3997bebfce64ea65a6f3dd9d82ae387.
It uses smoothed correctness p, variance v and weights proportional to
exp(12 times (p - 1.645 sqrt(v))) / v on all donors. It shares the new
six probe clusters in place of the earlier twelve. Uniform and inverse
entropy average probabilities across the original roster. Removing the
quotient retains quarantine. Removing fallback retains the quotient.
The fixed leader maximizes pooled fit accuracy. Reselect the oracle among
all 100 donors on every resample, including twins and decoys.

Draw 10,000 whole families with replacement in sets of 120, keeping methods
paired. Take the 100th smallest gain across draws for each one-sided lower
bound (0.05 divided across five tests). A requires a nonnegative point gain
over the oracle and a lower bound above -0.005, plus strictly positive lower
bounds against the prior and inverse entropy. B requires gain at least 0.03
over the oracle with lower bound above zero. Other comparisons are descriptive.
All six clusters in both open regimes kept their vertices. Removing the
quotient gave the same accuracy. The measurements isolate a fallback benefit
in A and specialist routing in B. They do not demonstrate a mixture benefit.

## Atlas

Use 64 four-option CLR blocks. The 12 leading lineages split 128,000 entries
by rank to the power -1.05. The other 188 share 32,000, including 15% wild
outliers within this tail. Correlated sub-branches share a parent and part of
a sibling direction. Approximately 1% of adaptations stay near a parent.
About 4% of exports are exact copies. Compute population skewness of top-ten
occurrence counts over all 160,000 entries including zeros. The control uses
independent isotropic Gaussian draws in the same CLR subspace.

Build a centered cosine HNSW graph on distinct exports. Retrieve 768 candidates
with search width 1,300. When none of the first 16 reaches raw cosine 0.45,
expand to 8,192 with width 12,288. Expand twins and sort original cosines
exactly. Compare IDs to exhaustive inner product search. The raw control
uses the same graph degree and default search width without centering,
deduplication, expansion or rescoring. Latency includes transformation,
search and reranking per single-threaded request. It excludes graph building,
loading and reference scoring. The slow path matters. The open 99th percentile
was about 67 ms. Parallel graph construction and hardware timing vary.

C requires recall at least 0.99, adjusted lower bound at least 0.985 and
median below 5 ms. Bootstrap 1,000 independent query rows 10,000 times,
keeping the ten matches together. Report the same lower rank as above.

## Development history and replay

The initial atlas had 1.37 times the control skew. Light adaptations raised
this to 3.36 times. Recall was 0.9854 and then 0.9898 with wider fixed search.
Low-similarity expansion addresses the rare outliers. Initial synchronized
decoys reduced prior accuracy to 26.67%. Independent wrong choices and
less confident merges raised this to 62.22%. Replacing twelve of twenty
decoys with weak hot models gave the current pollution mix. These choices
used open results. The study has no confirmatory observations yet.

Use Python 3.12, Modal 1.7.0, CPU torch 2.8.0, numpy 2.2.6, faiss-cpu 1.11.0,
pytest and an editable install of ../../behavioral-algebra. Set OMP_NUM_THREADS
and OPENBLAS_NUM_THREADS to 1. Run these checks from this directory.

```sh
python -S score_frozen.py
pytest -q
ruff check .
mypy --strict .
python stage2_scorer/evaluate_heldout.py preflight
```

The portable check hashes sources and frozen inputs, regenerates both panels
with recorded cluster assignments, verifies exact selected dyadic weights,
integer correctness and bootstrap bounds, and scores the recorded timing
and hit traces. Mounted preflight also recomputes package assignments, checks
volume hashes and reads the claim, lock and export counts. It writes nothing.
The archive test builds a temporary synthetic replay from open rows alone.

Only in a separate development copy, run the scorer's scratch mode followed
by python freeze.py to regenerate open artifacts. This replaces the freeze.
The three large NPY files live in the study's open directory on
muat-refinement-vol. Keep the original validation trace for timing comparisons.

Stage 2 requires separate explicit human approval and the exact binding
digest. A successful atomic claim is consumed even if later processing fails.
The scorer commits the exclusive lock before drawing fresh seeds, commits
the exports and verifies them in a separate reader. Replay authorized exports
with python -S score_frozen.py replay --verify. Never delete or retry a claim.
