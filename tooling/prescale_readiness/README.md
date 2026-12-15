# Pre-scale readiness

Use these checks before committing to a larger experiment. Freeze the target
metric, tolerances, family labels, lineage metadata, candidate penalties and
resource limits first. Fit panel designs on an independent selection cohort
or inside each training fold. Reusing held-out targets for panel selection
invalidates the transfer test.

## Run from the repository root

The commands use NumPy and CPU PyTorch. No training data or network is needed.
Each diagnostic takes a JSON object of keyword arguments or `-` for stdin.

```sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export VECLIB_MAXIMUM_THREADS=4 OPENBLAS_NUM_THREADS=4
python -m tooling.prescale_readiness --help
python -m tooling.prescale_readiness separation \
  '{"delta":[[0,3],[3,0]],"panel":[[0,0],[0,0]],"eps":1}'
python -m tooling.prescale_readiness ball \
  '{"observation":[[-1],[1]],"target":[[-1],[1]],"rank":1}'
python -m tooling.prescale_readiness witness
python -m tooling.prescale_readiness samples '{"d_eff":8,"eps":0.1}'
python -m tooling.prescale_readiness scorecard \
  --output-dir tooling/prescale_readiness
```

Without an output directory, the scorecard writes only to stdout. It verifies
the SHA-256 of both original summaries before reading their metrics. Output
requires 25 GiB free on the project state and destination volumes.

## 1. Can the observations separate the targets?

[Paper 1 (6676e5fe), Proposition 1][pairs] concerns recovery from pairs.
For a compact task family with continuous observations and targets in
continuous vector-valued functions on compact inputs, the paper uses the
supremum norm over inputs and coordinates. For other target metrics, use the
pair inequality as a necessary condition. A finite panel only tests the
supplied pairs.

`separation(delta, eps, panel=..., tol=0)` takes symmetric distance matrices.
Alternatively, supply `features` shaped (subjects, probes, coordinates).
Their concatenated Euclidean distance defines the panel metric. To avoid
underflow or overflow when squaring, divide each nonzero difference vector
by its largest absolute coordinate, then rescale its norm.

For pairs with target gap above 2 eps, a panel distance at or below `tol`
records a violation and gives infinite sensitivity. Only a zero distance
counts as an exact collision. Otherwise, divide each excess gap by the
actual panel distance and take the maximum. An empty set gives zero.
If a quotient overflows, `numeric_overflow` is true and `violations` is
empty. Both kinds of infinity appear as `"inf"` in JSON.

`panels` calls `probe_subsets(features, delta=None, eps=0, ridge=1)` with
keyword arguments. It returns nested zero-based prefixes of feasible sizes
16, 32, 64, 128 and 256. Greedy selection maximizes minimum accumulated
squared distance over relevant pairs, breaking ties by total gain then
index. Without target distances every pair counts. The second design sums
the diagonal of Xᵀ(XXᵀ + ridge I)⁻¹X within each probe after centering X.
These block allocation scores are empirical diagnostics. The greedy design
stores one value per probe and unordered pair.

## 2. Which constraint sets the error floor?

[Paper 1 (6676e5fe), Section 6, Theorem 2][ball] assumes linear observations
and targets on the Euclidean unit ball, a continuous code of width r and a
continuous realization into a fixed subspace. The code is the only task
input. Under those hypotheses the optimal uniform error is the maximum of
the observation, receiver and code terms.

Pass centered, matched-unit matrices A and B with subjects in rows to
`ball_bounds(observation, target, rank, receiver=None)`. The operators are
Aᵀ and Bᵀ. The optional receiver matrix V has one row per target coordinate.

| Output | Meaning |
| --- | --- |
| `kernel_floor` | ‖Bᵀ(I - UUᵀ)‖₂ for the numerical column space of A |
| `truncated_observation` | Same residual after discarding modes ≤ τ |
| `receiver_floor` | ‖(I - VV⁺)Bᵀ‖₂, omitted constraint if V is absent |
| `rank_tail` | Singular value r+1 of Bᵀ, zero past the spectrum |

The exact kernel expression uses numerical rank with cutoff
max(shape) times float64 epsilon times the top singular value. Each positive
τ is 0.001, 0.01 or 0.1 times the largest singular value of A. These floors
describe truncated observations only. They never enter `dominant`, which
retains ties above rounding noise. Sampled networks need not realize every
signed mixture in this ball.

## 3. Can interpolation fail inside a triangle?

Call `triangle_jump(weights, realize, targets=None)` in Python with one flat
weight vector per row and a deterministic function returning behavior on
fixed inputs. Targets default to vertex behaviors. For each edge midpoint
and triple barycenter, compute the Euclidean discrepancy between the output
at mean weights and the mean target. The Simplex Triangle Jump Ratio is the
largest, over triples, of center error divided by that triple's largest
edge error. A zero denominator gives infinity for positive error and zero
otherwise. All triples are evaluated, so use small panels.

The `witness` command permutes a GroupNorm MLP's hidden units and readout
together. Equivalent endpoints average to a constant predictor. A separate
three-cycle compares edge and center errors. These are empirical diagnostics
of one interpolation rule. They cannot rule out another continuous selection.

`samples` contrasts two questions. A uniform grid of ceil(1/eps)^d_eff cells
covers the unit cube in the maximum norm. For simultaneous estimation of
d_eff means of [0,1] variables on independent draws, Hoeffding's inequality
and a union bound give ceil(log(2 d_eff / failure) / (2 eps²)) draws.
The default failure probability is 0.05. Mean estimation does not guarantee
uniform recovery.

## 4. Does the result transfer, and which intervention mattered?

- `transfer` calls `grouped_transfer(features, targets, families, parents)`.
  Supply at least three families and integer or string labels. A lineage
  crossing families is rejected. Each outer fold holds out one family.
  Inner family folds select the ridge penalty by pooled squared error.
  Every fit standardizes features on its training rows and includes an
  unpenalized intercept. Grouped R² is one minus total held-out SSE divided
  by SSE against each training fold's target mean. Constant targets fail.
- Exchange entire equal-size lineages within optional predeclared `strata`.
  Align within-lineage row order before testing. Singleton buckets stay
  fixed. Exchangeability must be scientifically defensible. Each permutation
  repeats penalty selection. Ties count as hits. The gate requires R² > 0
  and (1 + hits)/(1 + permutations) < 0.01. Defaults are 999 draws and seed 0.
- `gap` takes aligned `decoder` and `emulator` task losses. Match observations,
  evaluation rows and training budgets. The Weight-Bottleneck Gap is their
  mean paired difference with a percentile 95% interval from 10,000 task
  resamples. Positive values favor the conditional emulator. This empirical
  diagnostic cannot by itself identify a causal mechanism.
- `loeo` takes `before`, `after`, `without` and `desired` class labels. Row i
  of `without` removes only edit i and column i scores request i. Attribute a
  flip only if the base misses, the full batch hits and omission makes the
  request miss. Hold all other conditions fixed. This tests necessity in
  that batch and allows interactions.

## 5. Will the run fit?

`resources` accepts `receipts` with positive `scale`, `peak_bytes` and
`throughput` plus `target`, `memory_limit` and `min_throughput`. Use common
hardware, workload, batch size and units. Fit separate affine least-squares
models of peak bytes and seconds per unit against scale. At least two
distinct scales are needed. A null limit leaves that comparison unscored.
Keep memory measures separate when allocation counters can overlap.

The [Wave-0 scorecard](wave0_retrospective_scorecard.md) uses the original
512-probe scores and representative permutation tests. Its retrospective
Split 2 check compares the functional decoder selected by validation KL
with zero weights on unseen classes. The original studies retain their own
decision rules. In the synthetic resource backtest, fitting five smaller
capacities overestimated peak RSS at 256 million parameters by about 29%.
Recheck extrapolations with a measured pilot before allocating resources.

[pairs]: https://github.com/maximus-powers/muat/blob/6676e5fe6d032ef2833d8040226e1f5b98159300/05_papers/paper1_muat/recovery.tex
[ball]: https://github.com/maximus-powers/muat/blob/6676e5fe6d032ef2833d8040226e1f5b98159300/05_papers/paper1_muat/sizing.tex
