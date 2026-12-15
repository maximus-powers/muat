# Study 0.5.3 | Six-step probe KL and answer loss

This development freeze covers 16 training adapters and four validation
variants in each panel. All 16 held-out teachers and their answer banks
remain closed. The primary contrast subtracts finite-secant linear ridge
from refined finite-secant ridge at mass cap 1.0, separately in each panel.

## Validation results

Each entry gives mean grouped probe KL / mean answer NLL in nats per byte.
Lower is better for both. Each variant has equal weight. The same four
variants selected the refinement schedule, so these are development estimates.

| Panel | Cap | Finite linear | Finite refined | Tangent linear | Tangent refined |
| --- | ---: | ---: | ---: | ---: | ---: |
| Disjoint | 1.0 | 1.66369 / 1.63057 | 1.64979 / 1.66562 | 1.66120 / 1.62789 | 1.66101 / 1.62943 |
| Disjoint | 1.5 | 1.66369 / 1.63057 | 1.64979 / 1.66562 | 1.66120 / 1.62789 | 1.66101 / 1.62943 |
| Compositional | 1.0 | 1.61464 / 2.58991 | 1.27752 / 2.19847 | 2.32661 / 2.18962 | 2.19188 / 2.14468 |
| Compositional | 1.5 | 1.64769 / 2.56251 | 1.30197 / 2.20626 | 2.32661 / 2.18962 | 2.19188 / 2.14468 |

Base scored 1.66369 / 1.63057 on disjoint variants and 2.63037 / 2.79225
on compositional variants. The primary contrast reduced probe KL in both
panels. Answer loss rose by 0.03505 on disjoint variants and fell by
0.39144 on compositional variants. The gate guarantees only a probe KL
comparison on the assigned signal. It gives no guarantee about answers.

## Matched dictionaries

The finite columns reproduce study 0.5.2 at revision `ad6e2056`. They
subtract the Base log probabilities from those of each full scaled BA
operator. Both caps reproduced every historical six-step linear validation
KL exactly. The tangent columns differentiate the same grouped log
probabilities at zero with forward-mode automatic differentiation.
Both use 64 fixed Base continuations, six positions each, 32 active tokens
selected from Base and training predictions, and one residual mass bin.
Both divide squared error by 12,672 and use ridge penalties 0.0001 for
disjoint variants and 10 for compositional variants.

The centered-difference check uses the Frobenius norm of the error divided
by the exact column norm. A training-only step sweep showed cancellation
at small steps in float32. At a fixed step of 0.001 the mean and largest
errors were 2.420% and 6.002%. A first-order perturbation norm of 16 also
showed curvature error on a training column. Using a common norm of 6
(step 6 divided by the column norm) gave 0.525% and 0.745% across all
32 columns, below the 1% threshold. The dictionary always uses exact JVPs.

## Refinement and selection

Keep the four largest positive weights, or all positives if fewer, adjustable.
Break ties by descending normalized column inner product with the observed
shift and then ascending column index. Reserve the full fixed tail mass.
Each sweep compares feasible clipped decreases and increases from the
same center and takes the best strict reduction in actual KL plus the
squared coefficient norm times mu. Skip unchanged trials. The forward
count includes the start and excludes the shared cached Base. Seconds
measure the search including operator mixing, excluding the ridge solve.

Both panels chose mu 0 and steps 0.125 then 0.03125, with at most 16
proposal forwards plus the start. The grid crossed mu in {0, 0.1} with
one or both steps. Selection minimizes mean gated own KL over four
variants, both dictionaries and both caps. The first grid entry wins
ties. The two longer schedules tied on the compositional panel. Validation
answers and controls play no role in selection.

Keep the start unless unpenalized KL improves by more than 1e-12. Emit
Base unless the winner improves on Base by more than 1e-12. MeanProbe
uses the arithmetic mean of training probabilities. ShuffledProbe uses
the next unit cyclically at the same replicate. Each control runs its own
solver, search and gates. The validation manifests retain all candidate
weights, gate decisions, costs and per-variant results.

## Reproduction and the closed evaluation

Use the repository Python environment with the root, the weight-decoding
source directory and the numbered domain on PYTHONPATH. From this directory
run `python -B run_dev.py` then `python -B freeze.py` in a separate copy with
an empty results directory and the pinned Git history available. Outputs
use exclusive creation. Wall times and their enclosing file digests vary.
To verify the existing freeze without fitting models, run
`python -B -c 'from freeze import verify; verify()'`.

Only after approval, the separate entry point `emit_and_score_frozen_v4.py`
accepts `--emit-only`. It verifies the committed freeze, writes a single-use
start marker, and emits both panels before any evaluation answer generation.
Commit the marker and emissions manifest together. The separate
`--score-committed-emissions` invocation verifies the committed bytes and
reconstructed operators for both panels before generating answers. It
averages replicates a and b within unit and then the four units equally.
Neither stage ran on real evaluation data in this pass.
