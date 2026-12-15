# Study 0.5.3 | Six-step probe KL and answer loss

Refining the finite-secant weights lowered six-step probe KL on both
panels. Answer loss rose by **0.088454 nats per byte** on disjoint tasks
and fell by **0.283083** on compositional tasks. These are paired
exploratory follow-ups on the panels used in study 0.5.2 (3B-v3).
Each panel has only four units. The results describe these units and
do not establish a general benefit from refinement.

## Primary answer contrast

The frozen contrast is OwnProbe at cap 1.0, FiniteSecant Top4Refined
minus FiniteSecant Linear. Average seeds a and b within each unit,
then weight the four unit means equally within each panel. Negative
differences favor refinement. Differences use unrounded values.

| Panel | Unit | Linear | Top4Refined | Difference |
| --- | --- | ---: | ---: | ---: |
| Disjoint | `csv_transform` | 2.484033 | 2.484033 | +0.000000 |
| Disjoint | `key_value_lookup` | 2.040074 | 2.040074 | +0.000000 |
| Disjoint | `logic_modus_ponens` | 2.015545 | 2.371980 | +0.356435 |
| Disjoint | `unit_conversion` | 2.022386 | 2.019769 | -0.002618 |
| Disjoint | **Mean** | 2.140510 | 2.228964 | **+0.088454** |
| Compositional | `S0+S4` | 2.780902 | 2.536743 | -0.244160 |
| Compositional | `S1+S5` | 4.347896 | 3.291404 | -1.056492 |
| Compositional | `S2+S6` | 2.463802 | 2.593397 | +0.129595 |
| Compositional | `S3+S7` | 2.210464 | 2.249189 | +0.038725 |
| Compositional | **Mean** | 2.950766 | 2.667683 | **-0.283083** |

Most of the disjoint increase came from `logic_modus_ponens`. Two
compositional units improved and two worsened. The drop on `S1+S5`
accounts for most of the mean improvement.

## Answer scores

Finite and Tangent denote FiniteSecant and TangentJ0. Refined denotes
Top4Refined. The same unit weighting applies to all metrics and controls.
MeanProbe uses the training mean. ShuffledProbe uses the next unit in
roster order, cycling back to the first and matching a to a and b to b.
Each operator is scored on the recipient's answers.

### Answer NLL in nats per byte

Lower is better. Base scored 2.519686 on disjoint tasks and 2.815157
on compositional tasks.

| Panel | Signal | Cap | Finite linear | Finite refined | Tangent linear | Tangent refined |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Disjoint | OwnProbe | 1.0 | 2.140510 | 2.228964 | 2.350293 | 2.237951 |
| Disjoint | OwnProbe | 1.5 | 2.140510 | 2.228964 | 2.350293 | 2.237951 |
| Disjoint | MeanProbe | 1.0 | 2.519686 | 2.519686 | 2.519686 | 2.519686 |
| Disjoint | MeanProbe | 1.5 | 2.519686 | 2.519686 | 2.519686 | 2.519686 |
| Disjoint | ShuffledProbe | 1.0 | 2.480309 | 2.291403 | 2.536336 | 2.526654 |
| Disjoint | ShuffledProbe | 1.5 | 2.480309 | 2.291403 | 2.536336 | 2.526654 |
| Compositional | OwnProbe | 1.0 | 2.950766 | 2.667683 | 2.815157 | 2.815157 |
| Compositional | OwnProbe | 1.5 | 2.951806 | 2.679010 | 2.815157 | 2.815157 |
| Compositional | MeanProbe | 1.0 | 2.815157 | 4.912803 | 2.815157 | 5.449188 |
| Compositional | MeanProbe | 1.5 | 2.815157 | 2.815157 | 2.815157 | 2.815157 |
| Compositional | ShuffledProbe | 1.0 | 4.458622 | 4.161761 | 2.815157 | 2.815157 |
| Compositional | ShuffledProbe | 1.5 | 4.463710 | 4.188869 | 2.815157 | 2.815157 |

### Token accuracy

Higher is better. Base scored 37.240% on disjoint tasks and 18.720%
on compositional tasks.

| Panel | Signal | Cap | Finite linear | Finite refined | Tangent linear | Tangent refined |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Disjoint | OwnProbe | 1.0 | 37.597% | 37.418% | 37.240% | 37.240% |
| Disjoint | OwnProbe | 1.5 | 37.597% | 37.418% | 37.240% | 37.240% |
| Disjoint | MeanProbe | 1.0 | 37.240% | 37.240% | 37.240% | 37.240% |
| Disjoint | MeanProbe | 1.5 | 37.240% | 37.240% | 37.240% | 37.240% |
| Disjoint | ShuffledProbe | 1.0 | 37.044% | 37.028% | 37.044% | 36.849% |
| Disjoint | ShuffledProbe | 1.5 | 37.044% | 37.028% | 37.044% | 36.849% |
| Compositional | OwnProbe | 1.0 | 30.538% | 36.383% | 18.720% | 18.720% |
| Compositional | OwnProbe | 1.5 | 30.538% | 36.076% | 18.720% | 18.720% |
| Compositional | MeanProbe | 1.0 | 18.720% | 22.506% | 18.720% | 19.058% |
| Compositional | MeanProbe | 1.5 | 18.720% | 18.720% | 18.720% | 18.720% |
| Compositional | ShuffledProbe | 1.0 | 16.772% | 19.818% | 18.720% | 18.720% |
| Compositional | ShuffledProbe | 1.5 | 16.772% | 19.818% | 18.720% | 18.720% |

### Whole-answer exact accuracy

Every arm, including Base, scored 0% on every variant. In the compositional
panel, both OwnProbe tangent methods returned Base for all eight variants
at both caps. Their identical answer scores reflect abstention.

## Six-step grouped probe KL

This metric measures fit to the assigned probe distribution before answer
scoring. Lower is better. The Base KL for OwnProbe and ShuffledProbe was
0.782439 on disjoint tasks and 2.033501 on compositional tasks. Against
MeanProbe the corresponding values were 11.530329 and 8.920959.
Shuffling permutes the targets, so the mean KL matches OwnProbe even
when answer scores differ. The gate only checks KL on the assigned signal.

| Panel | Signal | Cap | Finite linear | Finite refined | Tangent linear | Tangent refined |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Disjoint | OwnProbe | 1.0 | 0.687049 | 0.624605 | 0.743569 | 0.714812 |
| Disjoint | OwnProbe | 1.5 | 0.687049 | 0.624605 | 0.743569 | 0.714812 |
| Disjoint | MeanProbe | 1.0 | 11.530329 | 11.530329 | 11.530329 | 11.530329 |
| Disjoint | MeanProbe | 1.5 | 11.530329 | 11.530329 | 11.530329 | 11.530329 |
| Disjoint | ShuffledProbe | 1.0 | 0.687049 | 0.624605 | 0.743569 | 0.714812 |
| Disjoint | ShuffledProbe | 1.5 | 0.687049 | 0.624605 | 0.743569 | 0.714812 |
| Compositional | OwnProbe | 1.0 | 1.255798 | 0.909641 | 2.033501 | 2.033501 |
| Compositional | OwnProbe | 1.5 | 1.255521 | 0.907410 | 2.033501 | 2.033501 |
| Compositional | MeanProbe | 1.0 | 8.920959 | 8.172739 | 8.920959 | 8.113452 |
| Compositional | MeanProbe | 1.5 | 8.920959 | 8.920959 | 8.920959 | 8.920959 |
| Compositional | ShuffledProbe | 1.0 | 1.255798 | 0.909641 | 2.033501 | 2.033501 |
| Compositional | ShuffledProbe | 1.5 | 1.255521 | 0.907410 | 2.033501 | 2.033501 |

## Reproduction checks against 3B-v3

At revision `ad6e2056`, the two six-step OwnProbe finite linear arms
used caps 1.0 and 1.5. The historical MeanProbe and ShuffledProbe
finite linear controls used cap 1.5. For each panel, all 40 comparisons
(five arms including Base on each of eight variants) matched exactly on
operator SHA-256, byte NLL, token accuracy and whole-answer exact accuracy.
All 32 non-Base comparisons per panel also matched on raw weights and
gated probe KL. Fit and answer digests and shuffled donors matched for
every variant. The new tangent and refinement arms have no 3B-v3 counterpart.

## Validation results

Each panel used 16 training adapters and four validation variants.
These four variants selected the refinement schedule, so the following
equal-weight means are development estimates. The two metrics have
separate tables.

### Six-step grouped probe KL

| Panel | Cap | Base | Finite linear | Finite refined | Tangent linear | Tangent refined |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Disjoint | 1.0 | 1.66369 | 1.66369 | 1.64979 | 1.66120 | 1.66101 |
| Disjoint | 1.5 | 1.66369 | 1.66369 | 1.64979 | 1.66120 | 1.66101 |
| Compositional | 1.0 | 2.63037 | 1.61464 | 1.27752 | 2.32661 | 2.19188 |
| Compositional | 1.5 | 2.63037 | 1.64769 | 1.30197 | 2.32661 | 2.19188 |

### Answer NLL in nats per byte

| Panel | Cap | Base | Finite linear | Finite refined | Tangent linear | Tangent refined |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Disjoint | 1.0 | 1.63057 | 1.63057 | 1.66562 | 1.62789 | 1.62943 |
| Disjoint | 1.5 | 1.63057 | 1.63057 | 1.66562 | 1.62789 | 1.62943 |
| Compositional | 1.0 | 2.79225 | 2.58991 | 2.19847 | 2.18962 | 2.14468 |
| Compositional | 1.5 | 2.79225 | 2.56251 | 2.20626 | 2.18962 | 2.14468 |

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
(step 6 divided by the column norm) gave 0.525% and 0.74484% across all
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

## Evaluation record

The development freeze precedes both evaluation stages. The CPU run used
four threads and assertions, with one invocation per stage and no retries.
`--emit-only` recorded the start and 400 operator entries before answer
generation. Commit `688e461bb37a8fd6535f26627c1f1fcbb0f26ca2` contains
both files. The score start binds that commit to the freeze, the emissions
digest and the UTC start time. `--score-committed-emissions` reconstructed
and checked both panels' operators before generating evaluation answers.

The [emissions manifest](results/emissions_v4_manifest.json) records
probe diagnostics and gates. The [disjoint](results/part1_v4_results.json)
and [compositional](results/compositional_v4_results.json) results contain
answer metrics by variant, unit and panel. From this directory, verify
the files with `shasum -a 256 -c SHA256SUMS`. With the repository root,
weight-decoding source directory and numbered domain on PYTHONPATH,
run `python -B -c 'from freeze import verify; verify()'` and
`python -B -m pytest -q tests`. The receipt test uses pytest's text
doctest format to preserve the frozen Python source list. The historical
checks require the pinned Git revision.

To reproduce development only, use a separate copy with an empty results
directory and the pinned Git history. Run `python -B run_dev.py` then
`python -B freeze.py`. Outputs use exclusive creation. Wall times and
their enclosing digests vary.
