# Checking a proposed panel before training

Run this from the repository root with Python 3.10 or newer. No training assets are needed.

```sh
python -m tooling.metrics.probe_design <<'JSON'
{"probes":[[0],[0.01]],"targets":[[0],[1]],"noise":0.005,"tolerance":0.1,"lipschitz":8}
JSON
```

Each row is one design case. Flatten its target values on the same evaluation coordinates. The unknown reading may vary independently by at most `noise` in every probe coordinate. Use fixed units for both matrices. Compare cases within a common request, or run each request separately when conditioning on it exactly.

The [calculation](probe_design.py) uses the maximum norm for both spaces. For target distance Δ, probe distance s and uncertainty η, the closest possible readings have distance `g = max(0, s − 2η)`. Every pair requires `Δ ≤ 2ε + Lg` for uniform error at most ε at slope L. The translated McShane–Whitney envelope in [Paper 1, Section 4.1](../../05_papers/paper1_muat/main.pdf) shows that these inequalities suffice for unrestricted behavioral prediction on the design.

| Probe rows | Noise | Observation error | Error at L = 8 | Least L at ε = 0.1 |
| --- | ---: | ---: | ---: | ---: |
| `[[0],[0.01]]` | 0 | 0 | 0.46 | 80 |
| `[[0],[0.01]]` | 0.005 | 0.5 | 0.5 | impossible |
| `[[0,0],[0.01,0.11]]` | 0.005 | 0 | 0.1 | 8 |

Numbers are emitted as exact rational strings. Each witness lists two zero-based row indices followed by the target coordinate. A zero bound needs no witness.

- `limiting_pair` shows where the error at the supplied slope comes from.
- `minimum_lipschitz_pair` explains the least required slope. When `minimum_lipschitz` is null, that witness identifies an overlap that makes the tolerance impossible at every slope. This can be a different pair.
- `required_probe_separation` gives the nominal gap a new coordinate must reach for the limiting pair at positive L. It equals `2η + (Δ − 2ε)/L` for a violation. In the example the required gap is `11/100`. Rerun the whole design after adding the column. A different pair may become limiting. This field is null on a pass or at L = 0, where only the target spread matters.

A failure rules out the stated uniform guarantee if the rows and noise boxes really belong to the problem. A pass establishes feasibility only for an unrestricted readout on the supplied design. Check the receiving architecture and continuity of the generated weights separately. The slope bounds the realized output as a function of the readings. A bound on the decoder alone needs a receiver bound too. Keep design and held-out evaluation separate. Sampling a few inputs can miss the worst case.

The calculation scans all pairs and uses exact decimal inputs. Use a design subset for large studies. Run `python -m pytest -q tooling/metrics/test_probe_design.py` for endpoint and enumeration tests.

## Finding the smallest feasible design

For the example above the second probe alone suffices. Enumerate subsets of distinct coverage patterns to prove the minimum for small catalogs.

```python
from tooling.metrics.probe_design import minimum_panel

panel = minimum_panel([[0, 0], [0.01, 0.11]], [[0], [1]], 0.005, 0.1, 8)
assert panel == (1,)
```

Each column is one scalar probe, numbered from zero. The result is one smallest subset. An empty tuple means a constant predictor suffices. A result of `None` rules out the full catalog at the given sensitivity.

## Counting generated coordinates on a Euclidean ball

For a subject vector of norm at most one, let the readings be `A @ u` and target be `B @ u`. Each row of A represents a **linear scalar measurement**. The [exact calculation](linear_design.py) uses the assumptions of Section 5 of the paper. It requires Euclidean error, exact readings and a continuous code with a freely designed continuous realization into the allowed output span. There is no other input to the realization. The coordinate budget counts task-dependent scalars, excluding fixed parameters.

```python
from tooling.metrics.linear_design import assess_linear, minimum_linear_panel

A = [[1, 0]]
B = [[3, 0], [0, 2]]
result = assess_linear(A, B, code_dimension=1, tolerance=2, output_directions=[[1, 0]])
assert result.feasible and result.minimum_code_dimension == 1
assert not assess_linear(A, B, code_dimension=2, tolerance=1).probes_suffice
assert minimum_linear_panel([[1, 0], [0, 1], [1, 1]], [[1, 1]], 0) == (2,)
```

The exact best error in the first example is 2. Generate three times the observed coordinate and set the other coordinate to zero. Opposite unseen unit vectors prove no rule can do better. Raising the code dimension alone leaves the problem unchanged.

- `probes_suffice` tests the norm of the target on the observation kernel.
- `output_span_suffices` tests the target component perpendicular to the supplied output directions. Omit the directions for the full space.
- `code_suffices` compares the dimension with the number of target singular values strictly above tolerance. This count is sufficient jointly with the first two conditions. A prescribed nonlinear weight parameterization can add a further obstruction.

The checker uses rational orthogonal projections and counts positive eigenvalues of the shifted Gram form by congruence. Equality at the threshold passes. Treat input decimals as exact and model measurement uncertainty separately. Both panel searches can take exponential time. Use small catalogs. Run `python -m pytest -q tooling/metrics/test_*_design.py` for the checks.

The [pilot calculation](pilot-geometry.md) applies the theory to paired support features and saved edit factors and separates what can be certified from what still requires evaluation.

## Generating one squared linear form

For a list of directions, [choose their signs](square_design.py) so one continuous hypernetwork can serve every convex mixture of the squared projections. The hypernetwork sees the proportions and returns one weight vector. Error is measured uniformly over the proportions and unit inputs. Section 6 of [Paper 1](../../05_papers/paper1_muat/main.pdf) proves the formula.

```python
from math import isclose, sqrt
from tooling.metrics.square_design import orient_lines

plan = orient_lines([[1, 0], [1, sqrt(3)], [-1, sqrt(3)]])
assert isclose(plan.error, 0.75)
weights = [0.25, 0.5, 0.25] @ plan.directions
```

The rows are normalized before the signs are chosen. Each pair in this example can achieve error 0.25 separately. A common continuous rule incurs 0.75. The returned `limiting_pair` identifies an edge whose midpoint realizes the worst error for this rule. The algorithm uses floating-point dot products and distances, so treat near ties and decimal thresholds accordingly.
