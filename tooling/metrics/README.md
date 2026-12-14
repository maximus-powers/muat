# Checking a proposed panel before training

Run this from the repository root with Python 3.10 or newer. No training assets are needed.

```sh
python -m tooling.metrics.probe_design <<'JSON'
{"probes":[[0],[0.01]],"targets":[[0],[1]],"noise":0.005,"tolerance":0.1,"lipschitz":8}
JSON
```

Each row is one design case. Flatten its target values on the same evaluation coordinates. The unknown reading may vary independently by at most `noise` in every probe coordinate. Use fixed units for both matrices. Compare cases within a common request, or run each request separately when conditioning on it exactly.

The [calculation](probe_design.py) uses the maximum norm for both spaces. For target distance Δ, probe distance s and uncertainty η, the closest possible readings have distance `g = max(0, s − 2η)`. Every pair requires `Δ ≤ 2ε + Lg` for uniform error at most ε at slope L. The translated McShane envelopes in [Paper 1](../../05_papers/paper1_muat/main.pdf) show that these inequalities suffice for unrestricted behavioral prediction on the design.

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
