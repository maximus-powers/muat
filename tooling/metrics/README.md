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

Numbers are emitted as exact rational strings. `minimum_lipschitz` is null for an impossible tolerance. `limiting_pair` gives zero-based rows and a target coordinate witnessing a positive error at the supplied slope. A zero lower bound returns null. Inspect that pair and rerun with a proposed extra column. At positive L a pair with Δ > 2ε needs at least one coordinate separated by `2η + (Δ − 2ε)/L`. At L = 0 only the spread of the targets matters.

A failure rules out the stated uniform guarantee if the rows and noise boxes really belong to the problem. A pass establishes feasibility only for an unrestricted readout on the supplied design. Check the receiving architecture and continuity of the generated weights separately. The slope bounds the realized output as a function of the readings. A bound on the decoder alone needs a receiver bound too. Keep design and held-out evaluation separate. Sampling a few inputs can miss the worst case.

The calculation scans all pairs and uses exact decimal inputs. Use a design subset for large studies. Run `python -m pytest -q tooling/metrics/test_probe_design.py` for endpoint and enumeration tests.
