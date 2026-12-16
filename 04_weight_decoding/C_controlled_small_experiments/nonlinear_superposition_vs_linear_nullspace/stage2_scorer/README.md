# Single-use confirmation

Stage 2 is sealed. Development verification and synthetic tests require no
authorization. The tests use disposable files under the study and invented
observations. They exercise the numerical path on random tensors, simulate
an interrupted claim and replay a synthetic archive without Git or site packages.

A future authorized invocation of evaluate_heldout.py requires both
`--claim-binding-sha256` with the independently recorded SHA-256 of
scorer_binding.json and `--human-authorization` with a nonempty `human:`
attestation. The string records an operator assertion. It cannot authenticate
the person. The scorer checks both checksum sets, workspace, runtime, fitted
state and a 16,106,127,360-byte free-space floor before claiming. It uses CPU.

The scorer creates the absolute lock recorded in scorer_binding.json with
O_CREAT | O_EXCL, flushes the claim and only then constructs teachers.
The lock survives success, interruption and failure. Retries are zero.
Never remove the claim or rerun after an interruption.

## Frozen tests

The 32 teachers form eight cells with four teachers each. Pair adjacent
teachers within each cell before scoring. Each teacher contributes one
difference. Primary loss is fresh-token MSE. Forward KL is descriptive.

- A averages clean minus the validation-selected linear edit over M/d >= 2,
  with the same probe background drift ceiling for both.
- B averages clean minus delta over all cells. Give half the delta weight
  to the three tangled bases and one quarter each to the three gate and
  three up transformations. Average seeds equally within each group.
- C averages clean task MSE minus the smaller of mean-fingerprint and swapped
  task MSE for each teacher. The better control may vary by teacher.

Resample two assignment pairs with replacement within each included cell.
This preserves dependence from swapping. Use 10,000 stratified draws with
seed 390, in A, B, C order. Support requires a negative one-sided percentile
upper bound at 1 - 0.05/3. Two pairs per cell limit bootstrap resolution.
The supplementary exact one-sided assignment test enumerates all 65,536
within-pair swaps under exchangeability, counting ties. It compares true
with swapped task loss alone. It does not replace C.

The scorer writes paired vectors, summary, report and receipt under results.
After an authorized run, `python -S score_frozen.py replay --verify` checks
the hashes and reconstructs the analysis and report from paired observations.
Replay needs neither weights nor Git. It never generates a teacher.
