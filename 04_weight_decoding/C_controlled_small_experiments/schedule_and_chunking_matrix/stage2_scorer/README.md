# Single-use evaluation of the schedule and chunking matrix

The [development freeze](../results/dev_freeze_manifest.json) fixes the cohort sizes, screening threshold, ridge, schedules, layouts, analysis and three validation choices. The [scorer binding](scorer_binding.json) pins these choices, the scorer, package sources, input commitments, read basis and runtime. Check its SHA-256 against the independently reviewed value before authorizing a run.

## Held-out results

The [single evaluation](results/heldout.md) is complete. The sole confirmatory comparison used fixed-read parallel width in Regime A. Three cyclic sweeps (24 solves) reduced target MSE from 0.2206919 for one greedy sweep (8 solves) to 0.2006599. Both stored 960 scalars and fitted 192 writes. All 16 subjects improved. The paired difference (cyclic minus greedy) was **-0.0200320**, with a 95% bootstrap interval of **[-0.0222693, -0.0178800]** from 10,000 draws within two equally weighted strata. The reduction was larger for single circuits (0.0335775) than for composites (0.0064864). The joint ridge control reached 0.1929850 in one global solve.

Validation alone determined E1 promotion. The three spectral candidates remain in their frozen order. Relative MSE averages the two regime means of subject errors divided by their respective zero-delta errors.

| Spectral schedule | A target MSE | B target MSE | Relative MSE | B drift MSE |
| --- | ---: | ---: | ---: | ---: |
| Cyclic backfitting | 0.1589817 | 0.0143746 | 0.2272241 | 0.0014858 |
| Joint residual flow | 0.1642396 | 0.0197723 | 0.2412935 | 0.0084630 |
| One-shot parallel | 0.1612942 | 0.0245921 | 0.2434319 | 0.0111549 |

Target MSE used 1,024 test rows. Regime B adds a branch to the unchanged base and measures drift on 1,024 separate collateral test rows. All three candidates met the 0.04 drift limit on all 16 edits. Timing used the first 512 target rows. The four home regrets on Regime A composites measure how closely the receiver imitates each requested specialist on its own domain.

All 21 development checksums and 5/5 reviewed scorer payload checksums passed before scoring. The original checksum list had SHA-256 `0243d8dbbcf0b2e7ecdead09bd6734d8e41da00eb02f8326b453167e89de3c68`. The [updated list](SHA256SUMS_STAGE2) covers the five files including this documentation and the integrity test, plus the [start receipt](results/unseal_start_receipt.json), [observations and summary](results/heldout_summary.json) and [report](results/heldout.md). The scorer and binding are unchanged.

## Preflight without scoring

From this directory run the following checks on the dedicated L4 with the editable package installed.

```sh
sha256sum -c SHA256SUMS_STAGE2
(cd .. && sha256sum -c SHA256SUMS)
(cd .. && ruff check . && ruff format --check . && mypy --strict .)
(cd .. && CUBLAS_WORKSPACE_CONFIG=:4096:8 pytest -q)
```

The synthetic test uses separate seeds, two subjects per regime and temporary receipts. It uses CUDA graphs on the L4 and substitutes timings on CPU. The validation check reads the frozen 32 by 32 float32 basis and reproduces three saved width records. It skips when the external file is unavailable. The production scorer always requires the file. The development verifier reconstructs raw panels for hash checking and discards the two test arrays.

## Authorization and failure handling

Only an independently authorized human session may consume the attempt. Record its reference as `human:<session-id>`. This identifies the approval record. The operator must verify its authenticity separately. The receipt leaves scientific referee clearance unset. Scientific review alone cannot authorize a run.

From the controlled experiments directory, the module is `schedule_and_chunking_matrix.stage2_scorer.evaluate_heldout`. It requires `--freeze-sha256` with the exact manifest digest and `--human-authorization-ref` with the session reference. Set `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Use a fresh process on one dedicated idle NVIDIA L4. The scorer checks GPU processes before use and between subjects. These samples cannot exclude brief contention within a subject.

Use a single current mount of the authoritative volume. A shared filesystem must provide coherent exclusive creation across checkouts. Independent stale volume snapshots cannot enforce mutual exclusion. The permanent lock and shared claim live under `/vol/refinement_state/unseal_claims/`. The scorer syncs both the shared claim and matching local `results/unseal_start_receipt.json` before constructing subjects or opening either scoring panel. Creation is exclusive per file. A partial write, interruption or failed screen consumes the attempt. Never remove a lock, replace a subject or retry. No scoring outputs go into the development results directory.

## Reading the report

The JSON summary contains screening records, per-subject observations, 70 cells, 12 cost controls, the paired primary bootstrap and the secondary structured comparisons. The Markdown report summarizes the same run. The three spectral candidates retain their validation order. Test outcomes never select a candidate.

Target error uses all 1,024 fresh queries. The gap subtracts target probe MSE. Timing uses the first 512 queries for comparability with validation. Graph times cover the original receiver and the merged spectral matrix where available. Other layouts reuse their original time. FLOPs use the frozen operator counter on a separate replay per design with solver counts checked on every subject. Collateral drift and the fraction at or below 0.04 apply only to regime B. The four home regrets use composite subjects only.
