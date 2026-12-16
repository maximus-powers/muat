# Single-use evaluation of the schedule and chunking matrix

The [development freeze](../results/dev_freeze_manifest.json) fixes the cohort sizes, screening threshold, ridge, schedules, layouts, analysis and three validation choices. The [scorer binding](scorer_binding.json) pins these choices, the scorer, package sources, input commitments, read basis and runtime. Check its SHA-256 against the independently reviewed value before authorizing a run.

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
