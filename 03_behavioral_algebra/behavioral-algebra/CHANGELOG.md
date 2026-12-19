# Changelog

## 1.0.0

- Align overlapping charts with regularized low-rank maps. Measure round trips, shuffle bridge correspondences and retrieve eligible donors on the Pareto frontier.
- In [Study 46](../../tooling/prescale_readiness/EXPERIMENTS.md#study-46-do-paired-views-predict-another-chart), the rank-2 map beat shuffled and truncated controls on coordinate error. Independent charts had lower error, and shuffling improved donor retrieval.

## 0.8.0

- Stream model shards through the system temporary directory when `/dev/shm` is absent, including on macOS.
- Compare dense receivers on calibration-only nullity, spectral load and veto-clean residual gain per billion parameters with [base family headroom](src/behavioral_algebra/base_family_headroom.py).

## 0.7.1

- Measure four-token repetition through the first EOS. Require paired natural-stop panels to meet perplexity, repetition and completion limits on both splits.

## 0.7.0

- [Vertex selection and Min-K% screening](src/behavioral_algebra/vertex_champion_and_mink_gate.py). Select one donor per prompt cluster on out-of-fold scores, screen paired Min-K% canaries and project edits onto receiver directions.
- The [frozen-vocabulary pilot](../../04_weight_decoding/E_empirical_large_experiments/pareto_pilot_track_a_frozen_vocab_3b_8b_unmodified_harness/results/development_runs.json) scored below stock with the projected contrast at both sizes on open validation. Confirmation stayed sealed before any claim.

## 0.6.0

- Install `behavioral-algebra[exposure]` for Shi et al. Min-K% with a renamed twin as the primary quarantine rule. Keep order and residual alerts separate. See [configuration](configs/exposure.json).
- The paired screen caught 237/237 planted exposures without false alarms. The union failed its limit at 5.063%. Only 232/237 probe gates ran below 100 ms. Readout changes improved two reversal comparisons and no final answers at the required confidence. See the [comparison records](../../tooling/prescale_readiness/EXPERIMENTS.md#comparisons-and-open-validation).

## 0.5.0

- Add [pareto](src/behavioral_algebra/pareto.py) for unlabeled admission, CLR clone components and labeled out-of-fold simplex selection with vertex fallback. The optional [atlas](src/behavioral_algebra/atlas.py) extra supports centered FAISS HNSW search followed by twin expansion and raw reranking. See [consensus ablations](configs/consensus.json).
- The [synthetic confirmation](../D_reproduced_medium_experiments/non_diluting_pareto_consensus_under_wild_pollution/results/heldout_report.md) passed 3/3 contrasts. At 90% pollution the gain over the strongest donor was 0.000 pp, +5.139 pp over ClusterLCB and +67.639 pp over inverse entropy. Specialist routing gained +35.972 pp. All routes chose vertices. No interior mixing gain was demonstrated.
- Strict Recall@10 reached 0.9927 on a single synthetic power-law atlas of 160,000 vectors. Median latency was 2.567 ms, p99 68.73 ms.

## 0.4.0

- Add `behavioral_algebra.fusion` for cluster confidence scores, cross-seed
  orbit consensus and two-hop routing conditioned on the predicted answer.
- Train a nonlinear trajectory denoiser with seed-mean reconstruction and
  forecast the next checkpoint from early and middle observations.

## 0.3.0

Add prompt-only trigram clustering, paired lower confidence routing and competence-gated log-scale forecasts. Preserve the 0.2.0 target and diagnostic APIs. See configs/cluster_and_flow.json for the study grid.

## 0.2.0

Extract aligned targets, competence gates, split commitments and realization diagnostics into a standalone distribution. The package depends only on NumPy and PyTorch. The original refinement imports remain available through `weight-decoding`.
