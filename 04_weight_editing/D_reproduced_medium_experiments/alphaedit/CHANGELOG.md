# AlphaEdit study changelog

## Yoneda.edit 3,000-edit sequential extension

- Executed the leak-free 3,000-edit sequential MultiCounterFact extension at `acefe46def9465cba5c56bc68d5ae7f75085c1da` (`16,384`-window anchor pool `66c3d2ef3250ed0e0ccb4cdcec11622f30c793883962389c3e0532acd7881104`, `3,000` test IDs `b0e51cb414c48299a000f9ef84c1ecd7c38be8b7de44e920abbb405ee69434c3`, `120` target-decontaminated Rosetta prompts `3aafd3c510e4e99a52389dc0280b4b73f84a8affefc1dc166c339b141872c18f`, and frozen shared `Yoneda` trunk `ef528020d87e21d6af674d972cc18722109b16aa33c10291f5fc3a8ab92d8de7`).
- Verified the development-only micro-gate (`231703db23444cc2acf5c184d6736998`, SHA-256 `71dd3da9336cd53975d3f68b22dc8d75de187f3145263e6cd4e6656a83a54a3a`, `0` confirmation edits/forwards/scores, `drift_threshold = 0.1059046206`, reload parity verified), completed 6-arm 1,000-edit Stage 1 (`618574e88b84497bbc0c1ad98e54c607`, SHA-256 `415262b477efb35a2ecd1221f3921a5b5c66dbbd4c3c81ce67ad706d0f34577c`), and completed four independent 3,000-edit Stage 2 forks (`dd232f180fb44ce89de8f46da7e74b86`, `7a900e2faeb54add96ddd17bec8ea475`, `8cbd73463be344729a5875fb30cb88f8`, `8fa4753e39544e7fbe8d8f8a6896c571`).
- At `3,000` sequential edits (`Batch 30`), `Yoneda-AdaptiveCascade` achieved `S = 0.8297`, `H = 0.1781`, `early_retention = 0.8650`, and `anchor_ppl = 19.0340` (vs static `AlphaEdit` `S = 0.8198`, `H = 0.1510`, `early_retention = 0.8250`, `anchor_ppl = 20.5917`, a `25.35%` reduction in excess perplexity increase over `Origin`; `AlphaEdit-SpectralCascade` `S = 0.8284`, `H = 0.1790`, `early_retention = 0.8450`, `anchor_ppl = 19.0937`; `AlphaEdit-CascadeCov` `S = 0.8261`, `H = 0.1556`, `early_retention = 0.8650`, `anchor_ppl = 19.0081`) while triggering only `9` spectral refreshes across Batches `2..30` (`20` reuses, `674.87 s` total covariance + SVD maintenance vs `2256.85 s` for 30-batch `AlphaEdit-SpectralCascade`, `3.34x` maintenance ratio and `2.77x` including `139.72 s` behavioral probes) and maintaining layer-13 64-coordinate `KeySketch` Woodbury parity `< 1.153e-15` (max `1.152e-15`).
- Bundled the validated joined summary at [`spaces/surgical_editor/yoneda_edit_summary.json`](../../../spaces/surgical_editor/yoneda_edit_summary.json) (SHA-256 `ee1680b7c10576a16eeefe67ff9fee11c1a35740c15c6f88bf6aa3ef119bb5bb`).

## Sequential MultiCounterFact confirmation

- Added the [pinned AlphaEdit source](UPSTREAM_ORIGIN.md) with its original
  license, a file manifest and an empty patch.
- Added a [sequential evaluation protocol](PROTOCOL.md) with disjoint
  development and confirmation cases, matched clean and live activation
  measurements, and resumable batch checkpoints.
- Recorded the [development grid and confirmation results](muat/README.md)
  for 1,000 edits. CascadeCov improved preference and retention over
  StaticAnchor. The large-corpus AlphaEdit baseline retained the highest
  preference score. The compute cap left six configured arms unscored
  in confirmation.
