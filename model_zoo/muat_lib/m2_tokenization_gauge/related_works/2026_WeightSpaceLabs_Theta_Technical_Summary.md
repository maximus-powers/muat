# Theta: Foundation Models for Weight Space (Weight Space Labs, 2026 — Official Technical Summary Snapshot)

- **Organization:** Weight Space Labs (founded by Ryan Xu et al., 2026)
- **Status:** Commercial / Research Preview (no standalone public arXiv PDF released as of 2026; official summary & technical alignment notes captured here)
- **Primary MUAT Co-Location:** `model_zoo/muat_lib/m2_tokenization_gauge/` (paired with Wave-5 Theorem `#61` `ChunkSplittingCovarianceLossStmt` and `Prior-Inc-1`)

## 2-Sentence Plain-English Takeaway
Theta treats trained neural network checkpoints and LoRA adapter populations as a native data modality, tokenizing weight tensors across model zoos to inspect, edit, merge, and synthesize model capabilities directly in parameter space. Rather than fine-tuning one model at a time from text prompts alone, weight-space foundation models aim to amortize capability transfer, diagnostics, and adapter generation across thousands of checkpoints.

## How It Connects to MUAT
1. **Tokenization vs. Activation-Covariance Loss (`m2_tokenization_gauge` & Wave-5 Theorem `#61`):** When large weight matrices are sliced into fixed-size chunks (as in SANE and weight-token transformers), raw per-chunk Frobenius MSE drops the off-diagonal activation cross-covariance term $2\,\mathrm{Tr}(\Delta W_1 X_1^\top X_2 \Delta W_2^\top)$. Wave-5 `#61` (`ChunkSplittingCovarianceLossStmt`) proves that correlated input features allow two perturbations with identical per-chunk score $2a^2$ to have true functional output change either $0$ (exact cancellation) or $4a^2$ (constructive doubling).
2. **Continuous Gauges & Local Activation Frames (`Regime E` vs. `Regime S`):** Across our `M6-01`, `C1-E` (`0be48da`), and `Suites W1–W6` experiments, cross-lineage full-weight synthesis (`Regime S`) hits an irreducible gauge barrier (`OBS-021`, `OBS-022`), whereas conditioning edits on the source checkpoint's local penultimate/layer activation frame (`Regime E`, `m5_compilation_engine`) matches 48-step online LoRA at `16.26x` lower latency (`16.28 ms` vs. `264.72 ms`) with `11.0 KiB` vs. `950.6 MiB` footprint at `10M` parameters.
3. **Cross-Tree Behavioral Anchors (`m7_cross_tree_bridge` & Wave-5 Theorem `#62`):** Combines fast weight/displacement probing within an aligned adapter tree (`m1_sensing`) with $k$-behavioral-anchor Procrustes/ridge alignment when bridging across independent seeds or architectures (`MLP <-> GRU <-> Transformer`).
