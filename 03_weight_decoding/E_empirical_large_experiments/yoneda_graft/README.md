# Yoneda.graft

This study asks whether one learned spectral kernel transfers to unseen
speech encoders (`openai/whisper-small`, character-CTC fine-tuned
`facebook/wav2vec2-base-960h`, and AudioSet-supervised
`MIT/ast-finetuned-audioset-10-10-0.4593`) and a pure self-supervised image
encoder (`facebook/dinov2-base`). Tier 4 compares non-contrastive sensory
encoders without sentence-embedding alignment (`dinov2-base` pure SSL vision
and `wav2vec2-base-960h` SSL + character-CTC speech). The kernel sees only
two activation matrices. It uses normalized singular values, effective ranks
and the anchor count. Null modes vanish. If the shared-rank cutoff splits a
repeated singular block, the entire boundary block vanishes to avoid an
arbitrary choice of basis.

## Protocol

- Use the read-only Rosetta manifest and media on `yoneda-shared-atlas`.
  The fallback reproduces the seeded image and speech sampling under
  `graft_v1`. Spoken utterances and image captions have independent meanings.
  Speech maps to the recorded transcript or command. Images and text map
  to the caption. All causal text representations use the final non-padding
  token at hidden layer −4.
- Before training, compare the initial ridge-shaped kernel on Whisper with
  999 shuffled support alignments. Each draw refits all four folds. The
  first draw is the fixed control. Both mean cosine and retrieval must beat
  it and each one-sided randomization p-value must be below 0.01. The
  observed alignment counts toward the denominator of 1,000. No thresholds
  are selected on the downstream sets.
- Fit the pointwise model and coordinate ablation on the same 240 episodes
  from five text and three vision sources. Exclude every audio model and
  DINOv2. The downstream fit uses all 128 support rows. For the ladder,
  retrain from scratch inside each fold and each nested support size.
  Each test fold contains 32 anchors. Tied top retrieval scores share credit.
- Report the singular spectrum divided by its Euclidean norm, including
  zero padding to 32 entries for low-rank fits. Effective rank uses the exponential entropy of
  singular values divided by their sum. Only the paired Qwen checkpoints
  share a neuron basis for the identity comparison. A low-rank fit can
  depart substantially from identity even when its predictions are good.
- Train the prefix inverter on 4,000 seeded English sentences from the
  WikiText-2 training split. Check exact normalized text overlap before
  training. The dense 2048 → 2048 → 16384 architecture has **37,771,264**
  parameters including LayerNorm and biases. Optimize summed answer-token
  NLL plus cosine loss at the end of the neutral prompt, before the answer
  is visible. The target language model stays frozen throughout.
- Evaluate 140 banking utterances, 200 test-list commands and 200 CIFAR-100
  test images. Verify source indices and content digests against the bank.
  Accuracy uses summed teacher-forced label log likelihood. R@1 and R@5
  rank the task's label embeddings by cosine. Twelve seeded examples
  include matched greedy responses for the learned and two control arms.
  References are for inspection only. Zero-shot here describes the
  meta-training split and absence of downstream supervision. Each new
  encoder still supplies paired calibration anchors.

## Execution and outputs

From the repository root, use the study's `modal_app.py` with mode
`preflight`, then `micro-gate`, then `run-graft`. GPU modes require
`--confirm-gpu-approved` after approval. Each dispatch requires an existing
shared registry and reserves the full timeout plus startup. At the encoded
rates the respective bounds are $0.034289, $0.590131 and $4.940100.
A failed dispatch retains its reservation. The full run rejects a missing,
failed or mismatched gate before further extraction.

SafeTensors caches carry model revisions and a stamp covering study code,
gate revisions, the anchor manifest and media. The held-out cache also
binds the ordered file hashes. Model loads require native implementations
and SafeTensors. Dataset builders disable remote code. The command archive
is read directly after digest verification.

Under `/vol_yoneda/graft_v1/`, `metrics.json` includes per-item candidate
scores, and `yoneda_graft_summary.json` contains the smaller viewer report.
Neither file exists as a measured result until the experiment succeeds.
Review qualitative examples and data permissions before sharing any report.
