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
  Require the frozen roster and Rosetta manifest digests and all media.
  The gate never stages data. Spoken utterances and image captions have
  independent meanings. Speech maps to the recorded transcript or command.
  Images and text map to the caption. All causal text representations
  use the final non-padding token at hidden layer −4.
- Before training, compare the initial ridge-shaped kernel on Whisper with
  999 global transcript permutations. Draw zero is the observed assignment.
  Seed 20260413 fixes the folds and 20260414 fixes the permutations.
  Each test fold contains 16 banking utterances and 16 commands. Each
  permutation shuffles only within the eight fold-by-corpus blocks. A row
  has the same assigned transcript in all three training appearances and
  its test appearance. Draw one also supplies the permuted downstream arm.
  Both overall cosine and R@1 must beat draw one with one-sided p < 0.01.
  Hits count all scores at least as high as observed, including draw zero,
  out of 1,000. Corpus diagnostics group queries with the same 32-way
  retrieval pool. They do not determine passage.
- Fit the pointwise model and coordinate ablation on the same 240 episodes
  from five text and three vision sources. Exclude every audio model and
  DINOv2. The downstream fit uses all 128 support rows. For the ladder,
  retrain from scratch inside each fold and each nested support size.
  Pair each fit with leave-one-anchor-out ridge on identical rows at
  16, 32, 64 and 96 anchors. Tied top retrieval scores share credit.
  Procrustes uses a partial polar factor and drops unsupported directions.
- Report the singular spectrum divided by its Euclidean norm, including
  zero padding to 32 entries for low-rank fits. Effective rank uses the
  exponential entropy of singular values divided by their sum. Only the
  paired Qwen checkpoints share a neuron basis for the identity comparison.
  A low-rank fit can depart substantially from identity even when its
  predictions are good.
- Train the prefix inverter on 4,000 seeded English sentences from the
  WikiText-2 training split. Check exact normalized text overlap before
  training. The dense 2048 → 2048 → 16384 architecture has **37,771,264**
  parameters including LayerNorm and biases. Optimize summed answer-token
  NLL plus cosine loss at the end of the neutral prompt, before the answer
  is visible. The target language model stays frozen throughout.
- Evaluate 140 banking utterances, 200 test-list commands and 200 CIFAR-100
  test images. Verify source indices and content digests against the bank.
  The full run reuses all 128 Whisper support activations from the
  micro-gate. Evaluation holds out fresh recordings and images after
  128-anchor paired calibration. Freeze class names in dataset schema
  order and command words in alphabetical order. Eight command words
  occur in calibration (160 test clips). Left and off are absent (40 clips).
  Report both subsets against the same ten candidates.
- Accuracy uses summed teacher-forced label log likelihood. R@1 and R@5
  rank the task's label embeddings by cosine. Mean-Latent-Prefix-Control
  sends the target mean through the eight-token inverter. The eighth arm,
  Prompt-Only-Frozen-LLM, has no soft tokens and no retrieval scores.
  Twelve seeded examples include matched greedy responses for the learned,
  permuted, mean-latent and prompt-only arms.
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
all 13 model revisions, WikiText, both atlas digests and media. The
held-out cache also binds the ordered file hashes. Model loads require
native implementations and SafeTensors. Dataset builders disable remote
code. The command archive is read directly after digest verification.

A completed scientific gate writes and commits `micro_gate.json` before
reporting any failed criteria. Invalid inputs raise separately. The full
run saves `downstream_checkpoint.json` before starting the ladder. With
the same stamp it can resume at the ladder or return an existing summary.

Under `/vol_yoneda/graft_v1/`, `metrics.json` includes per-item candidate
scores, and `yoneda_graft_summary.json` contains the smaller viewer report.
Neither file exists as a measured result until the experiment succeeds.
Review qualitative examples and data permissions before sharing any report.
