# From-Scratch Weight Synthesis and Multi-Donor Compilation Benchmark

This directory contains the external verification harness, protocol specification,
track workspaces, and immutable receipts for zero-training and budget-matched
from-scratch causal language model weight synthesis.

## Scientific Protocol

Candidate checkpoints are evaluated strictly as black-box Hugging Face
`AutoModelForCausalLM` directories (`trust_remote_code=False`) by the locked
external verifier in `verifier/verify_from_scratch_external.py`. Every candidate
belongs to one of two synthesis categories:

- **Category A (Zero Donor Transformer Weights - Tracks 4, 5, 6):**
  Synthesizes causal Transformer weights without copying or linearly recombining
  pretrained Transformer weight tensors. Permitted sources are non-Transformer
  state-space models (Track 4), discrete vector-quantized codebooks with
  verified quantization distortion above `1e-3` relative L2 (Track 5), and
  compact `BasisBank` hypernetwork parameters `phi` trained or fitted on
  strictly disjoint conditioning sequences (Track 6).
- **Category B (Verifier-Scrambled Multi-Donor Compilation - Tracks 1, 2, 3):**
  Compiles a coherent causal Transformer from a pool of `>= 3` distinct donor
  checkpoints whose layers have been transformed by verifier-secret Haar
  orthogonal residual gauges `Q_{m,l} in O(d)` and GQA head / SwiGLU neuron
  permutations `Pi_{m,l}`. Compilers observe only the scrambled weights and
  neutral probe interface responses on conditioning texts strictly disjoint from
  all held-out evaluation benchmarks.

## Four-Rung Evaluation Ladder

1. **Rung 0 (Sanity Floors):**
   Establishes the uncompiled lower bounds for Category A (`round_000_random_init`,
   fresh random initialization) and Category B (`round_000_scrambled_unaligned_pool`,
   uniform naive average of the scrambled multi-donor pool), verifying that
   both yield random-level perplexity (`> 50,000`), `0%` induction copy accuracy,
   and incoherent greedy continuations.
2. **Rung 1 (Fluency and Structural Coherence - Always Evaluated):**
   - Held-out `WikiText-2` and `C4` natural English prose passages (`>= 4,096`
     tokens per split), reporting token perplexity, bits per UTF-8 byte, and
     standardized `4.0` bytes/token `byte_normalized_ppl` for cross-tokenizer
     comparability.
   - Natural `<EOS>` termination rate across `64` prompts (`max_new_tokens=96`).
   - Token 4-gram repetition rate across generated continuations.
   - `RoPE` multi-token induction / exact prefix-repeat copy accuracy across `32`
     structured sequences (`[A B C ... A B -> C]`).
   - Verbatim greedy completions (`max_new_tokens=96`) on `6` fixed prompts
     (`2` English explanations, `2` arithmetic word problems, `2` Python
     functions), archived in every receipt JSON and rendered in
     `scoreboard/LEADERBOARD.md`.
3. **Rung 2 (Downstream Capabilities - Evaluated when `min(WikiText-2 PPL, C4 PPL) < 35.0` or `--force-rung2`):**
   - Held-out `GSM8K` (`25` items), `MATH` development problems (`20` items),
     sandboxed Python code synthesis with isolated subprocess unit-test
     execution (`20` problems, `3.0s` timeout), `ARC-Challenge` (`25` items),
     and `BIG-Bench Hard` (`25` items).
   - Category B runs additionally require leave-one-donor-out degradation
     verification (`--lodo-degradation-verified`) for Rung 2 promotion.
4. **Rung 3 (Pareto Specialist Composition):**
   Evaluated when `--pareto-specialists-json` is provided on Rung 2 capable
   models, testing whether the compiled model strictly exceeds every input
   specialist on combined mathematical reasoning and code execution score.

## Anti-Cheat Rules

- **Category A:** Any exact SHA-256 tensor match against locally cached or donor
  Transformer `.safetensors` tensors is rejected immediately. Any 2D weight
  matrix matching a donor layer shape whose bulk-subtracted top-32 normalized
  singular-value cosine exceeds `0.85` is rejected unless deterministic fresh
  generation provenance is verified.
- **Category B:** Requires `>= 3` distinct scrambled donors with
  `max_single_donor_weight <= 0.40`. Exact single-donor tensor copies and any
  layer or embedding whose gauge-invariant orthogonal Procrustes similarity to
  an individual scrambled or unscrambled donor reaches `>= 0.88` are rejected.
  Any candidate with `post_compile_gradient_steps > 0` must cite a valid
  wall-clock-matched random-initialization receipt.

## Hardware, Disk, and Concurrency Discipline

- **Free-Space Floor:** `verify_from_scratch_external.py` checks `os.statvfs('/')`
  on entry and exit and aborts if available root volume space falls below
  `15.0 GiB`. Ephemeral checkpoints placed in
  `/private/tmp/muat-fs-hillclimb/eval_slot/<track_id>/` should be scored with
  `--delete-checkpoint-after-eval` so weight binaries are unlinked immediately
  after hashing and evaluation.
- **Exclusive GPU and Scoreboard Locks:** Local Apple Silicon Metal (`mps`) /
  CPU forward passes serialize through an exclusive `fcntl.flock` on
  `/private/tmp/muat-fs-hillclimb/mps_gpu.lock` followed by
  `torch.mps.empty_cache()` and `gc.collect()`. Scoreboard updates serialize
  through `/private/tmp/muat-fs-hillclimb/leaderboard.lock`.
- **Optional Remote GPU Execution:** `tools/colab_bridge_daemon.py` and
  `tools/colab_exec.py` provide a serialized Unix-socket bridge to a connected
  Google Colab runtime for `>= 1.5B` parameter evaluations (`--on-colab`).
