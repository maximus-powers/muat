# Track 5: Vector-Quantized Circuit Codebook Weight Synthesis (Category A)

## Overview

Track 5 tests whether a `123,879,040`-parameter causal `LlamaForCausalLM` (`hidden_size = 640`, `intermediate_size = 1792`, `num_hidden_layers = 12`, `num_attention_heads = 10`, `num_key_value_heads = 10`, `head_dim = 64`, `rope_theta = 100000.0`, `vocab_size = 49152`) can be decoded strictly from discrete Vector-Quantized (VQ), Product-VQ (PVQ), and Residual Product-VQ (RVQ) circuit atom codebooks without copying donor tensors and without post-compilation gradient training (`post_compile_gradient_steps = 0`).

Across five verified rounds starting from the Category A random-initialization floor (`81,644.31` WikiText-2 token PPL / `81,523.26` C4 token PPL), moving from coarse 1-bit single-stage K-Means VQ (`0.4302` relative L2 distortion) to 6-bit 2-stage Fisher/activation-covariance-weighted Residual Product-VQ (`0.0885` relative L2 distortion) with skew-orthogonal input/output decoupling, RoPE rotary-pair grouping, extrapolated multi-model behavioral coordinates, and prior-calibrated Natural-Gradient LogitBoost readouts reduced WikiText-2 token PPL to **`9,622.64`** (`4,149.57` byte-normalized PPL, `8.48x` improvement) and C4 token PPL to **`6,658.20`** (`2,705.68` byte-normalized PPL, `12.24x` improvement), while reaching **`20.0%` ARC-Challenge**, **`4.0%` GSM8K**, and **`5.0%` MATH** accuracy on Rung-2 evaluation.

---

## Anti-Cheat and Discrete Bottleneck Contract

Every candidate checkpoint in Track 5 satisfies all Category A and discrete-codebook provenance constraints verified by `verifier/verify_from_scratch_external.py` (`SHA-256: 1963f7d40d97d5852c11047585c171320f5507ac1d64ca649fa577dfa41716da`):

1. **Zero Donor Tensor Reuse and `< 0.85` Spectral Novelty:** Decoded into a distinct `d_target = 640`, `intermediate_size = 1792`, 10-head, 12-layer architecture (`max_donor_sv_cosine = 0.0000` across all exact-shape donor comparisons; zero SHA-256 tensor matches).
2. **100% Discrete VQ Reconstruction:** Every 2D weight matrix (`embed_tokens`, `lm_head`, and all 12 layers of `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) is reconstructed strictly from discrete sub-vector centroids and integer assignment indices (`vq_codebook_used: true`, `codebook_num_entries = 11,008` to `22,016`, verified `relative_quantization_distortion_l2` in `0.0885 .. 0.4302`, strictly `> 1e-3`).
3. **Strict Data Isolation:** Conditioning and held-out local validation sequences are constructed in `< 0.4s` by `conditioning_corpus.py` strictly from Python standard-library documentation/source, neutral probe texts, and programmatic encyclopedia/arithmetic/code templates, never accessing `verifier/eval_data/` or `verifier_secrets/`.

---

## Architecture and Synthesis Pipeline

### 1. Gauge-Canonical Multi-Model Subspace Alignment and Behavioral Coordinate `z*`

Given the three row/column-scrambled `d = 576` donor checkpoints (`donor_01_smollm_v1_instruct`, `donor_02_smollm2_base`, `donor_03_smollm2_step240k`) sharing the 49,152-token `cosmo2` BPE vocabulary:

- Within each donor, solving the `[576, 576]` regularized normal equations $(E^\top E + 10^{-6} I) M = E^\top L$ and taking the polar factor $U V^\top$ of $M$ recovers the exact orthogonal gauge bridge $Q_{30} Q_0^\top$ mapping `lm_head` into `embed_tokens` coordinates (`0.0022` relative residual).
- Orthogonal Procrustes alignment across the 49,152 shared vocabulary rows strips donor-specific permutations into a shared `512`-dimensional gauge-canonical semantic basis.
- Because `donor_01` (`SmolLM-135M-Instruct`) terminates assistant turns with `<|im_end|>` (`id = 2`) whereas `donor_02` and `donor_03` use `<|endoftext|>` (`id = 0`), blending `donor_01`'s `<|im_end|>` unembedding direction onto `id = 0` transfers turn-stopping geometry to the unified `eos_token_id = 0`.
- Extrapolating target behavioral coordinates $z^\star = (0.32, 0.95, -0.27)$ combines instruction formatting (`+0.32` `donor_01`) with mature 2T-token base fluency (`+0.95` `donor_02`) while subtracting early-training underfit (`-0.27` `donor_03` at `step-240k`).

### 2. Channel-Partitioned `d_target = 640` Residual Stream and Skew-Orthogonal `J_512`

To prevent input token embeddings from directly triggering self-token repetition through the residual connection while preserving semantic geometry:

- **`[0:512]` (Skew-Orthogonal Semantic Subspace):** Input embeddings apply the exact orthogonal block rotation $J_{512} \in SO(512)$, $(x_1, x_2) \mapsto (-x_2, x_1)$, making $\langle E_{\text{rot}}[v], L_{\text{sem}}[v] \rangle = 0$ identically for all `49,152` tokens.
- **`[512]` (Positional Beacon and Calibrated Log-Unigram Prior):** Constant positive carrier (`+0.85`) used by RoPE relative-offset attention heads and paired with a temperature-calibrated blend of neutral probe baseline logits and 2T BPE-Zipf log-unigram priors in `lm_head[:, 512]`.
- **`[513:544]` (BPE Morphological Descriptors):** 31 deterministic token features (leading whitespace, capitalization, ASCII digits, numeric magnitude, punctuation, Python keywords, indentation, and byte hashes).
- **`[544:576]` (Protected Current-Token Signature):** 32-dim whitened spectral token identity signature protected from downstream readout overwrites (`W_o[544:576, :] = 0`, `W_d[544:576, :] = 0`).
- **`[576:608]` and `[608:640]` (Lag-1 and Lag-2 Shift Registers):** Populated at Layer 0 by sharp RoPE lag-1 (`t - 1`) and lag-2 (`t - 2`) heads so deeper SwiGLU MLPs and RoPE prefix-matching induction heads can read `[tok_t, tok_{t-1}, tok_{t-2}]` directly.

### 3. RoPE-Pair Fisher-Weighted Residual Product-VQ and Closed-Loop LogitBoost

- **HuggingFace Half-Split RoPE Pair Preservation:** `LlamaRotaryEmbedding` rotates feature pairs `(j, j + 32)` inside each `64`-dim head. `vq_codebook.py` permutes `(row j, row j + 32)` into adjacent 2D slices prior to Product-VQ quantization and inverts the permutation afterward, preserving planar `SO(2)` rotary angles.
- **Fisher / Activation-Covariance Weighting:** Sub-vector K-Means (`_batched_kmeans_lloyd_cpu` via batched `torch.bmm` on Apple Accelerate CPU) weights rows and columns by empirical layer input RMS (`sqrt(E[RMSNorm(h)^2])`) and vocabulary Zipf importance so principal directions receive high centroid resolution.
- **Closed-Loop Natural-Gradient LogitBoost:** Each sublayer (`o_proj` and `down_proj`) solves a Tikhonov-regularized (`float64` Cholesky) linear readout against the unembedding-preconditioned natural-gradient residual $(\Sigma_L + \mu I)^{-1} L_{\text{vq}}^\top (e_{\text{target}} - p(h_{\text{cur}}))$, immediately quantizes the readout matrix through the VQ codebook, and advances the running residual state $h_{\text{cur}}$ using the quantized weights.

---

## Multi-Round Rate-Distortion and Capability Progression

| Round | Run ID / Receipt | VQ Codebook Configuration | Bits / Param | Global Rel L2 Dist (`Emb / QK / OV / MLP`) | WikiText-2 Token PPL (Byte-Norm) | C4 Token PPL (Byte-Norm) | Local Essay PPL / Local Copy % | Ext RoPE Copy % | EOS Stop / 4-gram Rep | Rung-2 Scores (`ARC / GSM8K / MATH / Comb`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | `random_init` (Category A floor) | Untrained `bf16` random initialization | `16.0000` | `n/a` | `81,644.31` (`28,938.34`) | `81,523.26` (`n/a`) | `n/a` / `0.00%` | `0.00%` | `0.000` / `0.000` | `gated` |
| 1 | `round_001_coarse_vq256_d640.json` | 1-stage K-Means VQ (`b=8, K=256, M=1`), open-loop, uniform `z` | `1.0227` | `0.43022` (`0.424 / 0.278 / 0.545 / 0.590`) | `16,644.61` (`6,825.87`) | `15,649.18` (`5,827.06`) | `3,149.60` / `0.00%` | `0.00%` | `0.062` / `0.748` | `gated` |
| 2 | `round_002_pvq_rope_closedloop.json` | 2-stage RoPE-Pair Residual PVQ (`b=4, K=64, S=2, M=8`), low-ridge (`0.24/0.30`) closed-loop | `3.0455` | `0.29841` (`0.202 / 0.109 / 0.275 / 0.371`) | `21,030.94` (`8,441.65`) | `20,214.09` (`7,332.32`) | `19.17` (in-dist) / `0.00%` | `0.00%` | **`0.453`** / **`0.189`** | `gated` |
| 3 | `round_003_fisher_pvq_zstar.json` | 1-stage Fisher PVQ (`b=2, K=256, S=1, M=8`), Tikhonov (`3.0/4.5`) closed-loop, `z*=(0.28,0.96,-0.24)` | `4.0455` | `0.12402` (`0.124 / 0.103 / 0.169 / 0.117`) | `10,914.77` (`4,652.70`) | `8,082.50` (`3,219.99`) | `454.22` / `0.00%` | `0.00%` | `0.047` / `0.594` | `gated` |
| 4 | `round_004_pareto_6bit_rvq.json` | 2-stage Residual Fisher-PVQ (`b=2, K=64, S=2, M=16`), high-gain Diff-Copy (`c=1.95`), `prior=0.55` | `6.0455` | `0.09212` (`0.092 / 0.073 / 0.130 / 0.100`) | `12,083.36` (`5,103.02`) | `8,682.29` (`3,433.70`) | `658.56` / **`20.83%`** | `0.00%` | `0.000` / `0.811` | `16.0% / 0.0% / 0.0% / 0.0%` |
| 5 | `round_005_prior_calibrated_diff_rvq_6bit.json` | 2-stage Residual Fisher-PVQ (`b=2, K=64, S=2, M=16`), calibrated prior (`0.115`) + newline cap + Diff-Copy (`c=0.95`) | `6.0455` | **`0.08851`** (`0.089 / 0.066 / 0.121 / 0.090`) | **`9,622.64`** (**`4,149.57`**) | **`6,658.20`** (**`2,705.68`**) | **`374.50`** / `12.50%` | `0.00%` | `0.000` / `0.478` | **`20.0% / 4.0% / 5.0% / 4.5%`** |

---

## Diagnostic Analysis: Positive Gains vs. Falsified Hypotheses

### What Worked

1. **Skew-Orthogonal `J_512` Input/Output Decoupling:** Eliminated Layer-0 self-token logit spikes identically across all `49,152` tokens without destroying nearest-neighbor semantic structure.
2. **Half-Split `(j, j + 32)` RoPE Rotary-Pair Grouping:** Reduced `attention_qk` relative L2 quantization distortion by `4.2x` (`0.27761` in Round 1 -> `0.10869` in Round 2 -> `0.06610` in Round 5), keeping positional phase offsets intact under discrete quantization.
3. **Fisher / Activation-Covariance-Weighted Product-VQ and 2-Stage Residual VQ:** Moving from unweighted 1-bit VQ (`0.4302` distortion) to 4-bit Fisher-PVQ (`0.1240` distortion) and 6-bit 2-stage Residual Fisher-PVQ (`0.0885` distortion, residual damping `0.62`) monotonically improved out-of-domain perplexity when paired with calibrated priors.
4. **Differential RoPE Copy Induction (`Sharp Match - Uniform Mean`):** Pairing 4 sharp low-frequency RoPE prefix-matching heads (`j = 16..31`, where `rope_theta = 100000.0` drifts `< 0.15 rad` across 100 positions) against 4 uniform baseline heads (`W_q ~ 0, W_k ~ 0`) with identical `v_proj` and negated `o_proj` readout blocks cancelled diffuse background vocabulary drift on non-repeating prose while enabling `12.50%` to `29.17%` local arbitrary-token induction copying.
5. **Channel-512 Log-Unigram Temperature Calibration and Double-Newline Suppression (Round 4 -> Round 5):** Diagnosing Round 4 revealed that final `RMSNorm` scaled the steady positive channel-512 beacon to `~9.8`, multiplying `prior_col_scale = 0.55` into `[-35, +35]` unigram logits that drowned contextual hidden states and caused `\n\n` greedy collapse (`rep_4gram_rate = 0.8112`). Lowering `prior_col_scale` to `0.115` and capping pure blank-line token priors (`suppress_newline_spam = True`) cut C4 token PPL by `23.3%` (`8,682.29 -> 6,658.20`), cut WikiText-2 token PPL by `20.4%` (`12,083.36 -> 9,622.64`), reduced 4-gram repetition from `0.8112` to `0.4780`, and improved Rung-2 accuracy across ARC-Challenge (`16.0% -> 20.0%`), GSM8K (`0.0% -> 4.0%`), and MATH (`0.0% -> 5.0%`).

### What Failed / Negative Findings

1. **1-Bit Single-Stage K-Means VQ Bottleneck (Round 1):** Quantizing `8`-dim sub-vectors with a single `K = 256` codebook (`1.0227` bits/param) produced `0.5902` SwiGLU MLP distortion and `0.5453` OV readout distortion while splitting `(j, j + 32)` RoPE coordinates across separate sub-vectors, limiting C4 PPL to `15,649.18` and causing punctuation/digit repetition (`rep_4gram_rate = 0.7480`).
2. **Low-Ridge Closed-Loop Interpolation Overfitting (Round 2):** A 12-layer network exposes `12 * (640 + 1792) = 29,184` linear readout columns per token. Solving closed-loop Cholesky readouts on `320 * 64 = 20,480` conditioning tokens with weak Tikhonov regularization (`ridge_o = 0.24, ridge_d = 0.30`) memorized the conditioning set (`train_nll: 15.79 -> 0.4732`), producing coherent in-domain sentences with `45.31%` `<EOS>` termination and `0.1886` 4-gram repetition, but degrading out-of-domain WikiText-2 PPL from `16,644.61` to `21,030.94`. Expanding conditioning tokens to `32,768` (including `42` Python stdlib modules) and increasing Tikhonov regularization (`ridge_o = 4.0, ridge_d = 6.0`) restored out-of-domain generalization (`train_nll = 3.72`, unseen-essay local PPL `374.50`, C4 PPL `6,658.20`).
3. **Untempered `4.40` Final-Layer Copy Gain and Multi-Layer Induction Allocation:** Allocating RoPE copy-induction heads across Layers `8..11` or setting an untempered final-layer copy gain of `4.40` (`induction_copy_ratio = 2.6`) pushed local copy induction accuracy up to `29.17%`, but stalled closed-loop LogitBoost NLL improvement after Layer 8 and injected false-positive copy noise into natural prose (`local_disjoint_val_ppl > 650`). Restricting differential copy heads to Layer 11 with `induction_copy_ratio = 0.95` balanced prose PPL (`374.50` local / `6,658.20` C4) with `12.50%` local induction. On the external verifier's stricter long-range `rope_copy_induction_acc` probe, 64-dim per-head value rank + VQ readout quantization still fell short of rank-1 argmax over `49,152` tokens (`0.0%`), showing that exact arbitrary-token copying over a 49k vocabulary requires higher total value-subspace rank than `4 * 64 = 256` quantized dimensions.
4. **Raw Empirical Token-Frequency Priors and `pydoc` ASCII Table Attractors (Rounds 1 and 3):** Weighting unembedding priors directly by conditioning `tok_counts` assigned `-11.4`-nat penalties to valid English words absent from the 32k-token sample (fixed by blending `86%` smooth 2T BPE-Zipf + donor neutral-probe baseline with `14%` empirical counts). In Round 3, unstripped `+=======+` reStructuredText tables inside `pydoc_data.topics` created `# +=======+` greedy loops on code and science prompts (fixed via `_clean_prose_text()` line filtering in `conditioning_corpus.py`).

---

## Reproducibility: Exact CLI Commands and Seeds

All synthesis runs are 100% deterministic (`corpus seed = 20261219`, residual-tail seed `505`, layer SwiGLU atom seeds `2000 + layer_idx`, VQ K-Means seeds `1001`, `1002`, `3000 + 10 * layer_idx + k`, `4000 + 20 * layer_idx + k`). Each round runs in `52s - 89s` on Apple Silicon CPU + MPS (`mps_gpu.lock`) and automatically deletes the ephemeral `.safetensors` checkpoint immediately after external verification (`--delete-checkpoint-after-eval --no-leaderboard-update`).

Set paths from the repository root:

```sh
PY=/Users/max/Desktop/muat/.worktrees/muat-project/.venv/bin/python
REPO=/private/tmp/muat-fs-hillclimb/repo/04_weight_decoding/from_scratch_hillclimb
TRACK5=$REPO/tracks/track5_vq_codebook
SLOT=/private/tmp/muat-fs-hillclimb/eval_slot/track5
```

### Round 1: Coarse 1-Bit Single-Stage K-Means VQ (`K = 256, b = 8`)

```sh
$PY $TRACK5/synthesize_vq_transformer.py --round 1 --preset r1_coarse_vq256 --out-dir $SLOT
$PY $REPO/verifier/verify_from_scratch_external.py \
  --candidate-dir $SLOT --track-id track5 --round 1 --run-id coarse_vq256_d640 \
  --delete-checkpoint-after-eval --no-leaderboard-update
```

### Round 2: 3-Bit 2-Stage RoPE-Pair Residual Product-VQ + Closed-Loop Readout

```sh
$PY $TRACK5/synthesize_vq_transformer.py --round 2 --preset r2_pvq_rope_closedloop --out-dir $SLOT
$PY $REPO/verifier/verify_from_scratch_external.py \
  --candidate-dir $SLOT --track-id track5 --round 2 --run-id pvq_rope_closedloop \
  --delete-checkpoint-after-eval --no-leaderboard-update
```

### Round 3: 4-Bit Fisher / Activation-Covariance PVQ + Extrapolated `z*`

```sh
$PY $TRACK5/synthesize_vq_transformer.py --round 3 --preset r3_fisher_pvq_zstar --out-dir $SLOT
$PY $REPO/verifier/verify_from_scratch_external.py \
  --candidate-dir $SLOT --track-id track5 --round 3 --run-id fisher_pvq_zstar \
  --delete-checkpoint-after-eval --no-leaderboard-update
```

### Round 4: 6-Bit 2-Stage Residual Fisher-PVQ + High-Gain Differential RoPE Copy

```sh
$PY $TRACK5/synthesize_vq_transformer.py --round 4 --preset r4_pareto_6bit_rvq --out-dir $SLOT
$PY $REPO/verifier/verify_from_scratch_external.py \
  --candidate-dir $SLOT --track-id track5 --round 4 --run-id pareto_6bit_rvq \
  --force-rung2 --delete-checkpoint-after-eval --no-leaderboard-update
```

### Round 5 (Best Verified Model): Prior-Calibrated 6-Bit Residual Fisher-PVQ + Balanced Differential Copy

```sh
$PY $TRACK5/synthesize_vq_transformer.py --round 5 --preset r5_prior_calibrated_diff_rvq --out-dir $SLOT
$PY $REPO/verifier/verify_from_scratch_external.py \
  --candidate-dir $SLOT --track-id track5 --round 5 --run-id prior_calibrated_diff_rvq_6bit \
  --force-rung2 --delete-checkpoint-after-eval --no-leaderboard-update
```

---

## Verbatim Fixed-Prompt Completions

### Best Overall Receipt: Round 5 (`receipts/round_005_prior_calibrated_diff_rvq_6bit.json`)

Metrics: `WikiText-2 PPL = 9,622.64` (`4,149.57` byte-norm), `C4 PPL = 6,658.20` (`2,705.68` byte-norm), `bits/param = 6.0455`, `relative_quantization_distortion_l2 = 0.088508`, `rep_4gram_rate = 0.4780`, `Rung-2 ARC-Challenge = 20.0%`, `GSM8K = 4.0%`, `MATH = 5.0%`.

- **`english_tides`** (`hit_eos=False`)
  - Prompt:
    ```text
    Explain in clear, simple English why the Moon causes two high tides on Earth every day:
    ```
  - Verbatim greedy completion:
    ```text


    The "None" clause, if present, the local namespace.

    The "False" clause, if present, the local namespace.  The "ffinally" clause, if there, the "except" statement is executed.  The "f case there is no is
    "finally" clause, if no
    " clause and the statement is executed.

    The "except" clause, if no
    " clause,finally" clause,
    ```

- **`english_vaccines`** (`hit_eos=False`)
  - Prompt:
    ```text
    Explain how vaccination trains the human immune system to recognize a pathogen:
    ```
  - Verbatim greedy completion:
    ```text


    object.__neg__(18888888888888888888887, the global namespace.  The "ffinally" clause, if any
       "__str()" and the binary mode, and the same same same same same as the
       "pow()" and "**" clause, if there there there there there is
    object.__rpow()" and "range" clause, if
    ```

- **`math_bakery`** (`hit_eos=False`)
  - Prompt:
    ```text
    Question: A bakery packs 14 muffins into each box. If it bakes 9 boxes in the morning and 6 boxes in the afternoon, then sells 175 muffins, how many muffins remain?
    Answer: Let's calculate step by step.
    ```
  - Verbatim greedy completion:
    ```text
     First, total crates = 8 +  #  #  #  #  #  #  #  #  #  #  #  #  #  #  #  #  #  #  #  #  #  #  #  #  #  #  #  # 8 =  # 8 +  # 8 +  # 8 +  # 8 +  # 8 +  # 
    ```

- **`math_train`** (`hit_eos=False`)
  - Prompt:
    ```text
    Question: A train travels at 65 miles per hour for 3 hours, pauses for 30 minutes, and then travels at 50 miles per hour for 2 hours. What is the total distance traveled in miles?
    Answer: Let's calculate step by step.
    ```
  - Verbatim greedy completion:
    ```text
     First, total crates =  The "f *i* is an instance of the same as the following following will will be

    The "finally" clause, if the "finally" clause, if the "finally" clause, if the "finally" clause, if there is

    The "finally" clause, if the "finally" clause, if the "finally" clause, if the "finally" clause, if
    ```

- **`python_merge_sorted`** (`hit_eos=False`)
  - Prompt:
    ```text
    def merge_sorted_lists(left: list[int], right: list[int]) -> list[int]:
        """Merge two ascending sorted integer lists into a single sorted list."""
    ```
  - Verbatim greedy completion:
    ```text
    [\n x 96 tokens]
    ```
    *(Exact JSON field: `"\n" * 96`)*

- **`python_balanced_brackets`** (`hit_eos=False`)
  - Prompt:
    ```text
    def is_balanced_brackets(text: str) -> bool:
        """Return True if (), [], and {} brackets in text are properly nested and closed."""
    ```
  - Verbatim greedy completion:
    ```text
    [\n x 96 tokens]
    ```
    *(Exact JSON field: `"\n" * 96`)*

### Best `<EOS>` Stopping and Low-Repetition Receipt: Round 2 (`receipts/round_002_pvq_rope_closedloop.json`)

Metrics: `eos_stop_rate = 0.45312` (`45.31%`), `rep_4gram_rate = 0.18855` (`18.86%`), `bits/param = 3.0455`, `relative_quantization_distortion_l2 = 0.298413`.

- **`math_train`** (`hit_eos=True`)
  - Verbatim greedy completion:
    ```text
     In the first leg, distance, distance. ( and5, distance = 55555 recorded consistent patterns across several provinces, where seismic waves supported long-term stability alongside crustal deformation. By comparing measurements from three independent stations, observers concluded that gradual changes in temperature, structure, and supply governed overall performance. Subsequent studies confirmed these findings and introduced standardized methods that remained in widespread use for decades.
    ```

- **`python_merge_sorted`** (`hit_eos=True`)
  - Verbatim greedy completion:
    ```text

    # tarfile in the module in the module of the module module as the module.
    ```

---

## Directory Contents

- `conditioning_corpus.py` - Deterministic `< 0.4s` disjoint multi-domain conditioning and held-out local validation builder.
- `vq_codebook.py` - Batched Apple Accelerate CPU K-Means, Half-Split RoPE-Pair Product-VQ, Fisher-Weighted PVQ, Residual-PVQ, and donor top-32 singular-value cosine auditor.
- `synthesize_vq_transformer.py` - End-to-end multi-donor gauge alignment, skew-orthogonal `d_target = 640` circuit assembly, closed-loop Natural-Gradient LogitBoost readout solver, and preset runner (`r1_coarse_vq256` through `r5_prior_calibrated_diff_rvq`).
- `git_push_track5.py` - Lock-coordinated (`git_repo.lock`) Track-5-only staging, binary guard, and rebase-push utility.
- `receipts/` - Immutable external verifier JSON receipts for Rounds 1 through 5 (`round_001` .. `round_005`).
