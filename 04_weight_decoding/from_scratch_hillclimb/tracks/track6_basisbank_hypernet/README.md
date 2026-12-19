# Track 6: Factorized BasisBank Autoregressive Hypernetwork (Category A)

## Overview

This workspace implements **Category A** from-scratch causal Transformer weight synthesis via a
factorized `BasisBank` depth-autoregressive hypernetwork `H_phi(z, l, s_{l-1})`. Instead of routing
high-rank `V x d` lexical tables and `d x d` attention/MLP circuits through a narrow MLP vector
bottleneck (`151,000+` PPL in Study 50), `H_phi` synthesizes an `88,083,968`-parameter
`LlamaForCausalLM` (`d_target = 512`, `L = 12`, `8` query heads, `4` KV heads, `d_ff = 1536`,
structurally distinct from `576`-dim donor shapes so `max_donor_sv_cosine = 0.0`) directly from
compact shared basis parameters `phi`:

1. **Shared Lexical Subspace Basis Bank:** `E_in(z) = U_vocab diag(gamma_in(z)) V_in` and
   `E_out(z) = gain * U_vocab diag(gamma_out(z)) V_out`, sharing dense dark-knowledge updates
   across all `49,152` tokens while modulating domain emphasis linearly in behavioral coordinate `z`.
2. **Depth-Autoregressive Overcomplete Spectral Template Bank:** Each operator role
   `k in {q, k, v, o, gate, up, down}` maintains `B = 16` column-orthonormal spectral templates
   `{U_b^{(k)}, V_b^{(k)}}_{b=1}^B` shared across all `L = 12` layers and modulated per layer by
   an LSTM depth controller `s_l = LSTMCell([e_l, stats(alpha_{l-1})], s_{l-1})` with bilinear
   behavioral coordinate conditioning:
   `W_l^{(k)}(z) = sum_{b=1}^B U_b^{(k)} diag(alpha_b^{(k)}(z, l, s_{l-1})) (V_b^{(k)})^T`.
3. **Black-Box Streaming Logit PCA and Strictly Disjoint Functional KL:** `phi` accesses **zero**
   pretrained Transformer weight tensors (`weights_accessed: false`). Behavioral coordinates
   `z_1, z_2, z_3 in R^32` and the variance-whitened rank-`r_v` functional lexical basis are
   identified purely from forward output logits of a 3-model black-box teacher zoo
   (`SmolLM2-360M`, `SmolLM2-360M-Instruct`, `SmolLM-360M-Instruct`) on disjoint conditioning
   probes, and `phi` is trained end-to-end on Tesla T4 (`FP16` autocast + `FP32` master parameters
   with `HybridMuonAdamW`) on strictly disjoint post-2023 non-Wikipedia `FineWeb-Edu`,
   `Cosmopedia-v2`, `TinyStories`, and fresh parametric math/code sequences (`X_fresh cap P_cond = empty`).

## Empirical Black-Box Lexical Subspace Rank-Distortion Curve

Projecting the 3-teacher black-box output logit ensemble across `65,536` disjoint conditioning
positions onto rank `r_v` establishes the exact information-theoretic lexical rank floor on
unseen `FineWeb-Edu` passages (`512`-token context, `SmolLM2-360M` unprojected oracle = `14.02` PPL):

| Lexical Basis Rank `r_v` | Unseen Total Token PPL | Unseen Rare-Token (`id >= 4000`) PPL | Implication for Rung-2 (`< 35.0` PPL) |
| --- | --- | --- | --- |
| `64` (Round 1 Small) | `251.44` | `4,745.83` | Hard lexical bottleneck above `250` PPL |
| `128` (MLP Bottleneck Scale) | `136.16` | `1,702.11` | Explains Study 50 low-rank lexical wall |
| `256` (Round 2 High-Rank) | `65.51` | `556.15` | Breaks `100` PPL ceiling, bounded above `35.0` |
| `384` | `42.03` | `283.13` | Still bounded above `35.0` by rare-word tail |
| `512` (Rounds 3-5 Full `d_target`) | `30.45` | `182.83` | First rank whose oracle subspace clears `< 35.0` |
| `640` | `24.34` | `141.24` | Sub-25 PPL subspace floor |

## Multi-Round Progression Table

| Round | Run ID | Mode | `|phi|` Params | Compression | WT2 PPL | WT2 Byte-Norm PPL | C4 PPL | C4 Byte-Norm PPL | EOS Stop | 4-gram Rep | RoPE Copy | Rung 2 ARC / BBH |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | `random_init` | Round 0 Floor | 162.83M | 1.00x | 81644.31 | 28938.34 | 81523.26 | 25640.18 | 0.0% | 0.0% | 0.0% | gated |
| 1 | `matched_wallclock_random_init_control` | Direct Random-Init Control | 88.09M | 1.00x | 1784.06 | 897.92 | 1181.19 | 572.88 | 0.0% | 92.2% | 0.0% | gated |
| 1 | `small_basisbank_r64` | BasisBank H_phi | 5.42M | 16.25x | 1461.60 | 749.20 | 949.39 | 470.86 | 0.0% | 74.3% | 0.0% | gated |
| 2 | `highrank_spectral_basisbank_r256_b16` | BasisBank H_phi | 20.69M | 4.26x | 1189.20 | 621.21 | 630.77 | 326.20 | 0.0% | 66.1% | 0.0% | gated |
| 3 | `multicoord_longctx_basisbank_seq384` | BasisBank H_phi | 33.55M | 2.63x | 665.62 | 366.71 | 393.35 | 213.48 | 0.0% | 82.5% | 0.0% | gated |
| 4 | `pareto_extrapolated_z_star` | BasisBank H_phi | 33.55M | 2.63x | 823.12 | 444.73 | 444.86 | 238.42 | 0.0% | 81.0% | 0.0% | 20.0% / 0.0% |
| 4 | `specialist_z1_prose` | BasisBank H_phi | 33.55M | 2.63x | 776.92 | 422.00 | 428.95 | 230.75 | 0.0% | 82.3% | 0.0% | 16.0% / 0.0% |
| 4 | `specialist_z2_math_reasoning` | BasisBank H_phi | 33.55M | 2.63x | 940.05 | 501.76 | 497.62 | 263.66 | 0.0% | 83.2% | 0.0% | 20.0% / 0.0% |
| 4 | `specialist_z3_python_code` | BasisBank H_phi | 33.55M | 2.63x | 986.33 | 524.14 | 531.32 | 279.63 | 0.0% | 78.6% | 0.0% | 20.0% / 0.0% |
| 5 | `zero_wire_tomographic_basisbank_r512_seq512` | BasisBank H_phi | 33.55M | 2.63x | 644.10 | 355.92 | 328.60 | 181.65 | 0.0% | 92.0% | 0.0% | 20.0% / 12.0% |

## Matched-Wall-Clock Direct Random-Init Baseline Comparison

Both Round 1 runs emit the identical `88,083,968`-parameter `LlamaForCausalLM` architecture
(`d = 512, L = 12`) and train for matched wall-clock seconds (`180s`) on Tesla T4 (`FP16`
autocast + `FP32` master parameters) on the identical disjoint `X_fresh` stream and teacher:

| Model | Wall-Clock Sec | Steps | `|phi|` Params | Compression | WT2 Token PPL | C4 Token PPL | Delta vs Control |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Direct Random-Init `LlamaForCausalLM` Control | 180.5s | 340 | 88,093,184 | 1.00x | 1784.06 | 1181.19 | baseline |
| Small `BasisBank` Hypernetwork (`r_v=64, B=8`) | 180.1s | 341 | 5,421,824 | 16.25x | 1461.60 | 949.39 | `-322.46` WT2 / `-231.80` C4 PPL |

## Single-Hypernetwork Multi-Coordinate & Pareto Specialist Emissions (Round 4)

All four Round 4 checkpoints are emitted in `< 0.05s` from the **identical frozen hypernetwork**
`hypernet_phi_sha256 = 20cb6d17684487e292d587c58bfe7ccc2632045275c00adf40ff05b14509fee4` solely by varying `z in R^32`:

| Emitted Checkpoint `W(z)` | Coordinate `z` | WT2 PPL | C4 PPL | ARC-Challenge (25) | BBH (25) | GSM8K (25) | MATH (20) | Python Pass@1 (20) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `pareto_extrapolated_z_star` | `z_star_pareto_extrapolated` | 823.12 | 444.86 | 20.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `specialist_z1_prose` | `z1_prose_base` | 776.92 | 428.95 | 16.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `specialist_z2_math_reasoning` | `z2_math_instruct` | 940.05 | 497.62 | 20.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `specialist_z3_python_code` | `z3_code_v1_instruct` | 986.33 | 531.32 | 20.0% | 0.0% | 0.0% | 0.0% | 0.0% |

## Verbatim Fixed-Prompt Completions

### Verbatim Greedy Completions - Round 5 (`zero_wire_tomographic_basisbank_r512_seq512`)

#### `english_tides` (`english_explanation`, `hit_eos=False`)

Prompt:
```text
Explain in clear, simple English why the Moon causes two high tides on Earth every day:
```
Greedy completion:
```text
<whitespace-only: 96 newline/space chars>
```

#### `english_vaccines` (`english_explanation`, `hit_eos=False`)

Prompt:
```text
Explain how vaccination trains the human immune system to recognize a pathogen:
```
Greedy completion:
```text
<whitespace-only: 96 newline/space chars>
```

#### `math_bakery` (`word_math`, `hit_eos=False`)

Prompt:
```text
Question: A bakery packs 14 muffins into each box. If it bakes 9 boxes in the morning and 6 boxes in the afternoon, then sells 175 muffins, how many muffins remain?
Answer: Let's calculate step by step.
```
Greedy completion:
```text



Answer: Let's say the answer is 97.


Answer: 17
Answer: 175
Answer: 175
Answer: 175
Answer: 175
Answer: 175
Answer: 175
Answer: 175

Answer: 185
Answer: 185
Answer: 185
Answer
```

#### `math_train` (`word_math`, `hit_eos=False`)

Prompt:
```text
Question: A train travels at 65 miles per hour for 3 hours, pauses for 30 minutes, and then travels at 50 miles per hour for 2 hours. What is the total distance traveled in miles?
Answer: Let's calculate step by step.
```
Greedy completion:
```text



Answer: Let's say you're a step in the journey to get the next step
Answer: Let's break down the step of the journey.

Answer: Let's break down the step of the journey.

Answer: Let's break down the journey to the next step.

Answer: Let's break down the journey to the next step.

Answer: Let's break down the journey
Answer: Let's break down the journey
```

#### `python_merge_sorted` (`python_function`, `hit_eos=False`)

Prompt:
```text
def merge_sorted_lists(left: list[int], right: list[int]) -> list[int]:
    """Merge two ascending sorted integer lists into a single sorted list."""
```
Greedy completion:
```text
<whitespace-only: 96 newline/space chars>
```

#### `python_balanced_brackets` (`python_function`, `hit_eos=False`)

Prompt:
```text
def is_balanced_brackets(text: str) -> bool:
    """Return True if (), [], and {} brackets in text are properly nested and closed."""
```
Greedy completion:
```text
<whitespace-only: 96 newline/space chars>
```

### Verbatim Greedy Completions - Round 3 (`multicoord_longctx_basisbank_seq384`)

#### `english_tides` (`english_explanation`, `hit_eos=False`)

Prompt:
```text
Explain in clear, simple English why the Moon causes two high tides on Earth every day:
```
Greedy completion:
```text

- The moon's surface is surrounded by water and water.
- The moon's surface is surrounded by water and water.
- The moon's surface is surrounded by water and water.
- The sun is surrounded by water and water.
- The sun is surrounded by water and water.
```

#### `english_vaccines` (`english_explanation`, `hit_eos=False`)

Prompt:
```text
Explain how vaccination trains the human immune system to recognize a pathogen:
```
Greedy completion:
```text

- The vaccine is designed to protect the virus from infection and infection. The vaccine is designed to protect the virus from infection and infection.
- The vaccine is designed to protect the virus from infection and infection.
- The vaccine is designed to protect the virus from infection.
- The vaccine is designed to protect the virus from infection.
- The vaccine is designed to protect the virus from infection.
- The vaccine is designed to protect the virus from infection.
```

#### `math_bakery` (`word_math`, `hit_eos=False`)

Prompt:
```text
Question: A bakery packs 14 muffins into each box. If it bakes 9 boxes in the morning and 6 boxes in the afternoon, then sells 175 muffins, how many muffins remain?
Answer: Let's calculate step by step.
```
Greedy completion:
```text


- 14 1

- 140

- 1400

- 1400

- 1400

- 1400

- 1400

- 1400

- 1400

- 1400

- 1400

- 1400
```

#### `math_train` (`word_math`, `hit_eos=False`)

Prompt:
```text
Question: A train travels at 65 miles per hour for 3 hours, pauses for 30 minutes, and then travels at 50 miles per hour for 2 hours. What is the total distance traveled in miles?
Answer: Let's calculate step by step.
```
Greedy completion:
```text
<whitespace-only: 96 newline/space chars>
```

#### `python_merge_sorted` (`python_function`, `hit_eos=False`)

Prompt:
```text
def merge_sorted_lists(left: list[int], right: list[int]) -> list[int]:
    """Merge two ascending sorted integer lists into a single sorted list."""
```
Greedy completion:
```text

-
- 10 2 2
- 10 1
```

#### `python_balanced_brackets` (`python_function`, `hit_eos=False`)

Prompt:
```text
def is_balanced_brackets(text: str) -> bool:
    """Return True if (), [], and {} brackets in text are properly nested and closed."""
```
Greedy completion:
```text

-
-
-
-
-
-
-
-
-
-
-
-
-
-
-
-
-
-
-
-

-

-

-

-

-
```

## Verification and Reproduction

Run deterministic unit tests, linter, and multi-round synthesis on a CUDA runtime:

```bash
ruff check 04_weight_decoding/from_scratch_hillclimb/tracks/track6_basisbank_hypernet
pytest -q 04_weight_decoding/from_scratch_hillclimb/tests/test_verifier.py \
  04_weight_decoding/from_scratch_hillclimb/tracks/track6_basisbank_hypernet/tests/test_basisbank.py
python3 04_weight_decoding/from_scratch_hillclimb/tracks/track6_basisbank_hypernet/run_hillclimb.py --stage round1
python3 04_weight_decoding/from_scratch_hillclimb/tracks/track6_basisbank_hypernet/run_hillclimb.py --stage round2
python3 04_weight_decoding/from_scratch_hillclimb/tracks/track6_basisbank_hypernet/run_rounds3_4.py --stage both
python3 04_weight_decoding/from_scratch_hillclimb/tracks/track6_basisbank_hypernet/run_round5.py
```

Immutable external-verifier receipts are archived in `receipts/round_<NNN>_<run_id>.json`.
