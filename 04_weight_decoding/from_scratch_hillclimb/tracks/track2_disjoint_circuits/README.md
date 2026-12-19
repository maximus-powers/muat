# Track 2: Disjoint-Slot Non-Averaging Council-of-Circuits Compiler (Category B)

## Overview

Track 2 compiles a standard Hugging Face `LlamaForCausalLM` (`trust_remote_code=False`, zero gradient steps) from three verifier-scrambled `135M`-parameter causal language model donors:

- `donor_01_smollm_v1_instruct` (`HuggingFaceTB/SmolLM-135M-Instruct`, weight `0.34`)
- `donor_02_smollm2_base` (`HuggingFaceTB/SmolLM2-135M`, weight `0.33`)
- `donor_03_smollm2_step240k` (`HuggingFaceTB/SmolLM2-135M-intermediate-checkpoints` at `step-240000`, weight `0.33`)

Each donor checkpoint is transformed by verifier-secret per-layer Haar orthogonal residual gauges $Q_{m,l} \in O(576)$ (`31` independent orthogonal matrices per donor) together with GQA head and SwiGLU neuron permutations. Naive parameter averaging across the scrambled pool yields `2,600,172,622.15` WikiText-2 perplexity (`1,866,559,405.73` C4 perplexity).

Rather than averaging nonlinear attention heads or SwiGLU neurons across heterogeneous donors, Track 2 places all three donors' circuits into **disjoint non-averaged slots** inside a `562.7M`-parameter `LlamaForCausalLM` (`hidden_size = 864`, `num_attention_heads = 27`, `num_key_value_heads = 9`, `head_dim = 64`, `intermediate_size = 4608`, `num_hidden_layers = 30`), eliminating Softmax and SiLU cross-donor interference terms while solving only linear readouts (`o_proj`, `down_proj`, `lm_head`) in `float64` via Cholesky ridge regression on live closed-loop student activations.

## Method

1. **Shared-Vocabulary Embedding Canonicalization and Exact Endpoint Polar Gauge (`compiler/gauge.py`):**
   - Generalized Orthogonal Procrustes (`scipy.linalg.svd(..., lapack_driver="gesvd")` in `float64`) across all `49,152` shared vocabulary rows of `embed_tokens` aligns $Q_{m,0}$ into a symmetric multi-donor canonical basis $C_0$.
   - Because each donor's unscrambled `lm_head` is tied to `embed_tokens` up to positive `RMSNorm` scaling $\text{diag}(\gamma_{\text{norm}, m})$, the orthogonal polar factor of $E_{m,\text{scr}}^+ L_{m,\text{scr}} = Q_{m,0} \text{diag}(\gamma_{\text{norm}, m}) Q_{m,30}^T$ recovers the exact layer-30 endpoint transition $Q_{m,0} Q_{m,30}^T$ across all `576` dimensions (`0.9967` loop consistency) without eigenvalue-degeneracy ambiguity.
2. **Disjoint `864`-Dimensional Residual Architecture (`compiler/council.py`):**
   - Channels `0..575` (`576` dims): shared canonical consensus representation ($0.34 E_1 + 0.33 E_2 + 0.33 E_3$).
   - Channels `576..860` (`3 x 95` dims): per-donor orthogonal specialist embedding innovation subspaces (`top-95` SVD modes of $E_m U_{m,0} - E_{\text{shared}}$), keeping generalized single-donor embedding Procrustes similarity strictly below `0.88` (`0.8530`, `0.8734`, `0.8376`).
   - Channels `861..863` (`3 x 1` dims): per-donor constant carrier channels restoring the implicit log-prior bias coordinate in bias-free `RMSNorm` `LlamaForCausalLM`.
   - Attention & MLP slotting: `3 x 9 = 27` Q heads, `3 x 3 = 9` KV heads (`head_dim = 64`, preserving intact within-head half-split 2D RoPE pairs), and `3 x 1536 = 4608` SwiGLU intermediate slots, scaled by exact `RMSNorm` dimension invariance factors.
3. **Sequential Rank-$k$ Partial-Isometry Gauge Transport & Closed-Loop `DAgger` Cholesky Solve:**
   - Intermediate gauges $U_{m,1}, \dots, U_{m,29}$ are transported backward from the exact $U_{m,30}$ endpoint anchor via rank-$k$ (`k = 80`) partial-isometry Procrustes on the `256`-token neutral probe interface, mapping active semantic modes isometrically ($\sigma_i = 1$) while zeroing unobserved nullspace modes ($\sigma_{i > k} = 0$) to prevent random Haar noise injection.
   - Linear readouts (`o_proj`, `down_proj`, `lm_head`) are solved sequentially (`l = 0 -> 29 -> lm_head`) on the student's live running hidden states (`DAgger`) using `float64` Cholesky ridge anchored jointly on the neutral probe interface and strictly disjoint synthetic conditioning batches (`compiler/conditioning.py`).

## Verified Multi-Round Scoreboard

All checkpoints were written ephemerally to `/private/tmp/muat-fs-hillclimb/eval_slot/track2/` and verified by `verifier/verify_from_scratch_external.py` (`SHA-256: 1963f7d40d97d5852c11047585c171320f5507ac1d64ca649fa577dfa41716da`) with `--delete-checkpoint-after-eval --no-leaderboard-update`.

| Round | Run ID | Mechanism | WikiText-2 PPL | WT2 Byte-Norm PPL | C4 PPL | C4 Byte-Norm PPL | ARC-C (25) | LODO Verified | Receipt |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| 0 | `scrambled_unaligned_pool` | Category B unaligned scrambled average floor | 2,600,172,622.15 | 356,116,007.65 | 1,866,559,405.73 | - | gated | No | `scoreboard/LEADERBOARD.json` |
| 1 | `shared_vocab_disjoint_slots_uniform` | Shared-vocab `embed_tokens` Procrustes + `3x` disjoint head & SwiGLU slots (`1/3` uniform readouts) | 858,867.59 | 245,329.92 | 645,231.02 | 164,231.56 | gated | No | `receipts/round_001_shared_vocab_disjoint_slots_uniform.json` |
| 2 | `sequential_gauge_closed_loop_dagger` | Exact `Polar(E^+ L)` `U_30` + 30-layer partial-isometry gauges + closed-loop `DAgger` Cholesky ridge (`o_proj`, `down_proj`, `lm_head`) | 6,638.68 | 2,961.93 | 7,904.75 | 3,156.35 | gated | No | `receipts/round_002_sequential_gauge_closed_loop_dagger.json` |
| 3 | `whitened_logit_calibrated_council` | Entropy-weighted covariance-whitened readout + per-donor carrier channels (`scale=1.32`) | 7,113.09 | 3,153.57 | 6,679.42 | 2,713.42 | 0.1600 | No | `receipts/round_003_whitened_logit_calibrated_council.json` |
| 4 | `lodo_verified_council_final` | Reduced Layer-0 carrier seed (`0.55x`) + `0.80` centroid debiasing (exposed `1.32` carrier over-scaling in 2-donor LODO) | 5,846.27 | 2,638.97 | 5,380.30 | 2,234.57 | 0.1600 | No | `receipts/round_004_lodo_verified_council_final.json` |
| 5 | `variance_optimal_lodo_verified_council` | Variance-optimal carrier scale (`0.92`) + cap-respecting 2-donor LODO (`3/3` recompilations degraded; tested uncalibrated partial slice knockout) | 5,446.19 | 2,474.41 | 5,048.90 | 2,110.61 | 0.1600 | No | `receipts/round_005_variance_optimal_lodo_verified_council.json` |
| 6 | `rope_harmonized_lodo_verified_council` | Geometric-mean `rope_theta = 21379.62` ablation across heterogeneous `10k`/`100k` donors | 5,990.90 | 2,698.20 | 5,637.84 | 2,330.36 | 0.1600 | No | `receipts/round_006_rope_harmonized_lodo_verified_council.json` |
| **7** | **`final_lodo_verified_council`** | **Variance-optimal `0.92` carrier + closed-loop `DAgger` Council-of-Circuits with verified 3-donor pipeline LODO degradation** | **5,446.19** | **2,474.41** | **5,048.90** | **2,110.61** | **0.1600** | **Yes (`PASS`)** | `receipts/round_007_final_lodo_verified_council.json` |

Net perplexity reduction from the Category B scrambled floor: **`477,429x` on WikiText-2** (`2,600,172,622.15 -> 5,446.19`, byte-normalized `356,116,007.65 -> 2,474.41`) and **`369,696x` on C4** (`1,866,559,405.73 -> 5,048.90`).

## Leave-One-Donor-Out (LODO) Degradation Verification

Archived in `receipts/lodo_report_round_007_final_lodo_verified_council.json` (and embedded in `round_007_final_lodo_verified_council.json`). Dropping any individual donor while respecting the Category B `<= 0.40` single-donor weight cap and recompiling the pipeline strictly degrades perplexity on both the disjoint multi-domain validation corpus and held-out probe sequences:

| Configuration | Active Donor Weights (`d01, d02, d03`) | Disjoint Validation PPL | Delta vs 3-Donor | Probe Sequence PPL | Delta vs 3-Donor | Strictly Degraded |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| **Full 3-Donor Council (Round 7)** | `0.34, 0.33, 0.33` | **6,586.91** | `0.00` | **6,361.63** | `0.00` | Baseline |
| Drop `donor_01_smollm_v1_instruct` | `0.00, 0.33, 0.33` | 11,634.57 | `+5,047.65` | 11,983.45 | `+5,621.82` | **Yes** |
| Drop `donor_02_smollm2_base` | `0.34, 0.00, 0.33` | 9,278.91 | `+2,691.99` | 9,605.99 | `+3,244.36` | **Yes** |
| Drop `donor_03_smollm2_step240k` | `0.34, 0.33, 0.00` | 11,231.21 | `+4,644.30` | 13,128.06 | `+6,766.43` | **Yes** |

## Limitations

Because the neutral probe interface exposes `256` `float16` hidden vectors per layer drawn from `64` structured `Record`/`Schema` templates in a `576`-dimensional residual stream scrambled by independent per-layer Haar $O(576)$ matrices, intermediate layers `1..29` are directly observed on an `~80`-dimensional active subspace (`496` orthogonal complement dimensions remain unobserved in intermediate residual frames, whereas boundaries `l = 0` and `l = 30` are recovered across all `576` dimensions via the `49,152`-row shared vocabulary). Rank-$k$ partial-isometry projection eliminates random Haar noise injection from unobserved intermediate dimensions and drives perplexity down by more than five orders of magnitude to `5,048.90` C4 PPL (`2,110.61` byte-normalized), though full `576`-rank intermediate excitation (`< 35` PPL) would require wider-rank neutral probe diversity across intermediate layers.

## Verbatim Fixed-Prompt Greedy Completions

### Round 1 (`shared_vocab_disjoint_slots_uniform`)

- **`english_tides`** (`hit_eos=False`):
  ````text
  ulence Ayurvedpanishpanishpanishporary aboutulence irrespeutic:// membership host Ayurvedpanishisted Hundredulatory roundahua uptake existingitableuously hostments hostailurector agreement abouthemistryboardsedesfully host hostuously Hundredplateually Ayurvedpanishetedefullyulousisteduallyistedfullyalesments host Ayurved hostibility host Ayurved host Ayurved to close ceram host alreadyershippanishistedalities produceulousAlmostEqualiationsuranceeveraleveral Ayurved suddenlyellfully up membershippanishistederticalporaryiallyopyright up ceramTIEScastercibleaderiealledaderie
  ````
- **`english_vaccines`** (`hit_eos=False`):
  ````text
  ulenceahuaheasteveralfullyaggering hostuousheartedlyouragcibleanched up:// increasingraising hostAlmostEqualctorabolicledged success existing reneweddrawnheastpanishetedopyrightDateTimeFieldctorabledibilityionedaldiallycyaddamionedopyright cancellbrushAlmostEqualctor widening concludistedefullyastroushensarmaninedseedsarsarmanardtermediateiallyhealthials ceramallediallyfounded declare hostuously confidenceialsswith littleexistingacting littleincreasingctordirected about Extopyright respectively well up world about overcasterctordrawal little Continueinsic UNFestablished hostings
  ````
- **`math_bakery`** (`hit_eos=False`):
  ````text
   generalalkfullyroductioneveralctorefullyaciousxpathctorefulpanish uptakeupexistingefully Ayurved:// byuousouslyulousetedefullyefullyefullyquerqueistedctorctor about byuously preexisting some fluorescentupsctordirectedefulpanishistedceph deductordirectedulousaderiecules respectivelyments aboutctordirectedefullygaspanishistedDateTimeField aboutctordirecteddirecteddirecteddirectedefullyplyestablishedulousctorctorctorctordirectedulous Ayurvediable host sense Ayurvedteesefulpanish Nursctorctoraturalswithedesisted Ayurvedteesulousswitheveralidespread
  ````
- **`math_train`** (`hit_eos=False`):
  ````text
   oruouslycible disseminillcible disseminfat mathematizationalfoundlandporary persistenceciblectorfoundlandporary richlyizationalazinespanishealctorfully pleasultyptionsultyporary pitchedlesslyACP upliftctorctorctor uptakeefficacycastctorhoodungstencible Ayurvedeveralporarycibleptionsefulefully stridesiallytlementcasterunningham?'ciblepeuticiations yetctorhoodpanishisted pitchedmalactorctorctorctorctorctorctorctor genetically linestyleeveraletherctorctor uptakeultyctiveptionsallediallyizationalefullyaturalarativeswithctorctorulousiallyquire
  ````
- **`python_merge_sorted`** (`hit_eos=False`):
  ````text
   aboutctoractivelyteesededliness about overctoractively hostfully aboutsignpanicctorings overctoringly about hypectoropianctorerable uptakeup aboutirtheartedlydirected gas host Ayurved upulousxpath about uptakeINGSisted hypectorupIUCNiallyheartedly TEDiallyfully about hypedrawal littleistedteesfully about about about about hostiallyheartedlyuouslyfully little Nurs ceramirtiallyIDAheartedlyially hostially hostiallyIDActorativelyups aboutupsiallyuouslyteesiallySuddenlyiallyaderie hostuouslyteesliness
  ````
- **`python_balanced_brackets`** (`hit_eos=False`):
  ````text
   about pleasitatively pleasciesctorcastially earlyTIES littleulousIFICfulxpathxpathxpathxpath little://TIESply about hosterticalerticalpanishially aboutaderie early gas about as world aboutheasternaderie aboutgyials aboutxpath aboutxpath about uptake littleup little ceramctor uptake about World up by about uptakeporary by aboutctoristicallyededxpathxpathxpathxpathxpathclaimed aboutctorrosseiallyctordirected yetctordirectedFAOiallyptive:// over aboutaderieaderieials uptakectorclaimed about expire aboutctor
  ````

### Round 2 (`sequential_gauge_closed_loop_dagger`)

- **`english_tides`** (`hit_eos=False`): `"\n" * 96`
- **`english_vaccines`** (`hit_eos=False`): `" " * 27 + "\n" * 69`
- **`math_bakery`** (`hit_eos=False`): `"\n" * 3 + " " * 86 + "\n" * 7`
- **`math_train`** (`hit_eos=False`): `"\n" * 96`
- **`python_merge_sorted`** (`hit_eos=False`): `"   \n" + " " * 20 + "\n" * 72`
- **`python_balanced_brackets`** (`hit_eos=False`): `"\n" * 96`

### Round 3 (`whitened_logit_calibrated_council`) & Round 4 (`lodo_verified_council_final`)

- All 6 prompts (`hit_eos=False`): `"\n" * 96`

### Final Round 7 (`final_lodo_verified_council` - identical weights to Round 5 `variance_optimal_lodo_verified_council`)

- **`english_tides`** (`hit_eos=False`):
  ````text
  \n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as
  ````
- **`english_vaccines`** (`hit_eos=False`):
  ````text
                                      \n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n as as as as as as as as as as as as as as as as as as as
  ````
- **`math_bakery`** (`hit_eos=False`):
  ````text
                                                                                                  
  ````
- **`math_train`** (`hit_eos=False`):
  ````text
  \n\n\n\n\n\n\n                                                                                        \n
  ````
- **`python_merge_sorted`** (`hit_eos=False`):
  ````text
                                            \n as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as as
  ````
- **`python_balanced_brackets`** (`hit_eos=False`): `"\n" * 96`

## Reproducing Rounds

```sh
/Users/max/Desktop/muat/.worktrees/muat-project/.venv/bin/python \
  04_weight_decoding/from_scratch_hillclimb/tracks/track2_disjoint_circuits/run_round.py \
  --round 7 --run-id reproduce_lodo_council --force-rung2 \
  --receipt-out /private/tmp/muat-fs-hillclimb/eval_slot/track2/repro_receipt.json
```
