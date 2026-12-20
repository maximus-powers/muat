# Experiment catalog and offline replay

From the repository root, with Python, NumPy, SciPy and CPU PyTorch available, run

```sh
python -m tooling.prescale_readiness replay --verify
```

Use `--repo-root PATH` for another plain source tree, `--json-out FILE` to
save the JSON printed to stdout, and `--require-fidelity-benchmark` to make
the optional fidelity report mandatory. The [saved report](offline_replay_summary.json)
uses repository-relative names. The command needs no Git metadata, network,
weights or private run directory. It checks input digests and study results
on each run. With `--verify` it also checks the saved report, with absolute
tolerance 1e-10 on floating-point results and exact digest agreement.
**51/51 replayed studies (50 held-out studies and 1 closed-confirmation development falsification, 269/269 historical checksums).**
A replay verifies the evidence, including failures. Study 50 never opened
its confirmation panel.
The [export table](_export_pins.py) pins 19 study inventories and their
outputs independently of the saved report. The [circuit studies](#expert-routing-placement-and-architecture)
add three exports and the [atlas and receiver comparisons](#from-six-charts-to-one-receiver)
add two. [Studies 48-51](#routing-prediction-and-whole-model-synthesis)
add three scored studies and one frozen development result. The other 23 studies
retain their historical checks.
The [path mapping](replay.py) keeps the checksum
inputs for relocated files. The [legacy workspace](#historical-study-paths)
reconstructs 81 files across three earlier packages.

Start with the [six-chart atlas and receiver tests](#from-six-charts-to-one-receiver),
the earlier [atlas and compiler results](#atlas-and-compiler-results),
the [upstream ARC comparisons](#arc-challenge-on-a-shared-panel) or the
[study index](#study-index). The index also includes earlier experiments
outside the 51 required studies.

## Linux x86_64 replay verification

The reference environment uses CPython 3.12.16, NumPy 2.4.6, SciPy 1.17.1
and PyTorch 2.8.0+cpu. The [historical package reconstruction](releases.py)
restores earlier sources in a temporary directory. The [portable scorers](exports.py)
use authenticated copies of behavioral-algebra 0.7.1 and weight-decoding
1.0.0rc3. They must verify a held-out export. A development freeze alone fails this check.

The [inventory reader](comparisons.py) authenticates sources before execution.
Studies 20, 24, 25 and 28 receive the pinned receipt digest as
`--claim-commitment`. Other exports use their frozen signature or an
independently pinned commitment file. The blueprint reads its sibling pilot
at the original relative path. Study 42 alone gets the two [atlas helpers](fixtures/wild-hub-10k/)
from revision `04e7abc7eea9` after both hashes pass. Study 38 uses its own
current helpers. Local checks cannot establish who granted an authorization
or inspect a remote claim store.

A second verified environment uses Python 3.12, NumPy 1.26.4, SciPy 1.14.1
and PyTorch 2.8.0+cpu. For a plain archive with network sockets blocked,
use the following settings.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NPY_DISABLE_CPU_FEATURES="AVX512F,AVX512CD,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL"
python -m tooling.prescale_readiness replay --verify
python -m tooling.prescale_readiness.replay --verify
```

For the NumPy 2.4.6 historical pytest suite, set
`NPY_DISABLE_CPU_FEATURES=X86_V4,AVX512_ICL,AVX512_SPR` before starting
Python. Those tests require exact equality for historical confidence bounds.

The command writes a JSON report to stdout. Floating-point dispatch can
change the last digits of recomputed statistics. The saved input hashes
remain exact. NumPy 2.5 can change the historical design matrix enough to
fail its frozen hash. On Darwin arm64 with Apple Accelerate, all 51/51
studies and 269/269 historical checksums pass `replay --verify`; Study 49's
standalone `score_frozen.py --verify` compares serialized JSON bytes
verbatim and differs at the `1e-16` to `3e-14` float64 rounding level on
one development sensitivity MSE and six of 252 held-out worker metric
dictionaries, which `replay --verify` checks within `1e-12` relative and
absolute tolerance while preserving exact SHA-256 bindings. To run
Study 49's pre-confirmation unit fixtures separately after held-out
exports are present, copy the directory without `heldout.json.gz` and
`heldout.sha256` before invoking `pytest`.

## Routing, prediction and whole-model synthesis

### Study 48. Does faster routing lower decode cost?

The [held-out workload](../../04_weight_decoding/E_empirical_large_experiments/triton_cuda_sublinear_ultra_circuit_engine_and_vllm_plugin/PROTOCOL.md) changed the seed, prompt, context
length and batch sizes. The product-key router selected the exact reference
indices in **12,344,400/12,344,400 slots**. The linear router differed in
52 slots. All 6,750 cells met the fused numerical and routing criteria.
The vLLM 0.16.0 plugin matched all 24 greedy reference tokens under CUDA
Graph replay. That small checkpoint tests serving compatibility. The
separate [stack comparison](../../04_weight_decoding/E_empirical_large_experiments/triton_cuda_sublinear_ultra_circuit_engine_and_vllm_plugin/heldout.json.gz) measures synthetic
resident BF16 workloads with weights spread over paired devices.

| Hardware | Linear / product latency at 65,536 experts | Sparse / dense 14B decode cost | Dense 70B / sparse decode cost |
| --- | ---: | ---: | ---: |
| 8 x L4 | 2.330 | 1.384 | 3.329 |
| 4 x L40S | 2.222 | 1.491 | 3.049 |
| 2 x A100-80GB | 2.774 | 2.770 | 1.345 |

Router ratios are medians across nonzero selections on a single device.
The last two columns use the complete stack. **Both cost tests failed on
all three classes.** Sparse decode had to cost at most 1.25 times dense
14B and at most one quarter of dense 70B. Faster selection leaves expert
execution, memory traffic and transfers in the measured step.

### Study 49. Does response prediction cross modalities?

The [protocol](../../04_weight_decoding/E_empirical_large_experiments/omnimodal_160k_universal_behavioral_hypernetwork/PROTOCOL.md) separates three prediction problems.
The six-modality subsets used 10,000 or all 115,060 fit repositories
from the 160,000-repository atlas. The [held-out scores](../../04_weight_decoding/E_empirical_large_experiments/omnimodal_160k_universal_behavioral_hypernetwork/heldout.json.gz)
below give pooled R². Most atlas targets are estimates. Only 24 receivers
provided measured alternating probe responses within their own chart.

| Fit cohort or control | Atlas, 22,550 repositories | Response, 24 receivers | Bridge, 28 directed pairs |
| --- | ---: | ---: | ---: |
| Same-family text | -0.2562 | 0.3102 | -0.2760 |
| All text | 0.1961 | 0.5133 | -4.8978 |
| Six modalities, 10,000 | 0.4847 | 0.8990 | -1.1881 |
| Full atlas | 0.4440 | 0.8782 | -1.4592 |
| Rank two | 0.1433 | 0.7399 | -0.0860 |
| Shuffled tags | 0.3258 | 0.8810 | -1.9532 |
| Direct OBS-SVD | 0.4838 | 0.9584 | -0.6787 |

The full model reached 0.190 on [validation bridges](../../04_weight_decoding/E_empirical_large_experiments/omnimodal_160k_universal_behavioral_hypernetwork/README.md).
On the reserved pairs, all seven predictors scored below the destination
mean baseline. **0/3 primary bridge comparisons passed.** The paired
analysis grouped directions by nine lineages. Holm-adjusted p-values
were 1.000 against rank two, 0.762 against shuffled tags and 1.000 against
direct retrieval, with two development likelihood tests in the same family.
No reserved receiver supplied an edited likelihood or a local operator map.
The observed within-chart accuracy leaves open-loop transfer unsupported.

### Study 50. Can a fingerprint produce a fluent model?

**Development falsification. Stage 2 is permanently closed.** The
[frozen scorer](../../04_weight_decoding/D_reproduced_medium_experiments/from_scratch_multiresolution_whole_model_scaling_laws/score_frozen.py) replays 20 width-1,024 controls and
24 width-64 prints. The full-probe circuit scored 151,163.49 perplexity
versus 154,272.23 for its matched blank. Across the 24 prints, 0/3,072
continuations stopped naturally and 0/768 induction trials recovered
the next token. The neural code and math conditions both scored 5/74 primary items.
Neither showed the requested specialization. The widths differ in
capacity, so comparing cohorts cannot isolate the effect of the bottleneck.

At width 1,536, the [four teachers](../../04_weight_decoding/D_reproduced_medium_experiments/from_scratch_multiresolution_whole_model_scaling_laws/RESULTS.md) retained 97.15% to
97.82% of calibration activation energy after SVD projection. On the same
128 prose suffixes, native perplexities were 12.05 to 18.91. Projected
perplexities were 2,813.73 to 48,963.83 in vLLM. Tokenizers differed for
three teachers. Even the teacher sharing the evaluation tokenizer failed
the prerequisite of perplexity below 25. Attention geometry and rotary
frequencies also changed. Mixing stopped before the transport comparison.

The independent width-1,536 blank scored 207,356.39 perplexity and 6/74
primary items. The [scoreboard](../../04_weight_decoding/D_reproduced_medium_experiments/from_scratch_multiresolution_whole_model_scaling_laws/scoreboard.json) records
`eligible = false`. The [split](../../04_weight_decoding/D_reproduced_medium_experiments/from_scratch_multiresolution_whole_model_scaling_laws/splits_manifest.json) records zero
claims, dispatches, reads, evaluations and exports. There is no held-out
result or measured scaling law for the proposed synthesis procedure.

### Study 51. Can algebraic compilation or a compressed hypernetwork build a standalone language model?

The [preregistered protocol](../../04_weight_decoding/E_empirical_large_experiments/zero_gradient_circuit_synthesis_and_seams/PROTOCOL.md)
([initial `dea2dae0` preregistration](../../04_weight_decoding/E_empirical_large_experiments/zero_gradient_circuit_synthesis_and_seams/configs/stage2_preregistration_initial.json))
and [Stage-2 confirmatory report](../../04_weight_decoding/E_empirical_large_experiments/zero_gradient_circuit_synthesis_and_seams/RESULTS.md)
([overview](../../04_weight_decoding/E_empirical_large_experiments/zero_gradient_circuit_synthesis_and_seams/README.md),
[Stage-1 exploratory ledger](../../04_weight_decoding/E_empirical_large_experiments/zero_gradient_circuit_synthesis_and_seams/evidence/stage1_exploratory_ledger/stage1_exploratory_manifest.json))
evaluated `15` deterministically reconstructed checkpoints (`7` compiled or
synthesized `LlamaForCausalLM` models across four categories and `8` controls)
once on unmodified upstream `lm_eval == 0.4.13` (`wikitext`, `arc_challenge`
`N = 1,172`, `arc_easy` `N = 2,376`, `piqa` `N = 1,838`, `hellaswag` `N = 10,042`
with zero `--limit`, plus `gsm8k` `N = 1,319` with [empirical `64`-item timing verification](../../04_weight_decoding/E_empirical_large_experiments/zero_gradient_circuit_synthesis_and_seams/evidence/stage2_confirmatory/gsm8k_exclusion_operational_audit.json)
of the `> 180s` non-EOS repetition ceiling across all `9` excluded checkpoints),
a [strictly unseen `60`-document disjoint WikiText-2 sensitivity split](../../04_weight_decoding/E_empirical_large_experiments/zero_gradient_circuit_synthesis_and_seams/evidence/stage2_confirmatory/wikitext_60doc_disjoint_sensitivity.json)
(disclosing that `11` Stage-1 passages occur in `2 / 62` upstream WikiText-2 test
documents, *Du Fu* and *Kiss You (One Direction song)*, `2.8546%` of bytes),
a position-balanced `128`-pair (`N = 256`) [twin-swapped exchangeable bigram induction suite](../../04_weight_decoding/E_empirical_large_experiments/zero_gradient_circuit_synthesis_and_seams/evidence/stage2_confirmatory/exchangeable_bigram_induction_receipt.json)
(`<= 50.00%` `B`-only positional ceiling, replacing the disclosed legacy confounded
suite where `B nearest body-word index 24` scored `247 / 256 = 96.4844%` without
reading `A`), a fresh `N = 64` 64-topic non-degenerate generation gate, full
layer-by-layer rectangular Stiefel Procrustes (`s_rect`, `3,068` verified Stiefel
identities to `< 1e-6`) and transported-operator (`OV` and `MLP`) audits against
both `O(576)`-scrambled and oracle-unscrambled donor pools, and a physical
[packed 6-bit Fisher-RVQ bitstream](../../04_weight_decoding/E_empirical_large_experiments/zero_gradient_circuit_synthesis_and_seams/evidence/stage2_confirmatory/vq_bitstream_receipt.json)
(`FRVQP001`, `93,690,688` bytes, `6.050463` full-archive bits/param, `0.060159`
`fp32` and `0.060108` exact `fp64`-accumulated `bf16` pre-calibration `2D` relative `L2` error).

| Candidate or reference control | Gauge / weight grad steps | WikiText `62`-doc / `60`-doc unseen byte PPL | ARC-C / ARC-E `acc_norm` | PIQA / HellaSwag `acc_norm` | GSM8K `flex` / `strict` | Exchangeable Induction (`N=256`) | Fluency (`N=64`) | Embed `s_rect` full / `[:576]` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `progressive_block_booster` (`492.4M`) | `1440` / `0` | `5.3142` / `5.3109` `[5.1541, 5.4906]` | `0.2517` / `0.2630` | `0.5207` / `0.2581` | `EXCLUDED_NON_EOS` | `0.0000` | `0.0000` | `0.8407` / `0.9102` |
| `disjoint_circuit_council` (`562.7M`) | `0` / `0` | `6.6444` / `6.6440` `[6.4248, 6.8947]` | `0.2602` / `0.2630` | `0.5038` / `0.2644` | `EXCLUDED_NON_EOS` | `0.0000` | `0.0000` | `0.9002` / `0.9128` |
| `nonlinear_silu_seams` (`302.0M`, `36L`) | `0` / `0` | `6.5176` / `6.5193` `[6.3160, 6.7656]` | `0.2628` / `0.2782` | `0.5147` / `0.2692` | `EXCLUDED_NON_EOS` | **`0.8711`** (`223/256`) | `0.0000` | `0.7449` / `0.9005` |
| `ssm_to_transformer_zero_sgd` (`606.8M`, `48L`) | `0` / `0` | `4.5738` / `4.5669` `[4.4463, 4.7020]` | `0.2372` / `0.3018` | `0.5267` / `0.2568` | `0.0068` / `0.0000` | `0.0000` | **`0.2969`** | `UNVERIFIABLE` (`1.000` Mamba) |
| `ssm_to_transformer_functional_kl_240s` (`304.0M`) | `0` / `387` (`240.6s KL`) | **`3.7211`** / **`3.7163`** `[3.6203, 3.8216]` | `0.2372` / `0.2946` | `0.5277` / `0.2542` | `EXCLUDED_NON_EOS` | `0.0000` | `0.0156` | `UNVERIFIABLE` (`1.000` Mamba) |
| `fisher_rvq_6bit_resynthesis` (`123.9M`, `6.05b`) | `0` / `0` | `6.8946` / `6.9016` `[6.6424, 7.2033]` | `0.2551` / `0.2673` | `0.5033` / `0.2614` | `0.0114` / `0.0000` | `0.0156` | `0.1250` | `0.7500` / `0.7500` |
| `basisbank_hypernetwork` (`5.42M -> 88.1M`) | `0` / `168` (`180.0s KL`) | `4.6790` / `4.6770` `[4.5327, 4.8467]` | `0.2218` / `0.2736` | `0.5114` / `0.2568` | `EXCLUDED_NON_EOS` | `0.0000` | `0.0000` | `0.4657` (`0.1523` cent) |
| `arch_matched_random_init` (`162.8M`) | `0` / `0` | `12.9792` / `12.9789` `[12.4067, 13.6471]` | `0.2440` / `0.2546` | `0.5218` / `0.2634` | `EXCLUDED_NON_EOS` | `0.0000` | `1.0000`* | `0.0846` / `0.0846` |
| `scrambled_naive_donor_average` (`162.8M`) | `0` / `0` | `19.9548` / `19.8523` `[18.3489, 21.6068]` | `0.2406` / `0.2500` | `0.5114` / `0.2556` | `EXCLUDED_NON_EOS` | `0.0000` | `0.0156` | `0.8949` / `0.8949` |
| `fisher_rvq_unquantized_target` (`123.9M`) | `0` / `0` | `8.7100` / `8.7429` `[8.1684, 9.4342]` | `0.2406` / `0.2757` | `0.4935` / `0.2595` | `0.0015` / `0.0000` | `0.0156` | `0.0156` | `0.7460` / `0.7460` |
| `matched_random_init_sgd_240s` (`304.0M`) | `0` / `320` (`240.9s KL`) | `4.9436` / `4.9426` `[4.7979, 5.1051]` | `0.2372` / `0.2799` | `0.5218` / `0.2550` | `EXCLUDED_NON_EOS` | `0.0000` | `0.0000` | `UNVERIFIABLE` (`0.075` Mamba) |
| `basisbank_matched_random_init_180s` (`88.1M`) | `0` / `162` (`180.0s KL`) | `4.9927` / `4.9906` `[4.8358, 5.1713]` | `0.2312` / `0.2736` | `0.5049` / `0.2568` | `EXCLUDED_NON_EOS` | `0.0000` | `0.0000` | `0.0872` (`0.0917` cent) |
| `oracle_unscrambled_single_donor` (`SmolLM2-135M`) | Pretrained | `1.7681` / `1.7662` `[1.7392, 1.7953]` | `0.2935` / `0.5888` | `0.6834` / `0.4308` | `0.0167` / `0.0129` | `0.2656` | `0.0156` | `1.0000` / `1.0000` |
| `mamba_370m_ssm_reference` (`Mamba-370M`) | Pretrained | `1.7213` / `1.7197` `[1.6938, 1.7461]` | `0.2799` / `0.4819` | `0.6834` / `0.4646` | `0.0212` / `0.0038` | `0.3633` | `0.0000` | `UNVERIFIABLE` (`1.000` self) |
| `mamba_130m_ssm_reference` (`Mamba-130M`) | Pretrained | `1.8436` / `1.8419` `[1.8151, 1.8678]` | `0.2466` / `0.4217` | `0.6333` / `0.3510` | `0.0167` / `0.0083` | `0.2969` | `0.0000` | `UNVERIFIABLE` (`1.000` self) |

*\*Untrained `arch_matched_random_init` emits incoherent uniform subwords (`word_perplexity = 897,500.92`, `byte_perplexity = 12.9792`), avoiding `4`-gram repetition mechanically. Receipt files record the exact tag `"EXCLUDED_PREREGISTERED_NON_EOS_COLLAPSE"` wherever `gsm8k` was skipped under the preregistered `> 180s` non-EOS repetition rule (`295.4s - 1,566.7s` projected).*

In the [dual-family Holm-adjusted paired analysis](../../04_weight_decoding/E_empirical_large_experiments/zero_gradient_circuit_synthesis_and_seams/evidence/stage2_confirmatory/statistical_summary.json) (`10` strict initial `dea2dae0` primary contrasts = `61` binary tests, plus `3` amended exploratory contrasts = `13` reconciled contrasts / `80` binary tests at `alpha = 0.05`, and paired `B = 2,000` document-bootstrap ratios on both `62`-doc and strictly unseen `60`-doc WikiText-2), **10/10** strict primary contrasts (`0.2675` to `0.9240` on `60`-doc unseen) and **2/2** amended superiority contrasts (`0.3519` for `ssm_to_transformer_zero_sgd` vs `arch_matched_random_init`, `0.9372` for `r_v = 64` `basisbank_hypernetwork` vs `basisbank_matched_random_init_180s`) improved WikiText-2 `byte_perplexity` (while `ssm_to_transformer_zero_sgd` remained `2.6557x` `[2.5741, 2.7509]` above `Mamba-370M`, and `ssm_to_transformer_functional_kl_240s` `0.7519x` applies strictly to equal `~240s` polishing wall-clock plus `132.4s` compile preprocessing), `nonlinear_silu_seams` confirmed unconfounded twin-swapped exchangeable bigram induction (`223/256 = 87.11%`, `0/256` `B`-foil capture, `109/128` both-twins correct, `p_holm_strict = 9.05e-66`), and `0`-gradient `ssm_to_transformer_zero_sgd` confirmed higher non-degenerate open-ended continuation survival (`19/64` vs `0/64`, `p_holm_strict = 2.10e-4`). **0/40** strict-primary multiple-choice comparisons established Holm-corrected superiority over paired random-init or scrambled-average controls (`nonlinear_silu_seams` vs `scrambled_naive_donor_average` reached `p_holm_strict = 0.0505` on `hellaswag` and `0.0691` on `arc_easy`), all compiled models scored `0/1,319` strict-match `gsm8k`, and zero mathematical or code capability is claimed.

### Verifying the four studies

[Independent pins](_decoding_pins.py) bind all four inventories and
their held-out archives and checksum files. [Replay](decoding_studies.py)
checks the 115 Python sources (`weight-decoding 1.1.0`) for Studies 48-50 and
the 122 Python sources (`weight-decoding 1.2.0`) for Study 51 against each manifest and runs the frozen
scorers in temporary directories. The [archive inventory](volume_archival_inventory.json)
keeps the interrupted Study 48 run separate from its completed recovery.
Study 50 retains its original development volume name. Set
`MUAT_ARCHIVE_ROOT` to a directory of read-only mounts named by volume
to include the ten live sources in [the inventory tests](tests/test_archival_inventory.py).
Ordinary offline replay reads only the repository.

## From six charts to one receiver

### Study 46. Do paired views predict another chart?

The [protocol](../../02_behavioral_fingerprinting/E_empirical_large_experiments/full_hub_160k_behavioral_and_superposition_atlas/PROTOCOL.md) sampled 160,000 Hugging Face
repositories at pinned commit SHAs. The [manifest](../../02_behavioral_fingerprinting/E_empirical_large_experiments/full_hub_160k_behavioral_and_superposition_atlas/manifest.json)
assigns each repository to one primary chart. Only 158 checkpoints supplied
direct observations. The remaining rows comprise 145,665 predictions from
headers, 14,163 weight aliases and 14 NF4 parent surrogates.

| Chart | Repositories | Direct observations |
| --- | ---: | ---: |
| Causal text LLM | 73,235 | 89 |
| Bidirectional encoder | 40,917 | 15 |
| Vision encoder or diffusion | 18,858 | 20 |
| Audio or speech | 14,694 | 13 |
| Vision-language model | 11,554 | 10 |
| State-space or recurrent | 742 | 11 |

Fit, validation and held-out sets contained 115,060, 22,390 and 22,550
repositories. No recorded ancestry component or weight alias crossed a
split. Unreported parentage remains possible. Fit data selected 256
counterfactual pairs. The [analysis plan](../../02_behavioral_fingerprinting/E_empirical_large_experiments/full_hub_160k_behavioral_and_superposition_atlas/ANALYSIS_PLAN.md)
fits a shared rank-2 reference on 47 multi-view checkpoints and evaluates
two principal coordinates of the destination chart. The [held-out export](../../02_behavioral_fingerprinting/E_empirical_large_experiments/full_hub_160k_behavioral_and_superposition_atlas/heldout.json)
has 28 directed pairs from ten checkpoints. Pairs sharing a checkpoint
are dependent. The [nine validation bridges](../../02_behavioral_fingerprinting/E_empirical_large_experiments/full_hub_160k_behavioral_and_superposition_atlas/RESULTS.md)
belong to a different split.

| Held-out mapping | Coordinate MSE | R² | Mean donor utility |
| --- | ---: | ---: | ---: |
| Stitched | 601.25 | -44.66 | -0.76279 |
| Shuffled partners | 1,111.83 | -83.44 | -0.73990 |
| Variance-truncated | 4,718.15 | -357.32 | -0.73846 |
| Independent charts | 24.52 | -0.86 | -0.71974 |
| Random fit observation | 68.96 | -4.24 | -0.86082 |

**Stitching beat both prespecified error controls.** It still lost to a
constant predictor and to carrying the coordinates across directly. Even
the nearly reversible truncated map (cycle RMSE 0.00026) predicted poorly.
The two-dimensional linear bridge failed as an absolute predictor on
these views. Higher ranks and nonlinear maps remain untested.

The 160,000 x 15 eligibility matrix contains 2,400,000 decisions. The
Min-K% gap on the least likely fifth of tokens, syntax-tree and token
overlap checks, and lineage exclusions yielded 777 eligible cells. Only
129 checkpoints had direct screening evidence. Missing evidence also
makes a cell ineligible. The [fit export](../../02_behavioral_fingerprinting/E_empirical_large_experiments/full_hub_160k_behavioral_and_superposition_atlas/clean_donors_manifest.json)
has 48 donors across 20 lineages with eligibility on at least one suite.
Utility averages third-excerpt log likelihood in nats per source byte
across suites. Higher is better. Shuffling improved utility over stitching.
This diagnostic measures prompt prediction and cannot certify unseen
training data or downstream answer quality.

### Study 47. Do eligible donors improve the receiver?

**None of eight primary comparisons confirmed a gain.** The
[protocol](../../04_weight_decoding/E_empirical_large_experiments/flagship_pareto_breaker_open_weight_suite/PROTOCOL.md) paired 17 arms at Qwen2.5-Instruct
3B, 7B and 32B using vLLM 0.10.1.1 for all 11 unmodified upstream suites.
The [donor intersection](../../04_weight_decoding/E_empirical_large_experiments/flagship_pareto_breaker_open_weight_suite/donor_provenance.json) across all
ten `S_clean` suites and the size rule left two of the 48 fit donors,
Mistral-7B-v0.3 and its Instruct variant, from one lineage. The compiler
used 256 fit probes. No eligible donor at or above 0.5B cleared MBPP+,
so `mbpp` remained auxiliary. Clean provenance describes the screened
donors only. A broader donor pool was never tested here.

The [held-out records](../../04_weight_decoding/E_empirical_large_experiments/flagship_pareto_breaker_open_weight_suite/heldout.json.gz) cover 511 clean
items and 575 including MBPP+. Removing the 136 items shared with Study 45
leaves 375 clean items across six represented suites, or 439 with MBPP+.
Fresh denotes this exclusion. The two panels overlap and differ in suite
mix. All 36 Stock sanity floors passed across three sizes and 12 native
panels, counting AIME years separately. Some floors were zero.

The [scorer](../../04_weight_decoding/E_empirical_large_experiments/flagship_pareto_breaker_open_weight_suite/score_frozen.py) takes the larger of the two
one-sided paired exact p-values for full and fresh clean accuracy. Holm
correction across eight primaries gave **p = 1.000 for every comparison**.
Confirmation also required positive equal-suite macro differences on both
panels and all retention checks. The two router ablations and four
unscreened external controls are descriptive.

The table reports correct answers and natural stops as counts. PPL is
pooled prose perplexity. The 2,176 rollouts used 64 original passages and
64 disjoint supplements per arm. A passing arm stopped naturally at least
50% of the time, lost at most one percentage point of stops against Stock
and raised PPL by at most 0.5%. With Stock repetition below 2%, duplicate
four-grams could increase by at most 0.15 percentage points.

| Size and arm | Clean /511 | Fresh /375 | All /575 | Fresh with MBPP+ /439 | Stops /128 | PPL | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 3B Stock | 253 | 211 | 293 | 251 | 128 | 19.501 | Reference |
| 3B A | 247 | 208 | 291 | 252 | 128 | 19.499 | Pass |
| 3B B1 | 265 | 218 | 308 | 261 | 128 | 19.729 | Fail |
| 3B C PEER (ablation) | 251 | 211 | 293 | 253 | 128 | 19.511 | Pass |
| 3B C shrinkage | 248 | 207 | 289 | 248 | 128 | 19.504 | Pass |
| 3B mergekit-moe | 61 | 61 | 61 | 61 | 39 | 92.541 | Fail |
| 3B TIES | 256 | 216 | 300 | 260 | 128 | 19.536 | Pass |
| 7B Stock | 313 | 264 | 359 | 310 | 128 | 17.549 | Reference |
| 7B A | 310 | 262 | 356 | 308 | 128 | 17.854 | Fail |
| 7B B1 | 304 | 254 | 350 | 300 | 125 | 17.711 | Fail |
| 7B C PEER | 307 | 258 | 354 | 305 | 127 | 17.542 | Pass |
| 7B C shrinkage (ablation) | 315 | 264 | 362 | 311 | 127 | 17.538 | Pass |
| 7B mergekit-moe | 52 | 52 | 52 | 52 | 0 | 291,958.959 | Fail |
| 7B TIES | 67 | 66 | 71 | 70 | 42 | 281.239 | Fail |
| 32B Stock | 331 | 273 | 383 | 325 | 128 | 13.807 | Reference |
| 32B A | 323 | 268 | 375 | 320 | 128 | 13.820 | Pass |
| 32B C PEER | 332 | 274 | 384 | 326 | 128 | 13.806 | Pass |

Track C kept half of the layers dense (`mlp_only_layers`) and used
`Qwen2MoeForCausalLM` with Null-Sink routing. All five C arms passed
retention. At 32B, PEER gained one answer on both panels (64.97% vs
64.77% and 73.07% vs 72.80%) with PPL 13.806 vs 13.807. The 7B shrinkage
ablation scored 61.64% vs 61.25% with PPL 17.538 vs 17.549, tying Stock
on fresh items. It cannot replace the primary 7B PEER arm.

At 3B, B1 (HyperCloning) gained 2.35 percentage points on clean full
accuracy (51.86% vs 49.51%, 29 wins and 17 losses, one-sided p = 0.0519).
Its 1.167% PPL increase exceeded the cap. Both `mergekit-moe` controls
and 7B TIES collapsed to 10.18% to 13.11% clean accuracy and failed
retention. The 3B TIES control passed. Donor provenance and method both
differ here. The [development comparison](../../04_weight_decoding/E_empirical_large_experiments/flagship_pareto_breaker_open_weight_suite/RESULTS.md)
explains why neither 32B external control advanced.

### Replaying the atlas and receiver comparisons

The [independent pins](_omnimodal_pins.py) authenticate both checksum
lists, exports and sidecars before either scorer runs in a temporary
directory. [Replay](confirmations.py) reconstructs the 111 Python sources at 1.0.0 and
joins donor revisions, lineages and suite eligibility across studies.
For a standalone check run `python3 -S score_frozen.py --verify` inside
each complete study directory. The atlas must report held-out replay
and the receiver scorer must return production evidence.

The [inventory](volume_archival_inventory.json) distinguishes the
original 119 completed evaluations from the [CPU recovery](../../04_weight_decoding/E_empirical_large_experiments/flagship_pareto_breaker_open_weight_suite/stage2_recovery/PROTOCOL.md).
The original coordinator stopped before commitment. Recovery validated
a 512-token boundary case and reused the original records. Offline checks
reconstruct the custody records from the exports. The shared archive
ledger lists two source volumes and makes no claim of publication.

## Expert routing, placement and architecture

### Study 43. Can routing preserve a dense receiver?

The [development freeze](../../04_weight_decoding/D_reproduced_medium_experiments/atomic_micro_expert_factorization_and_zero_sgd_routers/dev_freeze_manifest.json) records 163 runs.
The [held-out receipt](../../04_weight_decoding/D_reproduced_medium_experiments/atomic_micro_expert_factorization_and_zero_sgd_routers/heldout_receipt.json) covers 26 finalists on
the same 340 items, giving 8,840 outcomes. The primary candidate,
`aligned_512_256_peer_0.5`, uses 1,188 MiB of resident expert memory.
With independent, open-loop factorization at every layer it beat both
merge controls but lost to the original 1.5B receiver.

| Comparison with the selected PEER circuit | Suite mean | Circuit minus comparator | Wins / losses | Exact two-sided p |
| --- | ---: | ---: | ---: | ---: |
| Stock 1.5B | 50.75% | -3.39 pp | 6 / 19 | 0.0146 |
| `mergekit-moe` | 6.25% | +41.12 pp | 147 / 11 | 1.59e-31 |
| Static sum | 5.73% | +41.64 pp | 147 / 9 | 2.78e-33 |

The circuit averaged 47.37% across six suites. Pooled counts were 160/340
versus 173/340 for stock. The tests use discordant items, and the two
secondary p-values above are unadjusted. Both comparisons survive the
scorer's Holm correction. The circuit kept prose perplexity close to stock
(18.293 vs 18.243) and lowered repeated four-grams (15.92% vs 16.40%).

The [retention witness](../../04_weight_decoding/D_reproduced_medium_experiments/atomic_micro_expert_factorization_and_zero_sgd_routers/heldout_retention_witness.json) supplements
the original commitment. It reproduced all 1,664 completion hashes and all
26 repetition and EOS rates. Perplexity matched exactly for 18/26 finalists.
The maximum relative difference among the other eight was 0.4964%
(rounded). Re-encoding changed
BPE boundaries in 210 sequences. The original passage scores are unavailable,
so the cause of the perplexity differences remains unknown. All 32 static-sum
stops were `<|endoftext|>`, distinct from the tokenizer EOS. The remaining
32 hit the cap. See the [token-level checks](../../04_weight_decoding/D_reproduced_medium_experiments/atomic_micro_expert_factorization_and_zero_sgd_routers/HELDOUT_NOTES.md).

### Study 44. Which layers need experts?

The [factorial study](../../04_weight_decoding/D_reproduced_medium_experiments/superposition_moe_placement_and_coherent_expert_circuits/PROTOCOL.md) compared 216 circuit conditions
and two stock receivers at 1.5B and 3B. Each answered 64 items per suite
across six suites. The [export](../../04_weight_decoding/D_reproduced_medium_experiments/superposition_moe_placement_and_coherent_expert_circuits/heldout.json.gz) contains 83,712
benchmark outcomes and 13,952/13,952 natural EOS stops. Each paired sign
test below averages matched condition differences per item before dropping
ties. Repeated use of an item across conditions adds no independent samples.

At 3B the High mask kept half the layers dense via `mlp_only_layers` and
scored 65.15% versus 60.16% for uniform all-layer MoE. The +4.991 pp
difference (95 wins, 33 losses, 256 ties, one-sided exact sign p = 1.91e-8)
came mostly from HumanEval+ (+17.45 pp) and MBPP+ (+11.98 pp).
Inverse reached 65.12% and three random masks reached 64.81% to 65.15%.
The sparse masks did not separate reliably. The evidence favors preserving
dense layers at matched expert storage. The experiment also changed experts
per routed layer and does not establish a benefit from superposition ranking.

| 3B compilation policy | Held-out accuracy | Selection-panel switch churn |
| --- | ---: | ---: |
| Myopic (independent) | 64.92% | 12.39% |
| Live routing | 63.45% | 11.57% |
| Persistent Circuit-Momentum Bus | 64.29% | 10.75% |

Momentum gained +0.832 pp over Live (one-sided exact sign p = 0.00316).
Almost all the gain came under uniform placement (+4.644 pp), with +0.069 pp
under sparse placement. Myopic still led overall. On the selection panel,
dynamic `k = 0..8` skipped real experts on 78.8% of tokens at 1.5B and 81.8%
at 3B (mean k of 1.482 and 1.392). Held-out accuracy was comparable with
fixed and random controls. Neither physical kernel speedup nor formal
accuracy equivalence was measured.

Keep these comparisons exploratory. [Development IFEval](../../04_weight_decoding/D_reproduced_medium_experiments/superposition_moe_placement_and_coherent_expert_circuits/RESULTS.md)
at 1.5B scored 8/24 (33.33%) below the 33.68% floor. The later 23/64
diagnostic leaves that miss in place. At held-out IFEval item 368, upstream
`langdetect` seed sensitivity gave identical text 22 passes and 15 failures.
Assigning that response one consistent grade gives +5.006 to +5.035 pp for
3B High over uniform. The committed results retain the original grades.

### Study 45. Do the best edits beat stock?

**Part A.** The [protected edit](../../04_weight_decoding/E_empirical_large_experiments/flagship_architecture_shootout_dense_nonuniform_circuit_moe/ANALYSIS_PLAN.md) asked for a
one-logit change on worked examples while preserving protected keys.
No stock family stopped naturally at 128 tokens. In the exploratory
[512-token repeat](../../04_weight_decoding/E_empirical_large_experiments/flagship_architecture_shootout_dense_nonuniform_circuit_moe/RESULTS.md), Qwen2 alone cleared all retention
gates (clean gain 0.09595 per billion parameters). Llama had the lowest
residual but failed all three gates. Mistral had the most spectral headroom
but increased repetition. With only one eligible family, rank concordance
is undefined.

**Part B.** The [paired scores](../../04_weight_decoding/E_empirical_large_experiments/flagship_architecture_shootout_dense_nonuniform_circuit_moe/heldout/scores.json) cover 28
checkpoints x 942 items, or 26,376 outcomes on 11 unmodified upstream suites.
Each suite has equal weight, with half of AIME's weight assigned to each year.
Pooled counts weight each item equally. Exact two-sided McNemar tests use
discordant items against stock at the same size.

| Checkpoint | Correct / 942 | Suite mean | Change | Wins / losses | p |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3B stock | 481 | 46.11% | - | - | - |
| 3B B1, HyperCloning non-uniform dense | 491 | 46.94% | +0.825 pp | 35 / 25 | 0.245 |
| 7B stock | 542 | 51.14% | - | - | - |
| 7B C+, 1,024 width-256 PEER product-key atoms | 548 | 52.20% | +1.053 pp | 25 / 19 | 0.451 |

Seven controls collapsed. The 3B MoE averaged 8.19% and all six 7B
`mergekit-yaml` or MoE controls averaged 6.91% to 23.48% (each p <= 2.14e-59).
The other five 3B merge controls remained competitive. B1 and C+ avoided
collapse. Neither established selection-adjusted superiority over stock.
C+ scored 5/40 on AIME versus 1/40 for stock and used 74.7% more parameter
storage. Its [runtime](../../04_weight_decoding/E_empirical_large_experiments/flagship_architecture_shootout_dense_nonuniform_circuit_moe/PROTOCOL.md) used Transformers for LightEval
and a newer vLLM for generation, code and retention. Small differences
cannot be attributed to architecture alone.

The [claim](../../04_weight_decoding/E_empirical_large_experiments/flagship_architecture_shootout_dense_nonuniform_circuit_moe/heldout/claim.json) and [recovery receipt](../../04_weight_decoding/E_empirical_large_experiments/flagship_architecture_shootout_dense_nonuniform_circuit_moe/recovery_receipt.json)
bind the scored export to the original freeze. The retention evidence covers
summary measurements, continuation hashes and NLL counts. Raw continuations
and individual log probabilities are unavailable for independent regeneration.
The [recovery tests](../../04_weight_decoding/E_empirical_large_experiments/flagship_architecture_shootout_dense_nonuniform_circuit_moe/stage2_recovery/test_recovery.py) require
a sealed fixture. With `heldout/` present, setup reports
`Expected sealed v2 freeze`. Use a separate pre-export copy for that fixture
and keep the complete scored tree for replay.

### Replaying the circuit studies

The [replay code](circuits.py) authenticates the [checksum lists and exports](_circuit_pins.py)
before invoking each unmodified scorer with site packages disabled. It checks
all 108 package source files, the extra retention witness and both Study 45
checksum lists. Study 43 needs the receipt and its commitment as arguments
to verify held-out outcomes. Without those arguments it verifies only the freeze.
Study 44 needs decompression in a temporary copy. For a standalone check
from the repository root on Linux or macOS, run

```sh
(
  set -eu
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  cp -R 04_weight_decoding/D_reproduced_medium_experiments/superposition_moe_placement_and_coherent_expert_circuits/. "$tmp/"
  cd "$tmp"
  gzip -dc heldout.json.gz > heldout.json
  python3.12 -S score_frozen.py
)
```

The scorer compares the decompressed bytes with `heldout.sha256`.
Successful held-out verification ends with `Held-out replay verified.`
The [archival inventory](volume_archival_inventory.json) records read-only
volume names, historical custody counts and evidence for a future Hugging Face
bundle. Its [integrity test](tests/test_archival_inventory.py) verifies local
digests, including the canonical Study 44 claim and audit. Counts come from
the independent inspections. Publication requires explicit human approval.

## Atlas and compiler results

### Retrieval and exposure

The [10,000-entry atlas (Study 38)](../../02_behavioral_fingerprinting/E_empirical_large_experiments/wild_hub_10k_atlas_and_isotropic_rosetta/heldout/heldout_summary.json) split the catalog into two groups of 5,000. The reserved group yielded **559 fingerprint-bearing donors**. Min-K% caught 559/559 planted exposures. The separate per-benchmark test admitted 6,516/7,267 donor-benchmark pairs (89.67%). The screen flagged three clean controls. Planted controls measure detector behavior. Actual pretraining membership remains unknown.

On three fixed modality controls, [Active Rosetta](../../02_behavioral_fingerprinting/E_empirical_large_experiments/wild_hub_10k_atlas_and_isotropic_rosetta/heldout/heldout_vectors.json) retrieved 244/576 directed matches in its top five (42.36%). The denominator counts six directions for each of 96 interventions. It differs from the donor count.

The [shrinkage study (Study 42)](../../02_behavioral_fingerprinting/D_reproduced_medium_experiments/tikhonov_shrinkage_rosetta_and_per_benchmark_harvester/heldout/heldout_summary.json) used a separate panel of 96 interventions. Tikhonov found 39 more matches than isotropic whitening and 44 fewer than active differences.

| Study 42 method | Top-five matches | Recall |
| --- | ---: | ---: |
| Active differences | 257/576 | 44.62% |
| Tikhonov shrinkage | 213/576 | 36.98% |
| Isotropic whitening | 174/576 | 30.21% |

### Retention and benchmark accuracy

**[Study 39. Fused compilation](../../04_weight_decoding/E_empirical_large_experiments/fused_gauss_seidel_obs_compiler_ablation_1b_3b/results/heldout.json).** All 36/36 real-weight arms completed the five-task evaluation at 1.5B and 3B. The fused arm passed retention at both sizes. Across 34 non-stock arms and five tasks, 0/170 paired 99% lower confidence bounds exceeded zero. Only one MBPP+ question survived screening, so that score is a single binary outcome.

Studies 40 and 41 shared 293 questions across ten suites. No eligible questions remained for LiveCodeBench or AIME 2025. Only one remained for AIME 2024. Retention tests use separate prose and generation panels. Each model must meet the perplexity, repetition and natural stopping criteria.

| Evaluation | Checkpoints | MUAT variants passing both retention panels | Upstream `mergekit-yaml` baselines passing held-out retention |
| --- | ---: | --- | ---: |
| [Study 40. Frozen vocabulary](../../04_weight_decoding/E_empirical_large_experiments/pareto_pilot_track_a_frozen_vocab_3b_8b_unmodified_harness/results/stage2/measurements.json) | 26 | 0/5 at 3B and 3/5 at 7B | 0/14 |
| [Study 41. Superposition blueprint](../../04_weight_decoding/E_empirical_large_experiments/pareto_pilot_track_b_superposition_custom_blueprint_unmodified_harness/results/stage2/measurements.json) | 14 | 2/5 at 2.013B | 0/7 |

**Study 40.** All 10/10 MUAT variants reached natural `<EOS>` on 64/64 held-out rollouts and had lower perplexity than the corresponding stock model. Only the 7B `champion`, `global_convex` and `r1_only` passed both panels. Static dense compilation without routing yielded **0/214 positive paired 99% lower bounds**. This supplementary count uses the first percentile of the same 2,000 paired draws (seed 41017) as the [frozen 95% intervals](../../04_weight_decoding/E_empirical_large_experiments/pareto_pilot_track_a_frozen_vocab_3b_8b_unmodified_harness/pilot/paired.py). The 214 comparisons cover available arm-task pairs.

The [incident ledger](../../04_weight_decoding/E_empirical_large_experiments/pareto_pilot_track_a_frozen_vocab_3b_8b_unmodified_harness/stage2_recovery/incident_ledger.json) records a coordinator interruption. CPU assembly used the original 104 completed worker calls. Replay connects the [recovery binding](../../04_weight_decoding/E_empirical_large_experiments/pareto_pilot_track_a_frozen_vocab_3b_8b_unmodified_harness/stage2_recovery/recovery_binding.json), transfer hashes, original claim and reservation to the exported measurements. It never runs the recovery worker.

**Study 41.** Compiled and Global convex both reached natural `<EOS>` on 64/64 rollouts and reduced perplexity relative to 1.5B stock. All seven upstream merges reached 0/64. Compiled showed no benchmark improvement (two-sided exact sign p = 1.0 for each of its seven paired suites). The retention result alone establishes no accuracy advantage.

## Comparisons and open validation

### [Wire-conditioned decoding](../../04_weight_decoding/D_reproduced_medium_experiments/wire_conditioned_equivariant_search_decoder/results/heldout_report.md)

S1 identified the donor on 4/4 panels with 16/16 hits per panel and assignment gaps of 1.20M-1.28M. Paired superiority passed 0/4 and S2 passed 0/4. Four sequential S1 sweeps had the lowest mean KL on 4/4 panels. Teacher forcing also had lower KL than one S1 sweep throughout. The same 16 families recur across panels. Equal expansion counts and measured matrix FLOPs neither establish equal runtime nor isolate pruning.

Polishing in the QR frame before inverse transport gave maximum S1 parameter drift of 6.55651e-7 in FP32 and 1.44329e-15 in FP64 on the tested orthogonal twins only. Zero-edit drift was exactly 0.0.

### [Functional Meta-KL transfer](../../04_weight_decoding/D_reproduced_medium_experiments/functional_meta_kl_cross_species_compiler/results/heldout_report.md)

**0/3 confirmatory targets passed.** Terminal S1 and Relational S1 each matched the teacher on 16/1,152 choices. Relational S1 retained 18/18. Positive gaps made the assignments unique, yet only 1/6 models per target strictly preferred their own teacher. S2 beat both matched controls on KL in 2/18 cases, a descriptive result. A separate synthetic zero edit gave 0.0 drift for S0 and unguarded drift of 0.004798 for S1 and 0.012535 for S2.

### [Study 34. Second-order streaming edits](../../04_weight_decoding/D_reproduced_medium_experiments/second_order_obs_streaming_tree_compiler/results/heldout_receipt.json)

The edit moved ARC-Challenge from 8/38 to 9/38 and tied ARC-Easy at 76/160. The equally weighted mean gained 1.316 percentage points. The retention veto ruled out promotion.

### [Multimodal relational charts](../../02_behavioral_fingerprinting/D_reproduced_medium_experiments/multimodal_rosetta_stone_and_relational_atlas/results/heldout_summary.json)

**0/3 confirmation gates passed.** Audio-image and image-text ties (`min_gap == 0`) defeated uniqueness for A and B. Active differences scored 41.04% Recall@5 and 81.25% alignment. Paired lower counts for retrieval and alignment were +142/+63 against Relative (18.23% recall) and +158/+44 against Mutual-kNN (15.31%). Against random differences (38.33%) the bounds were -12 and -11. The data do not establish a benefit from active selection.

C failed because text rank was 5.45 at width 896 versus audio and image ranks of 14.56 and 15.14 at width 768. Chart gauge drift was 1.07e-14. Denoising MSE drift was a separate 4.34e-19.

### [Study 36. Trajectory cones](../../03_behavioral_algebra/E_empirical_large_experiments/frontier_scale_deltas_and_cot_trajectory_cones/results/heldout.json)

The 1.5B cone answered 25/32 GSM8K-CoT problems correctly versus 24/32 for stock. At 3B the comparison was 26/32 versus 25/32. Each difference is one answer (+3.125 percentage points). Min-K% quarantined MATH-500 for both cones. No paired gain can be claimed there.

### [Study 37. Wild donor screening](../../03_behavioral_algebra/E_empirical_large_experiments/wild_hub_1k_stratified_ingestion_and_decontamination/results/heldout.json)

The 1,000-entry catalog yielded 112 open and 60 reserved measurements. Min-K% caught 172/172 planted exposures (100% recall) and flagged 0/172 clean controls (0% false positives). Combining all screens introduced three false positives. The controls do not establish actual membership.

### [Behavioral flow and tree transport](../../04_weight_decoding/D_reproduced_medium_experiments/behavioral_flow_matching_and_tree_transport/results/heldout_audit_supplement.md)

**0/5 settings passed the joint confirmation gate.** Only attention compilation gave the closed tree more agreements than both controls. Its 242 agreements still fell short of the open tree's 245. All five paired lower bounds were nonpositive. Every closed tree exceeded the 1.010 retention limit and failed strict assignment identity.

Agreement counts are out of 256. The paired lower bound compares closed minus open tree counts. Max retention is the largest closed-tree perplexity ratio across the eight subjects.

| Setting | Open tree | Closed tree | 4x S1 | Best of four | Lower bound | Max retention | Strict identity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Edit attention | 178 | 178 | 186 | 178 | 0 | 1.012790 | Fail |
| Edit SSM | 131 | 138 | 138 | 141 | -36 | 1.030929 | Fail |
| Compile attention | 245 | 242 | 229 | 230 | -12 | 1.018317 | Fail |
| Compile SSM | 160 | 151 | 143 | 160 | -50 | 1.023709 | Fail |
| Compile hybrid | 199 | 199 | 199 | 199 | 0 | 1.051689 | Fail |

Strict identity requires exact permutation recovery with positive global and within-pair assignment gaps. Separate FP32 and FP64 checks returned the original receiver at `Delta_z == 0` with zero decoder calls. The results give no reason to replace four causal S1 sweeps with tree search. The decoder polishes in the canonical Iwasawa-QR frame before inverse transport.

Attempt 1 stopped before persistence because the assignment checker compared a tuple of block gaps with a list. The original reservation remains spent and the abort record is unchanged. Separate human authorization permitted one `stage2_recovery` evaluation on an L4 ($0.0048, `retries=0`). Replay checks the [original freeze](../../04_weight_decoding/D_reproduced_medium_experiments/behavioral_flow_matching_and_tree_transport/results/dev_freeze_manifest.json), [recovery ledger](../../04_weight_decoding/D_reproduced_medium_experiments/behavioral_flow_matching_and_tree_transport/stage2_recovery/attempt1_abort_ledger.json), four exports and both audit files. It recomputes the decisions from [paired vectors](../../04_weight_decoding/D_reproduced_medium_experiments/behavioral_flow_matching_and_tree_transport/results/heldout_paired_vectors.json).

## Study index

Each row links to the study under its pillar. C denotes a controlled test, D a reproduction and E a larger evaluation. Numbers in the version column refer to the original distribution or, where marked, the study protocol. Historical refinement and editing packages now ship with weight decoding. The [concept tree](../../CONCEPTS.md) defines the node IDs. Accuracy differences are proportions unless marked pp (percentage points). KL is forward KL in nats. PPL ratios compare against the unchanged receiver.

**Full paired** means the saved observations support resampling at the stated unit. **Task-family** enumerates changes of task mix. **Aggregate + digest** checks published totals, bindings and file identities. An external tensor digest identifies a remote artifact whose bytes are unavailable here. **Report** points to evidence outside this CLI. **Check** denotes a standalone numerical test. A development result never counts as a held-out verdict.

### 02 Behavioral fingerprinting

| Study | Version and nodes | Evidence and scope | Replay |
| --- | --- | --- | --- |
| C [Precision twins and load](../../02_behavioral_fingerprinting/C_controlled_small_experiments/tokenizer_quantization_invariance_and_scale_meter/results/heldout_report.md) | 0.6.0, O3I O3K | 40 planted teachers and four parents. Precision target failed. | Full paired |
| C [Output permutation](../../02_behavioral_fingerprinting/C_controlled_small_experiments/output_permutation.py) | 0.6.0 workspace, O2A O2B | Invariance to output reordering on synthetic logits. No transfer endpoint. | Check |
| D [ProbeX](../../02_behavioral_fingerprinting/D_reproduced_medium_experiments/probex/) and E [cross precision](../../02_behavioral_fingerprinting/E_empirical_large_experiments/cross_precision.py) | 0.1.0-0.3.0 study, O2A O3E | Model-J, 160 fresh checkpoints. FP32 ResNet-to-DINO and reverse macro ROC-AUC 0.9311 and 0.9099 vs 0.5046 and 0.4998. NF4 ResNet-to-DINO fell to 0.5099. | Report |
| E [Yoneda atlas](../../02_behavioral_fingerprinting/E_empirical_large_experiments/yoneda_atlas/) | 0.2.0, O2D O3E | 63 held-out conditions, pooled Spearman 0.0392 vs size 0.0608. Partial R² -0.1659. Family rankings did not transfer. | Report |
| E [Probe saturation](../../02_behavioral_fingerprinting/E_empirical_large_experiments/probe_saturation/) | 0.4.0, O2A O3E | At 512 observations grouped accuracy R² -0.07911 on 200 models and -0.09581 on 120 parents. Both inconclusive. | Grouped folds and spectra |
| E [Readout search](../../02_behavioral_fingerprinting/E_empirical_large_experiments/probe_hillclimb%5Fv2/) | 0.4.0, O3E O4E | Nested development R² on 12 families, accuracy -0.008392, relative loss -0.033765, item contrasts 0.866400. | Nested selection |
| E [Joint channels](../../02_behavioral_fingerprinting/E_empirical_large_experiments/probe_multichannel_joint%5Fv2/) | 0.4.0, O2A O4E | Four reserved families, full / deduplicated open-domain R² 0.998062 / 0.993868. Relative profile R² -0.993794 / -3.046382. All reserved accuracy R² negative. | Frozen readouts |
| E [Relative normalization](../../02_behavioral_fingerprinting/E_empirical_large_experiments/probe_relative_normalization_v3/) | 0.4.0, O3E O4E | Reused families. Selected R² 0.927344 / 0.860239 vs raw 0.918144 / 0.887027. No consistent advantage. | Nine readouts per cohort |
| E [Shared lexical observations](../../02_behavioral_fingerprinting/E_empirical_large_experiments/cross_tokenizer_dense_observables/results/heldout.md) | 0.5.0, O3I O4G O4H | Study 3. Rank 8, +0.046875, interval crosses zero. | Full paired, 256 items |
| C [Superposition load](../../02_behavioral_fingerprinting/C_controlled_small_experiments/behavioral_superposition_load_meter/) | 0.6.0, O3K | 2/3 passed. Lower error and drift on planted teachers, ceiling tie on separation. | 8 matched seeds |
| E [Six-chart atlas](../../02_behavioral_fingerprinting/E_empirical_large_experiments/full_hub_160k_behavioral_and_superposition_atlas/heldout.json) | 1.0.0, O3O O4O | Study 46. Lower MSE than both named controls, negative R² and weaker retrieval than shuffling. | 28 directed pairs |

The [confirmation guide](../../02_behavioral_fingerprinting/E_empirical_large_experiments/README.md) gives the ProbeX driver. The [original panel](../../02_behavioral_fingerprinting/E_empirical_large_experiments/probe_saturation/panel.json) gives each collection attempt's repository and 40-character revision. The [weight-free fixtures](../../02_behavioral_fingerprinting/E_empirical_large_experiments/fixtures/) retain the data needed for the historical calculations. The [open-text bank](../../02_behavioral_fingerprinting/behavioral-fingerprinting/src/behavioral_fingerprinting/open_texts.json) has SHA-256 `dc40b484de506309f66f9f3e483a105dbed9508dca41179e6184768b4be112ef`. The [completion manifest](../../02_behavioral_fingerprinting/E_empirical_large_experiments/fixtures/multichannel_200_manifest.json) records `complete_2b.json` SHA-256 `2f55793135c02bbf8f46819cd6ca8308304314c7016f562fc7b247a5c6accf14`.

### 03 Behavioral algebra

| Study | Version and nodes | Evidence and scope | Replay |
| --- | --- | --- | --- |
| D [Polluted consensus](../../03_behavioral_algebra/D_reproduced_medium_experiments/non_diluting_pareto_consensus_under_wild_pollution/results/heldout_report.md) | 0.4.0, O3J | All three synthetic gates passed. No interior mixture gain. | Full paired |
| C [Specialists and secants](../../03_behavioral_algebra/C_controlled_small_experiments/specialist_pareto_and_secant/results/heldout.md) | Refinement 0.1.1, O3F O4E | Eight-block dual regressed on 16/16 home comparisons. Raw gamma 2 KL 0.851343 vs unchanged 4L 0.183378. Four cohorts and four depth seeds. | Cohort regrets and paired depths |
| E [Cross-family synthesis](../../03_behavioral_algebra/E_empirical_large_experiments/cross_family_llm_synthesis/results/heldout.json) | O3F O4E | Study 15. ARC-Challenge 38/128 vs 36/128, interval includes zero. | Signed export |
| E [Routing](../../03_behavioral_algebra/E_empirical_large_experiments/label_free_lcb_and_post_emergence_flow/results/heldout.json) | O3J | Study 2. Both arms scored 36/128. | Signed export |
| E [Compact anchors](../../03_behavioral_algebra/E_empirical_large_experiments/compact_anchor_and_verifier_purification/results/heldout.json) | O4E | Study 8. Both arms scored 36/128. | Signed export |
| E [Specialist fusion](../../03_behavioral_algebra/E_empirical_large_experiments/generalist_manifold_denoising_and_fusion/results/heldout_receipt.json) | O3L | Study 20. Both merges scored 1/256 on GSM8K. | Committed receipt |
| E [Manifold transfer](../../03_behavioral_algebra/E_empirical_large_experiments/cross_architecture_manifold_transfer/) | 0.4.0, O3L O4K | 0/3 supported. Forecast and reconstruction lost on Mamba. Mixed-bank consensus beat 71/90 donors. | 48 families |

### 04 Weight decoding and editing

| Controlled study | Version and nodes | Held-out finding or purpose | Replay |
| --- | --- | --- | --- |
| D [Atomic experts](../../04_weight_decoding/D_reproduced_medium_experiments/atomic_micro_expert_factorization_and_zero_sgd_routers/HELDOUT_NOTES.md) | 1.0.0rc4, O3N O4M | Study 43. Routing beat merging and trailed stock by 3.39 pp. | Receipt and witness |
| D [Placement and circuits](../../04_weight_decoding/D_reproduced_medium_experiments/superposition_moe_placement_and_coherent_expert_circuits/heldout.json.gz) | 1.0.0rc4, O3N O4M | Study 44. High beat uniform by 4.991 pp at 3B. Sparse masks tied within uncertainty. | Compressed export |
| E [Dense and routed architectures](../../04_weight_decoding/E_empirical_large_experiments/flagship_architecture_shootout_dense_nonuniform_circuit_moe/heldout/scores.json) | 0.8.0 and 1.0.0rc4, O3N O4N | Study 45. No demonstrated superiority over stock. | Claim, scores and recovery receipt |
| E [Open-weight confirmation](../../04_weight_decoding/E_empirical_large_experiments/flagship_pareto_breaker_open_weight_suite/heldout.json.gz) | 1.0.0, O3N O4P | Study 47. All five C arms passed retention. No primary improvement survived correction. | 17 arms, 2,176 rollouts |
| E [Product-key routing](../../04_weight_decoding/E_empirical_large_experiments/triton_cuda_sublinear_ultra_circuit_engine_and_vllm_plugin/heldout.json.gz) | 1.1.0, O3P O4Q | Study 48. Exact routing and greedy tokens. Both decode cost targets failed. | 6,750 cells, 3 hardware classes |
| E [Six-modality prediction](../../04_weight_decoding/E_empirical_large_experiments/omnimodal_160k_universal_behavioral_hypernetwork/heldout.json.gz) | 1.1.0, O3O O4R | Study 49. Direct retrieval led within charts. All seven bridge R² values were negative. | 22,550 repositories, 24 receivers, 28 pairs |
| D [Whole-model synthesis](../../04_weight_decoding/D_reproduced_medium_experiments/from_scratch_multiresolution_whole_model_scaling_laws/RESULTS.md) | 1.1.0, O3Q O4S | Study 50. All four projected teachers failed before mixing. Confirmation closed. | Development only, 44 prints, 4 teachers, 1 blank |
| E [Zero-gradient circuit synthesis and seams](../../04_weight_decoding/E_empirical_large_experiments/zero_gradient_circuit_synthesis_and_seams/RESULTS.md) | 1.2.0, O3R O4T | Study 51. 10/10 strict-primary + 2/2 amended unseen `60`-doc WikiText byte-PPL gains (`0.268x - 0.937x`; `2.656x` vs Mamba-370M teacher), `223/256` (`87.11%`, `p_holm = 9.05e-66`) twin-swap exchangeable induction (`<= 50%` `B`-only ceiling), `6.05b` `FRVQP001` byte decode, `0/40` strict-primary Holm MC reasoning gains, `0/1319` strict GSM8K. | 15 checkpoints, 3,068 Stiefel checks, 48 Stage-1 records |
| E [Trust-region repacking and widening](../../04_weight_decoding/E_empirical_large_experiments/trust_region_repacking_and_superposition_net2wider_1b_3b/results/heldout_receipt.json) | O4I | Study 28. Both edits failed retention. | Committed receipt |
| D [Procrustes pinning](../../04_weight_decoding/D_reproduced_medium_experiments/procrustes_gauge_pinning_and_teacher_scaling_law/results/heldout_report.md) | 0.8.0, O4J | Identification passed. Weight regression did not improve KL. | Full paired |
| D [Probe observability](../../04_weight_decoding/D_reproduced_medium_experiments/any_architecture_probe_observability_decoder/results/heldout_report.md) | 0.8.0, O4L | All four gates failed on a synthetic panel. | Full paired |
| [Adapter reconstruction](../../04_weight_decoding/C_controlled_small_experiments/adapter_reconstruction.py) and [preserved subspace](../../04_weight_decoding/C_controlled_small_experiments/preserved_subspace.py) | 0.8.0 workspace, O2B O3G | Factorized vs dense update MSE and the projector for a known spectrum. | Checks |
| [Planted tree](../../04_weight_decoding/C_controlled_small_experiments/planted_resolution_tree/results/heldout_summary.json) | Refinement 0.1.1, O3B O4B | Dual interaction -0.0033339004 MSE, 95% [-0.0058395048, -0.0010191507]. One seed and unequal enabled capacities. | Full paired, 32 teachers |
| [Query pools](../../04_weight_decoding/C_controlled_small_experiments/query_pool_decoupling/results/heldout.md) | Refinement 0.1.1, O3E O4E | Disjoint minus reuse +0.009294812 KL, descriptive 95% [-0.003423893, 0.022270426]. Eight overlapping tasks. | Full paired, tasks |
| [Schedule and chunking](../../04_weight_decoding/C_controlled_small_experiments/schedule_and_chunking_matrix/stage2_scorer/results/heldout.md) | Refinement 0.2.0, O3C O4C | Three sweeps minus greedy -0.0200320 MSE, 95% [-0.0222693, -0.0178800]. Joint ridge 0.1929850 beat cyclic 0.2006599. | Full paired, 16 subjects |
| [Co-scaling and symmetry](../../04_weight_decoding/C_controlled_small_experiments/coscaling_and_symmetry_stress_matrix/results/heldout.md) | Frozen dual ridge source, O3H O4A | Study 1. Allocation passed, gauge comparison missed. | Full paired, 32 teachers |
| [LoRA synthesis](../../04_weight_decoding/C_controlled_small_experiments/transformer_lora_synthesis/) | 0.5.0, O2F O4E | SVD minus base +4.48718 nats/byte. Conditional prefix 2.17539 vs base 2.51971, better on two of four domains. | Frozen scores |
| [LoRA abstention](../../04_weight_decoding/C_controlled_small_experiments/transformer_lora_hillclimb%5Fv2/) | 0.5.1, O3D O4C | Checked ridge minus base +1.42652 disjoint and +0.59160 compositional nats/byte. Both lost. | Seed and unit means |
| [Conic multitoken](../../04_weight_decoding/C_controlled_small_experiments/transformer_lora_conic_multitoken_v3/) | Study 0.5.2, O3E O4E | Six steps minus base -0.37918 disjoint, +0.13561 compositional nats/byte. Only unit conversion gained on disjoint tasks. | Seed and unit means |
| [Secant KL](../../04_weight_decoding/C_controlled_small_experiments/transformer_lora_secant_kl_v4/) | Study 0.5.3, O3F O4C | Refined minus linear +0.088454 disjoint, -0.283083 compositional nats/byte on reused panels. | Seed and unit means |
| [410M scale gate](../../04_weight_decoding/C_controlled_small_experiments/transformer_lora_scale_gate_410m_v5/) | Study 0.6.0, O4E | Locked loss 1.723252 to 1.607325, both 5/256 exact. Selected loss 1.389223, only 2/256 exact. | Seed and unit means |
| [Multi-block edits and merges](../../04_weight_decoding/C_controlled_small_experiments/multiblock_editing_and_merging/) | Editing 0.4.0, O3G O4F | At 32 edits, sequential vs single strict flips 27 vs 25 on Pythia and 21 vs 6 on SmolLM2 (+46.9 pp, 95% [25.0, 65.6]). Sequential PPL 1906.89 and 510.7. | Paired omission records |
| [Collateral controls](../../04_weight_decoding/C_controlled_small_experiments/multiblock_collateral_hillclimb%5Fv2/RESULTS.md) | Editing 0.5.0, O3G O4F | Reused panel, combined strict 29/32 and 22/32, paraphrase 8/64 and 12/64, PPL 142.36 and 55.50. | Paired omission records |
| [Subject routing](../../04_weight_decoding/C_controlled_small_experiments/causal_subject_routing_v3/) | Study 0.5.1, O4F | Early minus late paraphrase flips 0 pp [0, 0] and +6.25 pp [-1.56, 14.06]. Neither clear. | Paired bootstrap and exact tests |
| [Relation frames](../../04_weight_decoding/C_controlled_small_experiments/relation_frame_paraphrase_v4/) | Study 0.5.2, O4F | Five verb changes reduced flips from 8 to 5 and 15 to 11 of 64. Reused panel with prior source exposure. | Paired omission records |
| [Paraphrase scale gate](../../04_weight_decoding/C_controlled_small_experiments/scale_gate_paraphrase_v5/) | Study 0.6.0, O4F | SmolLM2-360M 26/64 and Pythia-410M 30/64 or 24/64. Every route 0/32 on both wordings. | Paired omission records |

The [large-study guide](../../04_weight_decoding/E_empirical_large_experiments/README.md) links the shared AlphaEdit runner. The first four editing rows report Pythia-70M then SmolLM2-135M. Counts at different edit budgets refer to different batches. The [scorecard](overnight_hillclimb_scorecard.md) separates transfer, strict attribution and collateral effects.

| Reproduction or larger study | Version and nodes | Evidence and scope | Replay |
| --- | --- | --- | --- |
| D [SANE](../../04_weight_decoding/D_reproduced_medium_experiments/sane/) | 0.1.0-0.2.0, O2F O4E | CIFAR-10 accuracy Spearman 0.5427 vs -0.0484 upstream. A constant code led CIFAR-100 ranking. Reused folds. | Report |
| D [Text-to-LoRA](../../04_weight_decoding/D_reproduced_medium_experiments/text_to_lora/) | Study 0.1.0-0.3.0, O2F O4E | OpenBookQA 74.40% vs 54.40% base, 500 items. Five reconstruction media failed. Later SFT development results include no new benchmark score. | Report |
| D [AlphaEdit](../../04_weight_decoding/D_reproduced_medium_experiments/alphaedit/muat/) and E [sequential edits](../../04_weight_decoding/E_empirical_large_experiments/sequential_edits.py) | Editing 0.1.0-0.2.0, O3G O4F | GPT-2 XL, 1,000 edits. Refresh raised preference 0.8587 to 0.8638 and reduced PPL 15.7164 to 15.4863. At 3,000 edits adaptive vs static preference 0.8297 vs 0.8198. Single order. | Report |
| D [Recurrent generation](../../04_weight_decoding/D_reproduced_medium_experiments/recurrent_parameter_generation/results/heldout.md) | Refinement 0.2.0, O3C O3D | Behavioral minus noise diffusion +0.450758 KL, descriptive 95% [0.414482, 0.492653]. Lost on 8/8 tasks. One-step ridge KL 0.177657 aligned and 0.326593 cross-architecture. | Full paired, tasks and draws |
| E [Scratch comparison](../../04_weight_decoding/E_empirical_large_experiments/from_scratch_bakeoff/) | Pre-release heads, O2F O4E | Best 24.81% vs 10% zero and 64.96% teacher on familiar layouts. All six functional arms incurred higher KL than zero weights on a new residual layout. | Assignment and sign tests |
| E [Scratch follow-up](../../04_weight_decoding/E_empirical_large_experiments/from_scratch_hillclimb%5Fv2/) | 0.5.0, O3D O4C | 36.54%, 0.83521 KL. Change vs SANE -0.32364 [-0.35499, -0.29302]. Augmented minus strict +0.00148 [-0.00401, 0.00604] on residual tasks. | 320 rows, 40,320 assignments |
| E [Dense Qwen fine-tunes](../../04_weight_decoding/E_empirical_large_experiments/llm_weight_decoding/) | Study 0.1.0-0.2.1, O3A O4E | Five held-out checkpoints, behavioral R² -7.0018 and reconstruction cosine 0.01373. No decoder passed the synthesis gate. | Report |
| E [Yoneda decoding](../../04_weight_decoding/E_empirical_large_experiments/yoneda_decode/) | 0.3.0, O2D O2F | ViT to ResNet-18 56.8375% on unseen ten-way tasks. Pythia held-out teachers averaged 25.13% on four choices. Weak symbolic transfer. | Report |
| E [Yoneda grafting](../../04_weight_decoding/E_empirical_large_experiments/yoneda_graft/) | Study 0.1.0, O2D O4E | Whisper retrieval 157/200 after 128 anchors. All hits came from calibration-present words. | Report |
| E [72M forecast](../../04_weight_decoding/E_empirical_large_experiments/zero_base_probe_scaling_law/results/heldout.md) | Study-local law, O3H O4G | Study 4. Pooled R² 0.707342, all within-channel R² negative. | 60 forecasts and task-family |
| E [Coupled GSVD](../../04_weight_decoding/E_empirical_large_experiments/coupled_multilayer_gsvd_decoding/results/heldout.json) | O3D O4G | Study 5. ARC-Challenge 38/128 vs 36/128. | Signed export |
| E [Routed blocks](../../04_weight_decoding/E_empirical_large_experiments/routed_block_growth_and_subspace_beam/results/heldout.json) | O3C O4I | Study 6. ARC-Challenge 37/128 vs 36/128. | Signed export |
| E [Recurrent transfer](../../04_weight_decoding/E_empirical_large_experiments/cross_paradigm_ssm_transformer_and_recursion/results/heldout.json) | O3C O4E | Study 7. ARC-Challenge 36/128 in both arms. | Signed export |
| E [Compact bridge](../../04_weight_decoding/E_empirical_large_experiments/orthogonal_1b_8b_bridge_gate/results/heldout.json) | O3J O4H | Study 9. ARC-Challenge 35/128 vs 36/128. | Signed export |
| E [Dense synthesis](../../04_weight_decoding/E_empirical_large_experiments/clean_slate_dense_transformer_synthesis/results/heldout_receipt.json) | O3M O4J | Study 24. Both generated trunks scored 0/256. | Committed receipt |
| E [Expansion and repacking](../../04_weight_decoding/E_empirical_large_experiments/elastic_dense_expansion_and_repacking_1b_8b/results/heldout_receipt.json) | O4I | Study 25. Repacking passed retention and gained four Challenge answers. | Committed receipt |

### Allocation, transfer and forecasting

The [historical estimators](frontier.py) check the [original lists](_frontier_pins.py) for Studies 1, 3 and 4. The other ARC comparisons use the signed upstream outputs in the [export table](_export_pins.py).

#### Study 1. [Probe-rank allocation](../../04_weight_decoding/C_controlled_small_experiments/coscaling_and_symmetry_stress_matrix/results/heldout.md)

The development manifest identifies the weight-decoding dual ridge solver by SHA-256 `5d17f8cc75a444c61a0d86e63b0c11f0f27d6a2857c8a77112b6070f7710282f`. Resample 32 teachers together across arms, 10,000 draws with seed 17893. Negative MSE favors the proposed allocation. At 96,778,240 modeled FLOPs, (77 probes, rank 64) minus the mean of (53, 110) and (101, 18) was -0.0155140283, 95% [-0.0170724141, -0.0139747192], upper -0.0137454414. A passed.

Under combined gauge changes, behavioral minus raw was +0.0332605844, 95% [0.0283363303, 0.0381490242], upper +0.0389947738. B failed. The two controls do not establish a global optimum.

#### ARC-Challenge on a shared panel

Studies 2, 5, 6, 7, 8, 9 and 15 use the same stock Qwen2.5-0.5B-Instruct receiver and 128 held-out questions. Stock scored 36/128 (28.125%). Each row uses upstream accuracy, a paired 95% interval in percentage points and the two-sided sign test. The shared panel makes the rows dependent.

| Study and signed result | Edit | Change in correct answers | 95% interval (pp) | p |
| --- | ---: | ---: | ---: | ---: |
| [2. Routing](../../03_behavioral_algebra/E_empirical_large_experiments/label_free_lcb_and_post_emergence_flow/results/heldout.json) | 36/128 | 0 | [-2.34375, +2.34375] | 1.0 |
| [5. Coupled GSVD](../../04_weight_decoding/E_empirical_large_experiments/coupled_multilayer_gsvd_decoding/results/heldout.json) | 38/128 | +2 | [-1.5625, +4.6875] | 0.625 |
| [6. Routed blocks](../../04_weight_decoding/E_empirical_large_experiments/routed_block_growth_and_subspace_beam/results/heldout.json) | 37/128 | +1 | [-3.125, +4.6875] | 1.0 |
| [7. Recurrent transfer](../../04_weight_decoding/E_empirical_large_experiments/cross_paradigm_ssm_transformer_and_recursion/results/heldout.json) | 36/128 | 0 | [-4.6875, +4.6875] | 1.0 |
| [8. Compact anchors](../../03_behavioral_algebra/E_empirical_large_experiments/compact_anchor_and_verifier_purification/results/heldout.json) | 36/128 | 0 | [-3.90625, +3.90625] | 1.0 |
| [9. Compact bridge](../../04_weight_decoding/E_empirical_large_experiments/orthogonal_1b_8b_bridge_gate/results/heldout.json) | 35/128 | -1 | [-3.125, +1.5625] | 1.0 |
| [15. Cross-family synthesis](../../03_behavioral_algebra/E_empirical_large_experiments/cross_family_llm_synthesis/results/heldout.json) | 38/128 | +2 | [-1.5625, +4.6875] | 0.625 |

All seven intervals include zero. The two largest observed gains were two answers each. The separate 64-question GSM8K development panel did not determine these scores.

#### Study 3. [Cross-tokenizer comparison](../../02_behavioral_fingerprinting/E_empirical_large_experiments/cross_tokenizer_dense_observables/results/heldout_summary.json)

At rank 8, lexical CLR vs byte NLL scored 151 vs 139 of 256, +0.046875, 95% [-0.0078125, 0.09765625], inconclusive. The [pairs](../../02_behavioral_fingerprinting/E_empirical_large_experiments/cross_tokenizer_dense_observables/results/heldout_receipt.json) yield 32 vs 20 exclusive hits. Resample within four domains of 64, 10,000 draws with seed 571. PPL ratios 1.0 and 1.001654531477136 both passed 1.01.

Different observation budgets and no held-out base arm prevent attributing the gain to transfer. The lexical and shuffled edits each preserved all 128 validation choices.

#### Study 4. [Zero-base forecast](../../04_weight_decoding/E_empirical_large_experiments/zero_base_probe_scaling_law/results/heldout_summary.json)

The 72M model starts with zero output logits on nonzero features. The [local law](../../04_weight_decoding/E_empirical_large_experiments/zero_base_probe_scaling_law/law.py) has no separate distribution version. The 60 predictions from 1M, 10M and 35M give R² 0.707341781 and RMSE 0.841631720. Scalar, random dense and active dense R² were -110.013023713, -37.123423396 and -74.577214274.

At 65,536 probes and rank 512, active minus scalar closed-form KL was -3.250859380 vs predicted -1.301355608. Random dense scored 1.148602 vs active 1.189563. Bandwidth and selection changed together.

All 256 ordered four-family resamples kept prose weight at 50%, giving exploratory 95% [-3.703240171, -2.798478052]. This measures task mix only. One seed and task means cannot quantify query or training variation.

### Checkpoint revisions

The following revisions describe earlier checkpoint panels. E1 and the numbered references in this historical table refer to the original protocols. For the current ARC panel, use the [stock revision and donor identities](../../03_behavioral_algebra/E_empirical_large_experiments/label_free_lcb_and_post_emergence_flow/results/dev_freeze_manifest.json) and the individual study manifests.

| Repository | Revision | Studies |
| --- | --- | --- |
| `BAAI/bge-large-en-v1.5` | `d4aa6901d3a41ba39fb536a557fa166f842b0e09` | Grafting |
| `EleutherAI/pythia-1.4b` | `fedc38a16eea3bd36a96b906d78d11d2ce18ed79` | E1 |
| `EleutherAI/pythia-160m` | `50f5173d932e8e61f858120bcb800b97af589f46` | E1, 2 |
| `EleutherAI/pythia-1b` | `f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2` | E1 |
| `EleutherAI/pythia-410m` | `9879c9b5f8bea9051dcb0e68dff21493d67e9d4f` | E1, 2, 3, LoRA and editing |
| `EleutherAI/pythia-70m` | `a39f36b100fe8a5377810d56c3f4789b9c53ac42` | E1, 2, LoRA and editing |
| `HuggingFaceTB/SmolLM2-1.7B` | `effd688a12921b4cc83e3312b6feb579f70f9c71` | E1, 3 |
| `HuggingFaceTB/SmolLM2-1.7B-Instruct` | `31b70e2e869a7173562077fd711b654946d38674` | 2, 5, 6, 7, 8, Bridge |
| `HuggingFaceTB/SmolLM2-135M` | `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` | Editing |
| `HuggingFaceTB/SmolLM2-360M` | `f8027fd0eaeea54caa13c31d31b9fdc459c38b49` | E1, 3, 5, 6, 7, 8, Editing |
| `MIT/ast-finetuned-audioset-10-10-0.4593` | `f826b80d28226b62986cc218e5cec390b1096902` | Grafting |
| `Qwen/Qwen2.5-0.5B` | `060db6499f32faf8b98477b0a26969ef7d8b9987` | E1, 2, 5, 6, 8, Bridge |
| `Qwen/Qwen2.5-1.5B` | `8faed761d45a263340a0528343f099c05c9a4323` | E1, 2, 8, Bridge |
| `Qwen/Qwen2.5-3B` | `3aab1f1954e9cc14eb9509a215f9e5ca08227a9b` | 2, Bridge, Grafting |
| `Qwen/Qwen2.5-3B-Instruct` | `aa8e72537993ba99e69dfaafa59ed015b17504d1` | Grafting |
| `Qwen/Qwen2.5-7B` | `d149729398750b98c0af14eb82c78cfe92750796` | 2, Bridge |
| `Qwen/Qwen2.5-Coder-1.5B` | `df3ce67c0e24480f20468b6ef2894622d69eb73b` | E1, 2, 3, 5, 6, 7, 8 |
| `Qwen/Qwen2.5-Coder-3B` | `09d9bc5d376b0cfa0100a0694ea7de7232525803` | Bridge |
| `Qwen/Qwen2.5-Coder-7B-Instruct` | `c03e6d358207e414f1eca0bb1891e29f1db0e242` | Bridge |
| `Qwen/Qwen2.5-Math-1.5B` | `4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2` | E1, 2, 5, 6, 8, Bridge |
| `Qwen/Qwen2.5-Math-7B-Instruct` | `ef9926d75ab1d54532f6a30dd5e760355eb9aa4d` | Bridge |
| `SakanaAI/text-to-lora` | `6e571eda2188b216f027263cd28c99c0fdcf2fa3` | Text-to-LoRA |
| `TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T` | `59f6f375b26bde864a6ca194a9a3044570490064` | E1, 2, 3, 8, Bridge |
| `facebook/dinov2-base` | `f9e44c814b77203eaa57a6bdbbd535f21ede1415` | Grafting |
| `facebook/wav2vec2-base-960h` | `22aad52d435eb6dbaf354bdad9b0da84ce7d6156` | Grafting |
| `google/siglip-base-patch16-224` | `7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed` | Grafting |
| `google/vit-base-patch16-224` | `3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3` | Grafting |
| `gpt2-xl` | `15ea56dee5df4983c59b2538573817e1667135e2` | AlphaEdit |
| `intfloat/e5-large-v2` | `f169b11e22de13617baa190a028a32f3493550b6` | Grafting |
| `microsoft/resnet-50` | `34c2154c194f829b11125337b98c8f5f9965ff19` | Grafting |
| `mistralai/Mistral-7B-Instruct-v0.3` | `c170c708c41dac9275d15a8fff4eca08d52bab71` | Bridge |
| `openai/whisper-small` | `973afd24965f72e36ca33b3055d56a652f456b4d` | Grafting |
| `state-spaces/mamba-1.4b-hf` | `6e46eae61c27280517feef46f536d16b91076f08` | 7, Bridge |
| `state-spaces/mamba-370m-hf` | `b519127f5bfaaa1c27dd938dad051ec360972b23` | 7 |
| `thenlper/gte-large` | `4bef63f39fcc5e2d6b0aae83089f307af4970164` | Grafting |
| `unsloth/Llama-3.2-3B-Instruct` | `006f5dcd1393c3add266de40994ba96225e9689d` | Grafting |

## Historical study paths

Use `legacy-layout` for studies that resolve paths relative to their original
files. It restores the separate decoding, editing and refinement packages,
their studies and the five experiment links. Changed package files come from
[fixtures](fixtures/) at revision `8e9b67fe7241`. The builder and mount check
work offline from a plain archive. Use `--repo-root PATH` to select the source.

```sh
python -m tooling.prescale_readiness legacy-layout --check-mounts
python -m tooling.prescale_readiness legacy-layout --output-dir /tmp/muat-history
python -m tooling.prescale_readiness legacy-layout -- sh -c 'python -m pytest -q \
  03_weight_decoding/C_controlled_small_experiments/transformer_lora_hillclimb_* \
  04_weight_editing/C_controlled_small_experiments/relation_frame_paraphrase_v4'
```

The mount check records local sources and remote destinations in JSON using
a stand-in for Modal. A missing or empty input fails the check before any
command runs. No image is built and no job is submitted.

Use an empty output directory outside the source tree. Without one, the
workspace is temporary. Treat staged files as read-only. Editing a hardlink
in place changes the source. Files are copied when linking is unavailable.

A command after `--` or `--run` runs in the workspace with the four package
source directories and workspace root first on `PYTHONPATH`. The launcher
returns its exit code. For tests that read Git history, including the
relation-frame suite above, launch from a checkout containing the original
commits. The launcher uses a private index and reads local Git objects.

## Behavioral refinement

Replay also checks the five earlier studies in behavioral algebra and weight decoding, their checksum
lists, pinned source trees, freeze digests and start receipts. It recomputes
the teacher interaction and sign swaps, task means and disjoint-pool contrast,
specialist regrets and paired depth contrasts. The bootstrap uses the original
CPU generators. Replay reads saved observations without loading weights or
dispatching scoring. See the [study tables](../../04_weight_decoding/README.md).

## Behavioral fingerprinting

Current package versions are behavioral-fingerprinting 1.0.0, behavioral-algebra 1.0.0 and weight-decoding 1.2.0. For the earlier cross-tokenizer study, replay uses [fingerprinting 0.5.0 metadata](fixtures/behavioral-fingerprinting-0.5.0/pyproject.toml).

The [0.4.0 fixtures](fixtures/behavioral-fingerprinting-0.4.0/) preserve the metadata, readouts and tests pinned before 0.5.0. Replay imports the three historical modules in a temporary package and checks the current streaming sources separately. The original 269 manifest entries and 14 archived versions remain required.

On Linux x86-64, replay uses scalar logarithms and exponentials in the
isolated historical modules to avoid differences in vector math. Six derived
designs have separate exact SHA-256 values paired with their original hashes
in the verifier. This accounts for platform rounding in log and Gram features.
The four Gram-based designs also have pins for the 256-column OpenBLAS reduction.
All source, input archive, prediction and metric checks still apply.

The [fixtures](../../02_behavioral_fingerprinting/E_empirical_large_experiments/fixtures/)
contain observations from 200 models. The saturation study used 16 families
and a seeded subset of 120 of the 142 declared parents. The report reproduces
both published grids and adds the 142-parent curve under `all_parents`.
The latter is a descriptive calculation outside the frozen comparison.

The development replay repeats nested leave-one-family-out selection on
12 families for accuracy, relative domain NLL and item contrasts. The joint
study scores frozen readouts on four reserved families. The open-text bank
has seven math buckets and one programming bucket. Each contributes 12
observation passages and four evaluation items. Eligibility leaves 149 and
92 development rows, then 35 and 19 reserved rows, respectively.

The relative study reuses those reserved outcomes. It is exploratory.
Pooled R² uses the development mean as its reference. Within-row R² centers
both profiles, divides squared error by the centered target energy for that
model, and averages model scores equally. Standardized R² also divides each
centered profile by its own population standard deviation. It equals twice
the mean centered cosine minus one on the same directional rows.

We treat population standard deviations at or below `std_tol` (default
1e-12) as constant. We exclude constant targets from all within-row
averages. For the remaining `valid_target_rows`, a constant prediction has
zero centered profile and contributes 0 to within-row centered R².
Only pairs with both profiles varying count toward `directional_valid_rows`
for cosine and standardized R². Each metric returns `None` (JSON `null`)
when its eligible count is zero. Pooled R² against the development mean
still uses all rows.

## Weight decoding

The bakeoff verifies frozen scores and 106 recorded tensor comparisons per
device. It repeats the assignment and sign tests. The follow-up reconstructs
320 rows across eight methods and five layouts, averages layouts by task and
tests all 40,320 assignments. LoRA ablations aggregate two seeds per
unit before averaging units. Exact counts use the example denominators.
Gate 1 uses the saved pairwise distances on 16 training adapters.

## Weight editing and scorecards

Versions 0.4.0 through 0.6.0 reconstruct strict leave-one-edit-out flags
from Base misses, edited hits and omission outcomes. Anchor perplexity
uses total NLL divided by total tokens before exponentiation. The replay
repeats the original paired bootstrap and the exact McNemar tests where
paired hits were recorded. It reconstructs both scorecards from their inputs
and checks the optional fidelity report when present.

## A2 single-pass fidelity

When the [fidelity summary](consistent_fidelity_summary.json) is present,
`replay --verify` checks its SHA-256 digest and aggregate invariants,
including teacher gates, subject means, swap counts and edit outcomes.
The 95% sequence-bootstrap intervals are recorded intervals from the
benchmark run. The aggregate JSON lacks the sequence data needed to
recompute them offline. The benchmark reads its earlier length audit from
a separate [hash-pinned pilot](consistent_fidelity_length_pilot.json).

These checks replay evaluation and statistics. They do not retrain models,
repeat model forward passes or establish a general approximation theorem.

## Paired studies of probes, growth and generation

Studies 16 through 19 and 21 retain their paired observations. [Replay](paired.py) authenticates the [lists and receipts](_paired_pins.py) before recomputing statistics. The SHA-256 lists below identify the original evidence. Study 20 instead uses the [committed upstream receipt](../../03_behavioral_algebra/E_empirical_large_experiments/generalist_manifold_denoising_and_fusion/results/heldout_receipt.json). Use the repository command above for all six.

### [Active boundary probes and gauge canonicalization](../../02_behavioral_fingerprinting/C_controlled_small_experiments/active_boundary_probes_and_gauge_canonicalization/results/heldout_report.md)

At 128 probes under the combined transformation, A passed against both
controls. LogDet reduced behavioral MSE on 32/32 teachers against each
control. The mean difference vs Random-Dense was -2.43816144e-06
(upper -1.96848671e-06) and vs Variance-Greedy was -5.70985012e-07
(upper -4.45820913e-07). B passed for behavioral canonicalization vs
uncanonicalized decoding with the hybrid panel, -0.01617096
(upper -0.01432749). The bootstrap resampled teachers with seed 81357.

SiLU rescaling changed the observed function (teacher drift MSE 0.0108061).
Unpaired LogDet also recovered scale (MAE 2.43e-16) and had lower behavioral
MSE than the hybrid boundary split on 32/32 teachers. B does not establish
that boundary pairs are necessary.

Reproduce development with `python evaluate.py`.

<details>
<summary>File digests (SHA-256)</summary>

```text
a8a2f9bdf9ee62a4d2f89388350bd8a0562ef52ba1ef50f3036f06a4282250ff  SHA256SUMS
09a2447b5ac19fb97d4881b7895cc6e1bf0d5f0304525414e4ab856530dd0816  stage2_scorer/SHA256SUMS_STAGE2
f15d7f6a8e79fab6b05413aa37df7c01cb902cc8c27ebea1430e33b9aef6cdf8  results/dev_freeze_manifest.json
57bea9e8f950b22225db9c43030020905e97ae6307770b9b528785224dc24d2a  stage2_scorer/scorer_binding.json
3a47c2b369be5eae4fea62b51a9eede5347e0411ae170fb9fe8246855664a8cc  results/heldout_receipt.json
65015590cca3564c44e4ee8df14485c584daf7ed50d626eb7d1d9b7edbc7b790  results/heldout_paired_vectors.json
5cbf113192912e8addd6c4efdaae11349850ec0709851781f16454435cdd6f34  results/heldout_summary.json
d0ce45fa255e921beeaae0afb1a2237eeb9f744d853d8ccc9ce26114276d6a01  results/heldout_report.md
```

</details>

### [Hypernetwork prior and analytic readout polish](../../04_weight_decoding/C_controlled_small_experiments/hypernet_prior_plus_analytic_readout_polish/results/heldout_report.md)

A passed against the raw prior on 32/32 teachers. The MSE difference was
-0.03199204 (upper -0.02730287) and the median update took 7.816313 ms
(< 50 ms). B passed against the identically polished mean-response control,
-0.24014003 (upper -0.22374243). Seed 85113 resampled 16 familiar and 16
unseen combinations separately.

These comparisons leave relative efficiency open. Three shared sweeps
narrowly beat the selected disjoint panel (0.051802 vs 0.052265 MSE).
Descriptively, 16 gradient replay steps reached 0.039275 in 6.973 ms vs
7.865 ms total for the selected method, at higher modeled FLOPs.
Python 3.12.13 reproduces the summary floats byte for byte. On Python
3.11.18, summation can move a bootstrap upper bound by one ULP (about
1e-17). The repository verifier allows 1e-10 absolute error on floats only.

Reproduce development with `python model.py`, `python development.py validate`
and `python development.py freeze`, in that order.

<details>
<summary>File digests (SHA-256)</summary>

```text
c5fadbbe934ebbbc3b8dff3104f99eec61408ab5ca4a6ccc8ca62c62dbc53934  SHA256SUMS
4ddfe2935670f04b1a9698c28d8df6f9357bc0d3abd484ef31dd515c1501c7c0  stage2_scorer/SHA256SUMS_STAGE2
39181fdc262bfd6c14cb22c52bbb0b52bcc4fe605bdeaaca44667a75894ba798  results/dev_freeze_manifest.json
dfd2c9c201a85570ebf4fe28b30fe0ab32023af1bca2478ae9bfaa7e27801834  stage2_scorer/scorer_binding.json
ed8e861e94b2f9efa6f4a34ed0d1ea655fef445f277688e21e1b18bb2f1cca46  results/heldout_receipt.json
848bcaf8f73813df4c695dd3f446f8ec285dfd7c64ba18a207adcc340d0b19f8  results/heldout_paired_vectors.json
14e3ef2c728d60b517a70410c727b586e25d0943da4e15be63d3ff9999dc1351  results/heldout_summary.json
565b4ec342a20f4e892e5b002713d75c4f7db6c46acc3bf3d3cd679f307933e4  results/heldout_report.md
```

</details>

### [Shared dense growth and compartmentalized experts](../../04_weight_decoding/C_controlled_small_experiments/shared_dense_growth_vs_compartmentalized_experts/results/heldout_report.md)

Each grown arm used 46,928 total FP32 bytes (+12,960 bytes or +3,240
floats) and 31,597,682,688 matrix FLOPs. A failed. Widening and the selected
contrastive router both solved 77/512 compositions, with widening KL
+0.015866 nats higher.

B passed only the frozen directional rule. Widening solved 128/768 tasks
vs 126/768 for repacking (+0.2604 pp), with background NLL ratio 0.999814.
The descriptive 95% interval was [-0.3906, +0.9115] pp, resampling ordered
pairs and primitive skills within type (seed 3941). There was one training
seed. C failed because both contrastive and cosine routers fired on 0/256
background examples, leaving no strict decrease.

Reproduce development with `python develop.py` then `python freeze.py`.
The study used mypy 1.19.1 for `mypy --strict .`.

<details>
<summary>File digests (SHA-256)</summary>

```text
eb40936fca5e71a01ceb90a879b96647561bad857e859c53b4fa8ef7a3ec53b6  SHA256SUMS
e6301cb3ddff932de7be795030d5db3418fc2b1d9249a7786b973bec17c9341a  stage2_scorer/SHA256SUMS_STAGE2
bc47e4cb4097c4db36220d914a1ab6a643501e015da76c21550672a4a374e041  results/dev_freeze_manifest.json
0778b38f9b480385fdfcdbc2ee6294d351857253cc169afc9be9f25164a1e8b0  stage2_scorer/scorer_binding.json
38cf0ad3074723e7b11693e212e0c9ef28fcdebc3fd4b68f065bc8949f9dd0a5  results/heldout_receipt.json
d913b7acc13796bf985113e80390d1af5c1b940c33cbe0cd91bd82d2195949a0  results/heldout_paired_vectors.json
036eb8880a4af2af74d5407143563794b257f2982e100e3f3bacbb3e3be0481f  results/heldout_summary.json
c387b6fdc67a7d0192f4a6e077ffc2c636c753a22bc87571654fbc27a5f0453b  results/heldout_report.md
```

</details>

### [Nonlinear superposition and linear nullspace editing](../../04_weight_decoding/C_controlled_small_experiments/nonlinear_superposition_vs_linear_nullspace/results/heldout_report.md)

All three adjusted upper bounds were negative. A passed for clean generation
vs linear editing at M/d >= 2, with fresh-token MSE difference -0.00949659
(upper -0.00834769). B passed against the parameter- and FLOP-matched delta
editor, -0.00812087 (upper -0.00750269), weighting tangled bases 1/2, gate
bases 1/4 and up bases 1/4. C passed on task MSE against the better of mean
and swap for each teacher, -0.02398534 (upper -0.01962612). Seed 390
resampled assignment pairs within cells. A separate swap-only test enumerated
all 65,536 sign patterns of 16 pairs, giving a one-sided tail of 1/65,536.

At M/d = 1 linear editing beat clean generation. At M/d = 4 fresh background
drift was 0.017652 for clean generation vs 0.000425 for linear editing.
The drift cap applied only on probes. The [scorer](../../04_weight_decoding/C_controlled_small_experiments/nonlinear_superposition_vs_linear_nullspace/stage2_scorer/evaluate_heldout.py#L51)
sets two PyTorch CPU threads at line 51.

Reproduce development with `python development.py`, `python validate.py`
and `python freeze.py`.

<details>
<summary>File digests (SHA-256)</summary>

```text
fb25c18a6c55f754e24e08413697e1f1eb72c04006a04ff59165dc1339d99be4  SHA256SUMS
c7a75ec6fe4977dd7e5ee1777c524ffb0f446da10229ee260af3eb38cd097775  stage2_scorer/SHA256SUMS_STAGE2
07f6c25f56f4643c26735cdf07574276ec5fdad72627a7fabe7ed8953600af51  results/dev_freeze_manifest.json
0d07bf1a8d4f5dfa120113ad7bf7f3f36e8e86b7e923b77d6b000ef0ea8284ee  stage2_scorer/scorer_binding.json
d4e85d5c34e6509004b529d26448beeb21c947ab19cacfe46ef2994bb9169836  results/heldout_receipt.json
71ab2196b99352ece3bf411e2fc34ebc654264ff2f1bd48b489e857e574bbbcc  results/heldout_paired_vectors.json
87bc3ecfa05788f49634aab69cfaa9aa0575a45e934e9538bc390e117e23ea39  results/heldout_summary.json
87c2ae5f4136a701fb13c5f682f678db3ae02cf6975f876dfb3b4c813a5322a8  results/heldout_report.md
```

</details>

### [Study 20. Generalist fusion](../../03_behavioral_algebra/E_empirical_large_experiments/generalist_manifold_denoising_and_fusion/results/heldout_receipt.json)

The upstream GSM8K strict-match panel contained 256 reserved problems. Stock solved six and the Python specialist solved two. The fraction specialist, linear merge and spherical interpolation each solved one. Neither merge improved on the stronger specialist. The small number of correct answers limits precision.

### [Chunked hypernetwork bakeoff](../../04_weight_decoding/D_reproduced_medium_experiments/unstarved_chunked_hypernetwork_bakeoff/results/heldout_report.md)

The [frozen README](../../04_weight_decoding/D_reproduced_medium_experiments/unstarved_chunked_hypernetwork_bakeoff/README.md) covers Stage 1.
Part A (CIFAR-100) and the trunk-vs-polish comparison remain validation-only.
Part B evaluated the selected HybridTrunk-AnalyticReadout on 16 held-out
math/SQL specializations from three familiar bases, using 96 shared synthetic
sequences. Zero-base means no teacher trunk was supplied. The hybrid used a
learned dense prior, a shared fixed embedding and six extra readout probes.

Mean forward KL was 0.0239396682 nats/token and agreement was 83.1217%.
The unique minimum-cost assignment of the 16 x 16 matrix matched 16/16.
The exact tail 1/16! assumes uniformly exchangeable labels. Within each
base the correct student strictly beat all alternatives in its row
(70/70 comparisons, minimum gap 0.00502778 nats/token). This check is
descriptive. Paired teacher intervals (seed 181) are also descriptive.
KL differences were -0.0189868953 [-0.0227866909, -0.0154067571] vs shuffled
and -0.0570809515 [-0.0594486898, -0.0546366051] vs mean. The protocol
specified no binary held-out gate.

Reproduce development in the recorded environment with the following commands.
The frozen study was clean under Ruff 0.17.7. Ruff 0.14.9 reports E402 at
`stage2_scorer/evaluate_heldout.py:13`.

```sh
export OMP_NUM_THREADS=2
python bridge.py
python diagnostics.py
python teachers.py
python bakeoff.py --pilot
python bakeoff.py
python panel_control.py
python freeze.py
```

<details>
<summary>File digests (SHA-256)</summary>

```text
bab7accac40d0e11368771a03cd32974d432416f1d71c2e6760a8710b20f5c87  SHA256SUMS
a57a8be8958130c0c1bbb00cbc391b81d9b3b9e5a95654385bf8e2cfecfb8d28  stage2_scorer/SHA256SUMS_STAGE2
47d97bf4a4e434730efe4942419525c67c94070db7f7463e71d695e46bad2a50  results/dev_freeze_manifest.json
4184eef0d65631839d14dda15dcd188486f13f83dd266d8fbc3b9f79348eb4ad  stage2_scorer/scorer_binding.json
713b2ea179bb8d08e0437286587b3719c4a39ad1513e68fd7f314932cf74fafc  results/heldout_receipt.json
daed55167fffb5a07a3a7de75aea7213b9c492cc1f54e924d1e1dfa671669dc9  results/heldout_paired_vectors.json
61d2b66a175fc22e3c3e92afaf2aee6d459493560054811240b4f5fd48aec700  results/heldout_summary.json
01d807216bf2dec4b2671d84f1dd9c14bc348ac56b84e727271478c62c3e8628  results/heldout_report.md
```

</details>

## Load, transfer and dense synthesis

The [integrity checks](paired.py) authenticate 17 load and 21 transfer entries before replaying the paired observations for Studies 22 and 23. The [portable scorers](exports.py) verify the independent commitments for Studies 24 and 25.

### [Behavioral superposition load meter](../../02_behavioral_fingerprinting/C_controlled_small_experiments/behavioral_superposition_load_meter/results/heldout_report.md)

**2/3 contrasts passed.** Forty planted teachers of width 16 formed eight
matched seed clusters. The target was log2(M/d). The [paired observations](../../02_behavioral_fingerprinting/C_controlled_small_experiments/behavioral_superposition_load_meter/results/heldout_paired_vectors.json)
retain all five loads per cluster. The bootstrap used seed 302191 and
one-sided Bonferroni bounds.

| Contrast | Estimate | Bound | Decision |
| --- | ---: | ---: | --- |
| A. Combined squared error minus the smaller baseline error per teacher | -1.0929783185 | upper -1.0101530075 | Pass |
| B. Combined drift minus the smaller baseline deviation | -1.8834768763 | upper -1.8641726563 | Pass |
| C. Separation advantage in AUROC | 0 | lower 0 | Fail |

A compared the combined MUAT estimate with participation ratio (PR) and
the validation-selected sparse autoencoder (SAE, TopK 4 at 4x expansion).
It won 30/40 comparisons. In a post-hoc split A was +0.1732 on eight
cluttered low-load teachers (3/8 wins) and -1.4095 on the other 32.
The Jacobian-only ablation had lower mean squared error at every load.
The subset in the last column **includes M/d = 1**.

| Predictor | All R² | All Spearman | R² at M/d >= 1 |
| --- | ---: | ---: | ---: |
| Combined | 0.8400 | 0.9418 | 0.7542 |
| Jacobian only | 0.8869 | 0.9602 | 0.8246 |
| PR | - | - | 0.1543 |
| Selected SAE | - | - | 0.1539 |

Under the tested output-preserving transformations, combined drift rounded
to zero at ten decimals. B took the smaller of PR drift and the maximum SAE
deviation across the original and twin grid relative to the selected original.
PR supplied the minimum on 40/40 teachers (mean 1.8835). Selected SAE drift
was 2.0145 and worst-grid deviation was 2.3730. Grid coefficient of variation
had median 0.7064 and mean 0.7076. Four paired half-load clutter controls
moved mean PR/d from 0.3463 to 0.9793 with zero rounded combined change.
Outputs cannot reveal silent redundancy.

C tied at the ceiling (AUROC 1.0 on 16 clean high-load and eight scarred
low-load teachers). No method established superiority. Adaptation slack
rho = 0.0517 applies to this edit only. Five of six exploratory open profiles
hit the -1.0 calibration floor. None entered confirmation. These data cannot
establish capacity in real checkpoints.

### [Cross-architecture manifold transfer](../../03_behavioral_algebra/E_empirical_large_experiments/cross_architecture_manifold_transfer/results/heldout_summary.json)

**0/3 directional hypotheses supported.** The Transformer-trained predictor failed to improve on unchanged midpoints or raw single seeds on these 36 Mamba trajectories.
Both disadvantages appeared in all 48 generator-family averages. The bank
crossed 130M and 370M with six specializations and three seeds.

| Transfer test | Learned KL | Control KL | Control minus learned (nats) | Adjusted interval |
| --- | ---: | ---: | ---: | --- |
| Forecast, steps 4 and 12 to 20 | 0.003167 | unchanged midpoint 0.002244 | -0.000923314442 | [-0.001077782194, -0.000782709284] |
| Reconstruction, steps 4 and 12 | 0.000656 | raw single seed 0.000244 | -0.000411744628 | [-0.000451206572, -0.000381246548] |

The forecast beat the linear secant (0.004938) and temperature (0.017425)
in aggregate. On open validation SmolLM2's -0.000901 nats used the secant
as reference. Its gain against the unchanged midpoint was -0.000706.
Denoising targeted the inclusive three-seed probability mean.

Four-choice distributions came from byte-normalized continuations conditioned
on labeled probes. The fixed 24-item global panel contained six Python, five
SQL, eight math and five synthetic clinical/register items, with zero logic
or prose items. All six domains entered local evaluation. The 48-family
bootstrap (seed 93431) conditions on this bank. It cannot isolate architecture
as the cause or establish that transfer is impossible.

**Mixed-bank consensus** used known task-domain tags, two prompt variants
and labeled fit calibration across 54 Transformer and 36 Mamba donors.
Routing excluded held-out query labels. Matched byte lengths and balanced
positions give the programmatic length rule 25%. Clinical refers to
synthetic register tasks.

Consensus scored 241/576 (41.84%) against 258/576 (44.79%) for the
Qwen2.5-0.5B register specialist, seed 101. The -2.9514 pp difference
(adjusted [-9.8958, -0.1736] pp) uses an in-sample maximum reselected
on each draw. Holding that winner fixed gave a descriptive 95% interval
of [-7.29, +1.39] pp, crossing zero. Consensus beat 71/90 donors, including
all 36 Mambas. Exploratory accounting attributes nine of the 17 missing
answers to math and five to register tasks.

### [Study 24. Clean-slate dense synthesis](../../04_weight_decoding/E_empirical_large_experiments/clean_slate_dense_transformer_synthesis/results/heldout_receipt.json)

With the SmolLM2-135M vocabulary fixed, the conditioned trunk and the learned prior both produced 0/256 strict GSM8K matches. Stock produced 4/256. The comparison provides no evidence that conditioning helped on this panel.

### [Study 25. Expansion and repacking](../../04_weight_decoding/E_empirical_large_experiments/elastic_dense_expansion_and_repacking_1b_8b/results/heldout_receipt.json)

Repacking improved ARC-Challenge from 62/144 (43.06%) to 66/144 (45.83%) and passed retention. The displayed percentages differ by +2.77 pp. ARC-Easy slipped from 171/288 to 170/288. Widening scored 64/144 and 169/288 and failed retention. These point estimates give no general guarantee of improvement.

## Held-out Stage 2 results

Replay checks the frozen observations and local receipts. It cannot audit remote claim stores. Study 28 uses the upstream ARC export and retention checks.

### [Tokenizer boundaries, precision twins and load](../../02_behavioral_fingerprinting/C_controlled_small_experiments/tokenizer_quantization_invariance_and_scale_meter/results/heldout_report.md)

Moving shared bytes across a fixed completion gave zero healed discrepancy versus 1.844807 for naive slicing. The prompt denominator cancels algebraically when four log ratios are centered. This checks fixed strings only. Mean healed paraphrase and frame distances were 0.6565 and 0.3194 of the cross-repository BF16 median. All three methods ranked the correct chat model first on the sole eligible base/chat pair.

| Relative distance to parent | Pythia-410M | Qwen 1.5B base | Qwen 1.5B Instruct | SmolLM2 360M Instruct | Below 5% | Strict retrieval |
|---|---:|---:|---:|---:|---:|---:|
| FP16 | 6.04% | 1.57% | 1.69% | 1.66% | 3/4 | 4/4 |
| int8 | 5.92% | 3.15% | 3.32% | 4.73% | 3/4 | 4/4 |
| NF4 | 23.03% | 19.60% | 36.73% | 35.77% | 0/4 | 3/4 |

NF4 missed the Qwen instruct parent and had median distance 29.40%. Rowwise int8 and blockwise NF4 were dequantized for execution. These are sensitivity tests. No format met both universal thresholds.

The frozen width-16/64 calibration reached zero-shot log2-load R^2 = 0.996219 at width 256 (40 planted teachers, eight matched seeds, five loads). Jacobian and prediction drift were zero under reciprocal value/readout scaling. Real checkpoint load lacks ground truth. The four L40S medians were 18.10, 48.32, 49.49 and 23.43 ms. Each used five synchronized warm measurements after one warmup, excluding loading, tokenization and separate likelihood scoring.

The receipt binds the authorization reference, scorer and three outputs with zero retries. A reference records approval but cannot authenticate its author.

### [Pareto consensus and atlas retrieval](../../03_behavioral_algebra/D_reproduced_medium_experiments/non_diluting_pareto_consensus_under_wild_pollution/results/heldout_report.md)

**3/3 contrasts passed** on simulated four-choice data. Each regime used 100 donors, 90 pollutants and 120 independent families of six questions. Quarantine and clone detection use unlabeled probes. Five-fold route selection uses labeled fit examples. Inference assigns clusters from the prompt alone. Across both regimes all 12 routes selected vertices, giving zero evidence of an interior mixing benefit. Removing the quotient left accuracy unchanged.

- Under pollution, the selected donor tied the reselected oracle at 487/720 (0.000 pp, lower bound 0.000). Prior ClusterLCB scored 450/720 (+5.139 pp for the new rule) and inverse entropy 0/720 (+67.639 pp). Without fallback the simplex scored 485/720.
- With specialists, routing scored 588/720 versus the best single donor's 329/720 (+35.972 pp, lower bound +29.861 pp). Prior routing also scored 588/720. The bootstrap reselects the best donor on each of 10,000 paired family draws.
- On one synthetic power-law graph of 160,000 vectors, centered Quotient-HNSW recovered 9,927/10,000 strict IDs (Recall@10 0.9927, query lower bound 0.9891) versus 9,866/10,000 raw. Ranks 10 and 11 contained identical vectors for 43/1,000 queries. Median single-query latency was 2.567 ms and p99 was 68.73 ms. Construction, loading and exact reference search are excluded. Resampling queries cannot quantify graph-to-graph variation.

The receipt stores the authorization digest, nonce, seed, binding and three output hashes. Zero retries come from the pinned scorer. Offline checks rebuild clusters and routes and resample the recorded hits and times. They do not reconstruct the private graph or retime hardware.

### [Study 28. Trust-region repacking and widening](../../04_weight_decoding/E_empirical_large_experiments/trust_region_repacking_and_superposition_net2wider_1b_3b/results/heldout_receipt.json)

| Receiver | ARC-Challenge | ARC-Easy | Retention |
| --- | ---: | ---: | --- |
| Stock | 64/144 (44.44%) | 162/288 (56.25%) | Reference |
| Superposition-Net2Wider | 67/144 (46.53%) | 174/288 (60.42%) | Veto |
| Trust-region repacking | 64/144 (44.44%) | 171/288 (59.38%) | Veto |

Widening gained +2.09 and +4.17 percentage points using displayed rates. The reported ARC-Easy p = 0.0042 concerns accuracy. The receipt contains aggregate scores and artifact hashes, so it cannot independently reproduce that p-value. **Both candidates failed retention.**

### [Procrustes pinning and teacher count](../../04_weight_decoding/D_reproduced_medium_experiments/procrustes_gauge_pinning_and_teacher_scaling_law/results/heldout_report.md)

**1/3 contrasts passed.** Mode A uses teacher 0 as a fixed chassis with behavioral loss. Mode B and Unpinned add weight regression to aligned and raw weights respectively, with no external base. Prior is polished teacher 0. All arms see true-target repair data. Procrustes twins changed by at most 3.69e-14 in FP64. The separate probe section reached 5.28e-14 on open validation.

- A passed at 512 fit teachers. Forward KL was 1.080077 versus 4.034762 Prior and 1.771164 Shuffle. Both A and Prior matched 64/64 uniquely, with only 21/64 and 2/64 strict row wins. Shuffle matched 0/64 globally and 64/64 within domain. The [integer assignment check](procrustes_unique_assignment_adjudication.py) found global gaps of 48,055,232, 140,366,793 and 31,947 nanonats respectively. All eight within-domain optima were unique in each arm.
- B failed. Mode B KL 1.056159 exceeded Unpinned 1.022438 (paired difference +0.033721, upper +0.051905). The 16, 64 and 256 fit sizes forecast 1.016546 at 512. The three-point crossover N* = 2.13 lies below the measured range and remains descriptive.
- C failed. A solved 440/1,024 against Unpinned 1,008/1,024 and B 1,020/1,024. Selection for KL did not select the best solver. The external prose audit covered open teachers only. All 544/544 exceeded 1.8 nats/byte, so low in-generator NLL supplies no external fluency evidence.

The hierarchical bootstrap resamples eight domains then teachers 10,000 times. The receipt links binding, paired vectors and derived files. The binding fixes zero retries. The public receipt alone does not identify the approving person or prove the external reservation state.

### Probe observability and shape-conditioned decoding

**0/4 frozen gates passed** in the [probe observability test](../../04_weight_decoding/D_reproduced_medium_experiments/any_architecture_probe_observability_decoder/results/heldout_report.md). The 32 users and 32 foreign donors faced shared prompts with recurring rules. Transfer covered one unseen synthetic Transformer structure (7 layers, width 144, feed-forward width 400, 6 query heads, 3 KV heads, vocabulary 576). This gives no universal architecture guarantee.

1. **Precision.** FP32 execution met the broader 1e-6 goal in 0/64 models, the original 1e-5 limit in 45/64 and the revised 5e-5 limit in 64/64 (maximum 4.196e-5). All 64 models met both frozen FP64 thresholds for execution (`< 1e-12`, maximum 1.279e-13) and round-trip inverse error (`< 1e-12`, maximum 1.117e-13). Gate 1 failed because only 61/64 met the separate 2e-6 storage limit for FP32-rounded weights executed in FP64 (maximum 3.860604e-6).
2. **Scarce output.** Pooled KL was 1.004892 versus 0.723357 native. None of four paired upper bounds cleared zero. The raw control also changes the matching loss.
3. **Unseen output.** Pooled and the Mean shape prior produced the same complete permutation, including every error (20/32 each, paired p = 1.0). Strict row wins were 4 versus 3. Unique assignment gaps were 0.002092 versus 0.001255 total KL. Every transfer arm used true-target readout polish, so the matches cannot be attributed to fingerprint conditioning. The frozen fixed-point null permutes across rules. The descriptive within-rule tail was 18,048/110,075,314,176 (p = 1.640e-7). Paired correctness tests assume exchangeability despite one-to-one coupling. Pooled rollouts passed 0/32 times. Fifteen distinct sequences from one prefix and a printability/diversity screen establish no fluency.
4. **Editing.** Alignment improved donor KL from 1.873678 to 1.838370 and accuracy from 32.62% to 33.89% against the unedited user. Upper bounds failed for donor KL versus raw editing (+0.007006), original-rule NLL retention (+8.268% against 2%) and prose versus replacement (+0.560275). Zero edits bypass computation. For nonzero edits, damped ridge polish after restoring native coordinates admits 0.0464 gauge drift. The package applies optional polish in canonical coordinates before undoing the frame.

**Exploratory evidence.** Matched versus shuffled conditioning improved scarce KL before polish (upper bound -0.040101), but the advantage disappeared after polish (+0.003651). Neither unseen intervention cleared zero (+0.125237 before and +0.031003 after). Refinement changes compute, capacity and objectives together. The frozen bounds use 10,000 paired draws at one-sided alpha 0.0025.

The [35 public Lean theorems on gauge and block geometry](../../04_weight_decoding/B_theory) use exact arithmetic. For the [probe section](../../04_weight_decoding/B_theory/WeightDecoding/ProbeSection.lean), supply a positive-diagonal QR of the **square**, covariant probe cross-matrix. A one-dimensional identity embedding, unit probe and unit observation give cross-matrix 1 at depth zero, so the hypotheses have an instance. This establishes neither rank for a particular panel nor numerical stability. The global orthogonal frame leaves the readout unchanged. Rounding and tying the readout to the embedding require separate checks.

The 34 development and three scorer entries are pinned. The receipt binds authorization, input, vectors and summary. The scorer binding fixes zero retries. Replay pins the report separately and recomputes unique 32 by 32 assignments for all six arms.
