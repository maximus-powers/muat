# Text-to-LoRA + MUAT Drop-In Experiments

This directory vendors Sakana AI's official [`SakanaAI/text-to-lora`](https://github.com/SakanaAI/text-to-lora) codebase (pinned commit `8ba77493eb8c732bac41c22ca76117dcacfcf2a4`, Apache-2.0) alongside a minimal, diffable MUAT drop-in layer (`muat/` + `muat_dropin.py` + `muat.patch`) so baseline reproduction and MUAT interventions run through the exact same `HyperModulator`, `recon_trainer`, and evaluator.

See `UPSTREAM_ORIGIN.md` for full upstream provenance, license details, stripped non-code assets, and exact diff review instructions.

## Structure

```text
experiments/text_to_lora/
├── LICENSE                       # Verbatim Apache-2.0 upstream license
├── UPSTREAM_ORIGIN.md            # Pinned commit, hashes, stripped assets, commands
├── UPSTREAM_README.md            # Verbatim upstream README (commit 8ba77493)
├── muat.patch                    # Minimal unified diff against pristine 8ba77493
├── muat_dropin.py                # Top-level hook facade imported by recon_trainer
├── muat/
│   ├── probes.py                 # Conditioning media & frozen 1024-D projector
│   ├── losses.py                 # Low-rank effective-update & Sigma_fit losses
│   ├── eval.py                   # Whole-assignment M_ij gate, answer-only masks, tables
│   ├── data.py                   # SNI distinct-input grouping, Union-Find splits, quarantine
│   ├── generalist.py             # FP32->BF16 materialization, dev freeze, IUT, MT-LoRA parity
│   └── modal_runner.py           # Modal driver (preflight, eval-published, train-recon, generalist)
├── splits/
│   ├── lots_of_loras_490.json    # Verified 490-adapter census (479/11 published + clean split)
│   └── multi_domain_sources.json # Live-verified 32-family (8x4) + 4 probe source registry
├── tests/
│   └── test_text_to_lora_muat.py # Deterministic unit tests
├── configs/                      # Verbatim upstream YAML configs
├── scripts/                      # Verbatim upstream training & evaluation scripts
├── src/                          # Vendored hyper_llm_modulator + fishfarm
└── tasks/                        # Benchmark + active lol_* task metadata
```

## Exact Paper Reproduction vs. Adapted Experiments

To prevent apples-to-oranges comparisons, every run separates exact upstream reproduction from explicitly labeled adaptations:

1. **Exact Upstream Release Reproduction (`--mode eval-published`):**
   - Evaluates Sakana's released `SakanaAI/text-to-lora` checkpoint (`trained_t2l/mistral_7b_t2l/hypermod.pt`, `r=8, [q_proj, v_proj]`) through the unmodified vendored official evaluator.
   - Reference scores in `muat/eval.py` explicitly distinguish the authors' retrained GitHub README release (`UPSTREAM_README.md`, lines 166–190: `67.02 / 67.05` AVG across 10 benchmarks) from original paper SFT Table 2 and Reconstruction Table 6 (`arXiv:2506.06105`).
2. **Adapted `Lots-of-LoRAs` Reconstruction Medium-Swap & Loss Ablation (`--mode train-recon`):**
   - Trains the vendored `HyperModulator` (`factorized=True, pred_z_score=True`, fixed `1024`-D `TaskEncoder` input width with zero-trainable-parameter frozen projections) on all `479` public `Lots-of-LoRAs` `Mistral-7B-Instruct-v0.2` adapters (`r=16, lora_alpha=32, [k_proj, q_proj, v_proj]` — preserving all three modules with zero silent `k_proj` drop).
   - Compares matched conditioning media (`gte`, `passive_backbone`, `muat_probes`, `shuffled`, `constant`, `origin`) using one identical pre-clipped conditioning text span across media, plus reconstruction loss ablations (`factor_l1`, `effective_update_identity`, `effective_update_fit_cov`).
   - Preserves Sakana's published `479/11` split unfiltered (reporting its measured family overlaps verbatim) alongside the separately labeled family-disjoint clean split (`splits/lots_of_loras_490.json`).
   - Keeps downstream benchmark evaluation sealed during training, runs a pre-benchmark whole-assignment / source-group permutation $M_{ij}$ anti-collapse gate on `dev`, and retains the complete matched conditioning roster transparently.
3. **Adapted `Qwen2.5-1.5B-Instruct` Multi-Domain Generalist (`--mode train-generalist`):**
   - Uses `splits/multi_domain_sources.json`: `32` disjoint source families (`8` packs × `4` pillars: `coding`, `science_math`, `general_knowledge`, `knowledge_work_if`) built from `29` decontaminated SNI families + `3` live-verified open-license HF coding datasets (`ise-uiuc/Magicoder-OSS-Instruct-75K`, `bigcode/self-oss-instruct-sc2-exec-filter-50k`, `sahil2801/CodeAlpaca-20k`) plus `4` disjoint probe sources.
   - Enforces single-round `FP32 -> BF16` weight materialization, reload-from-disk grading, single `dev`-frozen candidate selection before opening `test`, pillar-stratified $\Sigma_d$ calibration sampling, cross-experiment benchmark quarantine, all-constituent 99% paired-bootstrap IUT, and independent `MT-LoRA` exposure parity (`<= 2%`).

## Four-Column Comparison Table Schema

| Benchmark | Paper / README Published | Upstream Repro | Upstream + MUAT Probes | Upstream + MUAT Ablations |
|---|---:|---:|---:|---:|
| ArcC | 77.42 | TBD | TBD | TBD |
| ArcE | 89.20 | TBD | TBD | TBD |
| BoolQ | 84.62 | TBD | TBD | TBD |
| GSM8K | 44.02 | TBD | TBD | TBD |
| HS | 67.08 | TBD | TBD | TBD |
| OQA | 75.07 | TBD | TBD | TBD |
| PIQA | 82.32 | TBD | TBD | TBD |
| WG | 63.14 | TBD | TBD | TBD |
| HE | 38.62 | TBD | TBD | TBD |
| MBPP | 48.71 | TBD | TBD | TBD |
| **AVG** | **67.02** | **TBD** | **TBD** | **TBD** |

## Usage

```bash
# Inspect every changed line of upstream code
cat experiments/text_to_lora/muat.patch

# CPU preflight on Modal
modal run experiments/text_to_lora/muat/modal_runner.py --mode preflight

# Evaluate Sakana's released Mistral-7B checkpoint
modal run experiments/text_to_lora/muat/modal_runner.py \
  --mode eval-published --run-id released_mistral7b --approve-7b

# Train adapted 479-adapter reconstruction runs (baseline vs MUAT probes vs fit-cov loss)
modal run experiments/text_to_lora/muat/modal_runner.py \
  --mode train-recon --medium gte --loss factor_l1 \
  --regime descriptions_only --split-mode published --run-id recon_gte --approve-7b

modal run experiments/text_to_lora/muat/modal_runner.py \
  --mode train-recon --medium muat_probes --loss effective_update_fit_cov \
  --regime descriptions_only --split-mode clean_family_disjoint \
  --run-id recon_muat_fitcov --approve-7b

# Adapted Qwen2.5-1.5B multi-domain generalist
modal run experiments/text_to_lora/muat/modal_runner.py \
  --mode train-generalist --run-id qwen1p5b_generalist
```
