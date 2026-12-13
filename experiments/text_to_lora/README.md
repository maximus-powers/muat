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
│   ├── eval.py                   # M_ij dev gate (effect, diversity, action), answer masks
│   ├── recon_report.py           # Reference scores, split-column table, benchmark rule
│   ├── data.py                   # SNI distinct-input grouping, Union-Find splits, quarantine
│   ├── generalist.py             # FP32->BF16 materialization, calibration, MT-LoRA parity
│   ├── generalist_stats.py       # Equal-pillar macro, cluster sign-flip + discordance IUT
│   ├── generalist_scoring.py     # Verified scorers (execution, numeric, exact, constraints)
│   ├── generalist_custodian.py   # Sealed test gold, exposure index, opened-item ledger
│   ├── behavioral_decoder.py     # Probe vectors b_i, ridge decoder b -> dW, probe controls
│   ├── runtime.py                # Import paths, optional-import stubs, SDPA, determinism, JSON
│   ├── hf_fishfarm_backend.py    # vLLM-free HF+PEFT fishfarm Model behind Sakana's vllm_eval
│   ├── benchmark_eval.py         # Official vLLM repro, HF/PEFT port, 10-benchmark suite
│   ├── released_checkpoint.py    # Pinned release digest, strict load, head-order binding
│   ├── code_sandbox.py           # Resource-capped subprocess grader + LiveCodeBench canaries
│   ├── lol_cache.py              # Pinned Lots-of-LoRAs download, embedding caches, Sigma_fit
│   ├── recon_training.py         # Recon config, trainer args, conditioning, one-medium training
│   ├── recon_gate.py             # Action errors vs origin/train-mean, answer-only dev KL, gate
│   ├── recon_runner.py           # Recon core (receipts first) + GPU entry point
│   ├── generalist_data.py        # Pinned streaming, distinct-input pools, LCB, quarantine
│   ├── generalist_model.py       # Hook-based LoRA fits, NLL scoring, code refinement
│   ├── merging.py                # Cholesky protected operators, TA/TIES/DARE-TIES/KnOTS
│   ├── generalist_candidates.py  # Config, decoder grid, Gate 0, comparator updates
│   ├── generalist_bank.py        # Whole-bank fit, MT-LoRA, protection, b_i, routing
│   ├── generalist_runner.py      # Reservation, dev grid, single decoder freeze, receipts
│   ├── generalist_panel.py       # One persisted candidate checkpoint, every arm via BF16
│   ├── generalist_entry.py       # GPU entry point (exposure index required)
│   ├── remote_jobs.py            # Container-side bodies of the four Modal modes
│   ├── runner_ast.py             # Stdlib AST check of the runner's resource invariants
│   ├── runner_billing.py         # Shared billing registry lookup
│   └── modal_runner.py           # Modal driver (image, resources, billing reservation)
├── splits/
│   ├── lots_of_loras_490.json    # Verified 490-adapter census (479/11 published + clean split)
│   ├── multi_domain_sources.json # Live-verified 32-family (8x4) + 4 probe source registry
│   └── exposed_eval_index.json   # Items already scored in earlier evaluations (640)
├── tests/
│   ├── test_text_to_lora_muat.py # Deterministic unit tests
│   ├── test_t2l_backend.py       # Sandbox canaries; Sakana QA/math/code via HF+PEFT backend
│   ├── test_t2l_recon_e2e.py     # create_hypermod + recon_trainer.train, all media x losses
│   ├── test_t2l_generalist_e2e.py # Full generalist core on a tiny 2-layer causal LM
│   ├── test_t2l_reproduction.py  # Release pins, head order, labels, runner defaults
│   ├── t2l_tiny.py               # Tiny word-level Llama + forced-reply fixtures
│   └── conftest.py               # Import paths
├── configs/                      # Verbatim upstream YAML configs
├── scripts/                      # Verbatim upstream training & evaluation scripts
├── src/                          # Vendored hyper_llm_modulator + fishfarm
└── tasks/                        # Benchmark + active lol_* task metadata
```

## Exact Paper Reproduction vs. Adapted Experiments

To prevent apples-to-oranges comparisons, every run separates exact upstream reproduction from explicitly labeled adaptations:

1. **Released Checkpoint Reproduction (`--mode eval-published`):**
   - Downloads `SakanaAI/text-to-lora` at the pinned revision `6e571eda2188b216f027263cd28c99c0fdcf2fa3` and refuses `trained_t2l/mistral_7b_t2l/hypermod.pt` unless its SHA-256 is `0d9a0862b1dc203b8edfb996b9c8bb8eefee99ddf37f0f7397f4d01a45868c4f`. The state dict is loaded with `strict=True`.
   - Head order: the checkpoint serializes `heads.*` (and `mean_recon_target`, `AB_offset`) as `v_proj` then `q_proj`, matching `adapter_config.json` under `PYTHONHASHSEED=0`, while `args.yaml` lists the reverse. The vendored `HyperModulator` derives `module_to_int` from a set, so `muat/released_checkpoint.py` binds it from the checkpoint key order and asserts `module_to_int == {"v_proj": 0, "q_proj": 1}`.
   - `--backend vllm` (default, labelled `Exact Upstream Repro`) runs in a dedicated Python 3.11 image with `vllm==0.5.4`, `transformers==4.46.2`, and `peft==0.12.0`, and calls the vendored `eval_hypermod_checkpoint(full_eval=True, use_icl=False)`: full splits (`--eval-limit 0`), every evaluation description, upstream aggregation. `--benchmarks openbookqa` gives a quick full-split check against the README value `75.07`; `--benchmarks all` runs all ten.
   - `--backend hf_peft` (labelled `HF/PEFT Port`, or `HF/PEFT Port (Subsample)` with `--eval-limit N > 0`) keeps Sakana's sample builders, templates, few-shot blocks, and graders, and rebinds generation to `muat/hf_fishfarm_backend.py` (greedy, `max_tokens=512`, `max_model_len=4096`).
   - LoRA scale: released adapters use `r=8, lora_alpha=16, use_rslora=True`. PEFT scales `B @ A` by `16 / sqrt(8) = 5.657`; `vllm==0.5.4` ignores `use_rslora` and scales by `16 / 8 = 2.0`, a `2.828x` difference. The official path keeps the adapter config intact, so it reproduces the published numbers; the HF/PEFT port applies `use_rslora=True` adapters at `16 / 8` to match. Lots-of-LoRAs adapters (`r=16`) have `use_rslora=False`, so reconstruction runs are unaffected.
   - Reference scores in `muat/recon_report.py` keep the authors' retrained GitHub README release (`UPSTREAM_README.md`, lines 166 to 190: `67.02 / 67.05` AVG) apart from paper SFT Table 2 and Reconstruction Table 6 (`arXiv:2506.06105`).
2. **Adapted `Lots-of-LoRAs` Reconstruction Medium-Swap & Loss Ablation (`--mode train-recon`):**
   - Trains the vendored `HyperModulator` (`factorized=True, pred_z_score=True`, fixed `1024`-D `TaskEncoder` input width with zero-trainable-parameter frozen projections) on public `Lots-of-LoRAs` `Mistral-7B-Instruct-v0.2` adapters (`r=16, lora_alpha=32, [k_proj, q_proj, v_proj]`, no silent `k_proj` drop).
   - Compares matched conditioning media (`gte`, `passive_backbone`, `muat_probes`, `shuffled`, `constant`, `origin`) using one identical pre-clipped conditioning text span across media, plus reconstruction loss ablations (`factor_l1`, `effective_update_identity`, `effective_update_fit_cov`).
   - Splits: Sakana's published `479/11` split shares families between train and dev (`mmmlu`, `mnli`, `qasc`) and is labelled `replication_only`. The default `clean_family_disjoint` split (`402` train / `28` dev / `41` held out across `145 / 18 / 18` families, zero train/dev family overlap) is the primary transfer gate for `muat_probes`; every negative control is kept.
   - Dev gate per medium, before any held-out panel: (a) full-bijection source-group permutation test (all of `S_G`, fixed points included) with `p < 0.01`, (b) matched-vs-swapped effect `mean_diag - mean_offdiag >= 0.02`, (c) decoded outputs not collapsed (`1 - mean off-diagonal cos(dW_hat_i, dW_hat_j) >= 0.02`), and (d) mean normalized action error strictly below both the no-op update and the train-mean update.
   - Prespecified opening rule: `--eval-benchmarks` needs `--medium all`. Held-out benchmarks open only if `muat_probes` passes its dev gate; otherwise training and dev receipts are persisted with `benchmark_status = "skipped_active_medium_failed_dev_gate"`. When it passes, the entire roster is scored, controls whose own gates failed and the adapter-disabled `origin` included.
3. **Adapted `Qwen2.5-1.5B-Instruct` Multi-Domain Generalist (`--mode train-generalist`):**
   - Uses `splits/multi_domain_sources.json`: `32` disjoint source families (`8` packs x `4` pillars: `coding`, `science_math`, `general_knowledge`, `knowledge_work_if`) plus `4` disjoint probe sources.
   - Before any `dev` work the test panel is reserved: quarantined items are dropped, gold targets and hidden test assertions are sealed in a label custodian that raises until the dev freeze receipt exists, and the reservation is checked disjoint from every fit, dev, and probe prompt. The committed `splits/exposed_eval_index.json` is required; LiveCodeBench questions it lists are skipped before sampling, and every opened panel is appended to a ledger on the volume.
   - One training family bank: every roster member of every pack (4 single-pillar specialists, 2 pairs, 1 skewed mixture), with Gate 0 covariance-protected operators reported per member. Each member's MUAT probe response vector `b_i` (per probe prompt: mean `KL(member || base)` and entropy shift) is measured, and a ridge decoder maps behavior to weight space over the whole bank. The target `b*` copies each pillar's probe coordinates from the best single-pillar specialist on `dev`. `dev` selects only among decoder settings (ridge, scale, optional answer-only KL refinement of the code on `D_fit`) using the equal-pillar macro; ONE setting is frozen.
   - `(W0.float() + dW*.float()).to(bfloat16)` is written once to `runs/<run_id>/generalist/generalist_checkpoint/`, reloaded from disk, and used for every test item. Every comparator and control is materialized through the same FP32 add, one BF16 cast, disk write, and reload: `origin`, every single-pillar specialist in the bank, `static_hull_sum` (the decoder's own combination weights projected into the hull), dev-tuned Task Arithmetic / TIES / DARE-TIES / KnOTS over the same roster, `MT-LoRA` trained on the union of every roster schedule (exposure parity `<= 2%`), and the shuffled-probe and constant-probe decoder controls.
   - Confirmatory scores come from verified scorers only: sandboxed execution for code, exact rational match for numeric answers (`#### x`, `\boxed{x}`), normalized exact match for short answers, and deterministic checks for declared instruction constraints. ROUGE-L is reported as a diagnostic. The IUT passes only if, for every required comparator, the larger of the cluster sign-flip p-value (exact up to 20 informative clusters, otherwise `>= 20,000` draws) and the exact binomial discordance p-value is below `0.01`; paired cluster bootstrap CIs (95% and 99%) are reported.

## Comparison Table Schema

Column 1 is the `r=8, [q_proj, v_proj]` SFT reference, column 2 the official released-checkpoint reproduction (filled from `--official-repro-receipt`, a path under `/vol` to an `eval_published_summary.json`, and labelled with how it was produced), and the remaining columns are the adapted `r=16` Lots-of-LoRAs roster. Empty cells print `n/a`.

| Benchmark | Paper / README Reference (r=8 SFT / T2L) | Official Released Checkpoint Repro | Adapted T2L-Recon (GTE, A) | FLOP-Matched Passive Backbone (C) | MUAT Behavioral Probes (B) | Task-Shuffled Null | Constant Null | Adapter-Disabled Origin |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OQA | 75.07 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| **AVG** | **67.02** | n/a | n/a | n/a | n/a | n/a | n/a | n/a |

## Usage

```bash
# Inspect every changed line of upstream code
cat experiments/text_to_lora/muat.patch

# CPU preflight on Modal: ruff (E9,F,I,B,UP,SIM), full pytest with
# -W error::RuntimeWarning and MUAT_REQUIRE_FULL_STACK=1, runner AST check
modal run experiments/text_to_lora/muat/modal_runner.py --mode preflight

# Official released-checkpoint reproduction (vllm==0.5.4, full splits)
modal run experiments/text_to_lora/muat/modal_runner.py \
  --mode eval-published --run-id released_oqa --approve-7b --benchmarks openbookqa
modal run experiments/text_to_lora/muat/modal_runner.py \
  --mode eval-published --run-id released_mistral7b --approve-7b --benchmarks all

# HF/PEFT port of the same evaluation (labelled as a port)
modal run experiments/text_to_lora/muat/modal_runner.py \
  --mode eval-published --run-id released_port --approve-7b --backend hf_peft

# Train adapted 479-adapter reconstruction runs (baseline vs MUAT probes vs fit-cov loss)
modal run experiments/text_to_lora/muat/modal_runner.py \
  --mode train-recon --medium gte --loss factor_l1 \
  --regime descriptions_only --split-mode published --run-id recon_gte --approve-7b

modal run experiments/text_to_lora/muat/modal_runner.py \
  --mode train-recon --medium muat_probes --loss effective_update_fit_cov \
  --regime descriptions_only --split-mode clean_family_disjoint \
  --run-id recon_muat_fitcov --approve-7b

# Whole matched roster; benchmarks open only if muat_probes passes dev
modal run experiments/text_to_lora/muat/modal_runner.py \
  --mode train-recon --medium all --loss factor_l1 \
  --split-mode clean_family_disjoint --run-id recon_roster --eval-benchmarks \
  --official-repro-receipt runs/released_mistral7b/eval_published/eval_published_summary.json \
  --approve-7b

# Adapted Qwen2.5-1.5B multi-domain generalist
modal run experiments/text_to_lora/muat/modal_runner.py \
  --mode train-generalist --run-id qwen1p5b_generalist --n-packs 8 --lcb-items 40
```

Every launch first reserves its worst-case cost against the shared billing
registry under `DEFAULT_STUDY_ID`; when a registry exists and the reservation
fails, nothing is launched. Outputs go to the `muat-text-to-lora-runs` volume
under `runs/<run_id>/`; adapters, embeddings, and streamed rows are cached
under `cache/`.

### Completing the opened Qwen reservation

The original job `ap-9ygI2PPdWYBHFFid3ScHl5` disconnected at `02:54:03Z`
during in-memory generation. Zero confirmatory scores were persisted,
returned or observed. **Diagnostic Gate 0 failed.** Resume regenerates all
42 arms on the same opened panel and preserves that disclosure in both
result files. The candidate comes directly from its verified checkpoint.
Comparator parity covers the original schedules and recorded ledgers.
The original comparator checkpoint bytes were unavailable.

For an independent CPU check, mount the runs volume read-only at `/vol`.
Use the experiment environment with writable scratch for the Hugging Face
cache. The family rows must already exist on the volume. Probes, benchmark
quarantine texts and LiveCodeBench may require network access.

```python
from muat.generalist_replay import verify_generalist_resume_rehydration

print(verify_generalist_resume_rehydration())
```

The check verifies all four artifact digests, all 788 ordered IDs and stems,
the full reservation report and the 434 verified items. The original receipt
records aggregate scorer counts. Per-item bindings are re-derived from the
cached rows and pinned scorer rules. The witness includes their digest.

Use an unused output ID. The worker saves raw generations under
`runs/<run_id>/generalist/arm_generations/` before grading the complete roster.

```bash
modal run --detach experiments/text_to_lora/muat/modal_runner.py \
  --mode resume-generalist --source-run-id qwen15b_generalist_10b67a8f \
  --run-id qwen15b_generalist_completion
```
