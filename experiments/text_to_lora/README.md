# Text-to-LoRA experiments

The released Text-to-LoRA checkpoint improved OpenBookQA accuracy by **20.00
percentage points** over the base model. In a separate reconstruction trial,
**all five conditioning media failed** the transfer gate on unseen task
families. The static generalist experiment yielded **development scores only**.

This directory vendors [SakanaAI/text-to-lora](https://github.com/SakanaAI/text-to-lora/tree/8ba77493eb8c732bac41c22ca76117dcacfcf2a4)
at `8ba77493eb8c732bac41c22ca76117dcacfcf2a4` with its [Apache-2.0 license](LICENSE).
[Upstream provenance](UPSTREAM_ORIGIN.md) records the retained files and
[patch](muat.patch). The [changelog](CHANGELOG.md) summarizes the runs.

## Empirical Results

### Official Text-to-LoRA checkpoint on OpenBookQA

`eval-published` at `10b67a8f3772c19f8c02cb2260459819cf05ab4a` scored all
500 OpenBookQA items. The primary score averages three evaluation descriptions.
Only this benchmark ran, so the ten-task `AVG` is suppressed.

| Mistral-7B-Instruct-v0.2 condition | Accuracy |
|---|---:|
| Base, adapter disabled | 54.40% |
| Released Text-to-LoRA, `eval_descs` | **74.40%** |
| Released Text-to-LoRA, `other_train_descs` | 72.60% |
| Released Text-to-LoRA, `random_descs` | 71.00% |

The [upstream README](https://github.com/SakanaAI/text-to-lora/blob/8ba77493eb8c732bac41c22ca76117dcacfcf2a4/README.md#L166-L191) reports
75.07% for the released model. Our primary result was 0.67 percentage points
lower. The upstream authors report variation across vLLM runs at a fixed seed.

**Checkpoint and runtime.** The loader checked the SHA-256 of
`trained_t2l/mistral_7b_t2l/hypermod.pt` at Hugging Face revision
`6e571eda2188b216f027263cd28c99c0fdcf2fa3` against
`0d9a0862b1dc203b8edfb996b9c8bb8eefee99ddf37f0f7397f4d01a45868c4f`
and loaded the state dict strictly. The text encoder was
`Alibaba-NLP/gte-large-en-v1.5@104333d6af6f97649377c2afbde10a7704870c7b`.
Hugging Face backbone construction used SDPA with `transformers==4.46.2`.
Scoring used the unmodified `vllm==0.5.4` path with `full_eval=True` and
`use_icl=False`.

Two implementation details affect reproduction.

- **Head ordering.** The upstream loader derives module indices from a set,
  so hash order can swap the heads. The release serializes `heads.*` as
  `[v_proj, q_proj]`, while `AB_offset.*` and `args.yaml` use
  `[q_proj, v_proj]`. The [loader](muat/released_checkpoint.py) binds
  `module_to_int` from `heads.*` to `{"v_proj": 0, "q_proj": 1}`. Auxiliary
  tensors are keyed by module name.
- **Adapter scale.** The release specifies `r=8`, `alpha=16`, `use_rslora=True`.
  vLLM 0.5.4 ignores that flag and applies `alpha / r = 16 / 8 = 2.0`.
  Modern PEFT honors it and applies `alpha / sqrt(r) = 16 / sqrt(8) ≈ 5.657`.
  The separate HF/PEFT port emulates the vLLM scale.

### Adapted Lots-of-LoRAs reconstruction on unseen families

**All five media failed the dev gate (5/5), including `gte`.** The runner
exported adapters from benchmark descriptions before gating. The opening rule
required `muat_probes` to pass. **Zero downstream benchmark items were opened
or scored** (`benchmarks_opened: false`). The OpenBookQA evaluation above ran
independently with the released checkpoint.

`train-recon` at `10b67a8f3772c19f8c02cb2260459819cf05ab4a` used public
Lots-of-LoRAs adapters (`r=16`, `alpha=32`, `[q_proj, k_proj, v_proj]`).
Sakana's 479/11 split shares three Super-NaturalInstructions (SNI) families
between training and validation (`mmmlu`, `mnli`, `qasc`). The
[family-disjoint split](splits/lots_of_loras_490.json) excluded 19 of the
490 tasks and allocated 402 training tasks across 145 families, 28 dev tasks
across 18 unseen families and 41 held-out tasks across 18 families. Train/dev
family overlap was zero.

The trial varied the conditioning input while holding the reconstruction
objective fixed. It compared GTE embeddings, passive backbone states and
active probe contrasts against task-shuffled and constant embeddings.
Each medium used 151,786,528 trainable parameters, 16 descriptions per task,
seed 42 and 200 epochs of `factor_l1`. The FLOP audit matched the active
`muat_probes` and `passive_backbone` schedules at 55,280 backbone passes and
2,581,228 tokens each. The table reports dev means across 28 tasks.

| Medium | `mean_diag` | `mean_offdiag` | Task margin | 18-group $p$ | Diversity | Action error (`pred`) | Teacher KL |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gte` | 0.0558 | 0.0565 | -0.0007 | 0.5147 | 0.5338 | 1.0104 | 6.7356 |
| `passive_backbone` | 0.0547 | 0.0510 | 0.0037 | 0.4993 | 0.5681 | 1.0014 | 7.0694 |
| `muat_probes` | 0.0477 | 0.0559 | -0.0082 | 0.5897 | 0.5318 | 1.0080 | 7.0268 |
| `shuffled` | 0.0438 | 0.0522 | -0.0084 | 0.7356 | 0.5911 | 1.0124 | 6.9856 |
| `constant` | 0.0845 | 0.0845 | 0.0000 | 0.4618 | 0.0000 | 0.9935 | 6.6090 |

For $M_{ij}=\cos(\widehat{\Delta W}_i,\Delta W_j)$, the specificity margin
averages each task's matched cosine minus its mean mismatched cosine.
It equals the diagonal mean $\bar{M}_{ii}$ minus the off-diagonal mean
before rounding. The one-sided permutation test samples 2,000 bijections of
18 source families, allowing fixed points. It averages target columns within
each assigned family and sums over source tasks. This weights multi-task
families differently from the task margin. Diversity is one minus the mean
pairwise cosine between distinct tasks' predicted updates.

The [gate](muat/eval.py) required a diagonal mean above 0.05, an off-diagonal
mean below 0.95, a margin of at least 0.02, $p < 0.01$, diversity of at least
0.02 and lower normalized action error than both references. No medium met
the margin or significance threshold.

Normalized action error is the squared Frobenius error divided by the squared
target-update norm. The zero update (`origin`) scored **1.0000** and the
arithmetic mean of training updates (`train_mean`) scored **1.0093**.
The L1-trained `constant` network learned one shared prediction (error
**0.9935**, zero diversity). It is a separate control from `train_mean`.
Answer-only teacher KL fell from **10.9500** for `origin` to **6.6090–7.0694**
across media. Even the constant control achieved that reduction, so lower KL
alone does not establish task-specific transfer.

The factorization is non-identifiable under $GL(r)$ because
$(BR)(R^{-1}A)=BA$ for any invertible $R$. This could contribute to the
failure, but `factor_l1` alone cannot isolate its effect. Sakana also tested
full $\Delta W=BA$ reconstruction and found no zero-shot advantage over
factor regression in [Appendix K of arXiv:2506.06105, §A11](https://arxiv.org/html/2506.06105v2#A11).
[Figure 3](https://arxiv.org/pdf/2506.06105#page=5) measures compression on
training tasks. The zero-shot gains in [Table 2](https://arxiv.org/pdf/2506.06105#page=6)
used end-to-end supervised fine-tuning (SFT).

The SHA-256 of `dev_gate_receipts.json` is
`d7aca0728a3cd238eee7193ad5e485de03e514a26861b8eb71fda867b55b10d8`.
`train_recon_summary.json` records the same digest and no benchmark scores.

### Static Qwen2.5-1.5B-Instruct generalist

**Development-only diagnostic.** Gate 0 failed (`gate0.passed = false`).
`train-generalist` ran at `10b67a8f3772c19f8c02cb2260459819cf05ab4a`.
The experiment used 56 bank members across eight packs of four source
families, plus four independent probe sources. Gate 0 required every member
to retain at least 90% of its original answer-NLL gain after covariance
protection. Only 55 of 56 passed. All members remained in the bank.

A ridge decoder mapped specialists' probe responses to a single combination
of weight updates. The target used the probe coordinates of the best dev
specialist for each pillar. The runner selected one of six decoder settings
on dev and froze the resulting weights after an FP32 addition and BF16 cast.

Each score averages $\exp(-\mathrm{NLL})$ over dev examples within each pillar,
then weights the four pillars equally. NLL is mean answer-token negative log
likelihood. Higher is better. Selection used only dev scores.
The decoder comparison holds ridge at 0.1 and scale at 1.0, the settings
selected on dev. Probe controls use the same refinement budget. The two
merge methods shown use the dev-selected density 0.5 and multiplier 1.0.

| Method | KL refinement steps on `fit` | Dev macro |
|---|---:|---:|
| `origin` | — | 0.3952 |
| `behavioral_decoder` | 0 | 0.4202 |
| `static_hull_sum` | — | 0.4323 |
| `shuffled_probes` | 40 | 0.4386 |
| `behavioral_decoder` (frozen) | 40 | 0.4493 |
| `constant_probes` | 40 | 0.4572 |
| `dare_ties` | — | 0.4869 |
| `knots` | — | 0.4982 |
| `mt_lora` | — | **0.5590** |

After 40 steps of post-decode KL refinement on `fit` data, constant probes
outscored the behavioral decoder (0.4572 vs 0.4493). Refinement appears to
have overridden the initial probe code. The gain over the unrefined decoder
cannot be attributed to task-specific probe information. A cleaner test
would decode directly into weight space without refinement.

**Panel exposure and interruption.** Selection finished with the panel sealed.
The initial worker then unsealed 788 confirmatory items, including 434 with
verified scorers (87 coding, 96 general knowledge, 93 knowledge work and
instruction following, 158 science and math). A client disconnect interrupted
generation before any confirmatory scores were persisted or returned.
The panel counts as opened.

The resume check at `213b5f661675d9dd8ba357e8bd0113e1d96ce0bb` verified the
four pinned artifacts below, all 788/788 ordered item IDs and stems, and the
comparator training ledgers. The original specialist factors were unavailable.
Retraining the GPU LoRA factors failed the frozen candidate's exact BF16
tensor check on the first edited matrix (`warn_only=True` deterministic mode;
mismatch magnitude and cause unmeasured).
The resume stopped before generation, with **zero arms generated or scored**
on that attempt. We make **no confirmatory claims**. Future runs should save
and hash every specialist's factors before unsealing the panel.

| Artifact or replay record | SHA-256 |
|---|---|
| `generalist_dev_receipts.json` | `8cdf3d6e8944d6a9161893f0d95fc3aa4f1255fc828f2a6d877d25882a4f2ea4` |
| Opened-item ledger | `5ac58a14f02db7b7bda53c8fd82ca10e6c5c8acb01939036dc6801abdef41f33` |
| Frozen `model_bf16.pt` | `065d2a38a92108db5eb68812428b38c1f1fc9b9ea020568224d9e6663a3f0029` |
| Frozen `config.json` | `7cbf73d06ebae82aa66c46be28cf66749261ccbf38c90e87c8108d989803d94d` |
| Derived `replayed_item_bindings_sha256` | `c70639b5cde5ce757f9b3c548f3887f7dec9d4ae13eb138c32d874a919cadb8f` |

## Usage

Run the commands below from the repository root with an authenticated Modal
CLI. GPU jobs expect a Modal secret named `zeno-hf-token` with Hugging Face
access to the requested models. The runner builds its own
[environments](muat/runner_images.py). Outputs go to `runs/<run_id>/` on the
`muat-text-to-lora-runs` volume. The `cache/` directory holds adapters,
embeddings and streamed rows. When using a shared registry, set `--study-id`
or `MUAT_STUDY_ID` if your registered study differs from `text_to_lora`.

- `eval-published` defaults to Python 3.11, `vllm==0.5.4`,
  `transformers==4.46.2` and `peft==0.15.2`. Use `--eval-limit 0` for full
  splits. The `hf_peft` port retains the upstream prompts and graders and
  supports subsampling with `--eval-limit N`.
- `train-recon` uses the vendored `HyperModulator` and `recon_trainer`
  with fixed 1024-dimensional inputs. Frozen projections add no trainable
  parameters. The available losses are `factor_l1`, `effective_update_identity`
  and `effective_update_fit_cov`. The published split is for replication only.
  `--eval-benchmarks` requires `--medium all`. If the gate opens, the runner
  scores every medium and the adapter-disabled base. The optional
  `--official-repro-receipt` is a volume-relative path for the released
  checkpoint column in the [comparison report](muat/recon_report.py).
- `train-sft` compares six conditioning media using the vendored answer-only
  SFT loss. Each run trains all six hypernetworks on the same task draws.
  The default is 2,500 optimizer steps per medium, eight tasks per step and
  one example per task. The frozen Mistral backbone uses rank-8 q/v adapters
  with alpha 16. `--n-descs` defaults to one training description in this mode.
  Dev always uses each task’s first description.
- `train-generalist` uses the [source registry](splits/multi_domain_sources.json)
  and [prior exposure index](splits/exposed_eval_index.json). It reserves
  prompts disjoint from fit, dev and probes, seals labels during selection
  and records openings in a ledger. A new training run can open its panel
  after freezing one candidate even when diagnostic Gate 0 fails.

```bash
# Inspect every changed line of upstream code
cat experiments/text_to_lora/muat.patch

# CPU preflight runs Ruff (E9,F,I,B,UP,SIM), full pytest with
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

# Published split with factor L1 and family-disjoint split with fit covariance
modal run experiments/text_to_lora/muat/modal_runner.py \
  --mode train-recon --medium gte --loss factor_l1 \
  --regime descriptions_only --split-mode published --run-id recon_gte --approve-7b

modal run experiments/text_to_lora/muat/modal_runner.py \
  --mode train-recon --medium muat_probes --loss effective_update_fit_cov \
  --regime descriptions_only --split-mode clean_family_disjoint \
  --run-id recon_muat_fitcov --approve-7b

# Matched roster with the prespecified benchmark gate
modal run experiments/text_to_lora/muat/modal_runner.py \
  --mode train-recon --medium all --loss factor_l1 \
  --split-mode clean_family_disjoint --run-id recon_roster --eval-benchmarks \
  --official-repro-receipt runs/released_mistral7b/eval_published/eval_published_summary.json \
  --approve-7b

# Functional SFT on unseen families
modal run experiments/text_to_lora/muat/modal_runner.py \
  --mode train-sft --run-id functional_sft --approve-7b \
  --sft-steps 2500 --stop-before-benchmarks

# Adapted Qwen2.5-1.5B multi-domain generalist
modal run experiments/text_to_lora/muat/modal_runner.py \
  --mode train-generalist --run-id qwen1p5b_generalist --n-packs 8 --lcb-items 40
```

### Checking the opened Qwen panel

Replay requires the original artifacts and cached family rows. These are
external to this repository. For the CPU check, mount the volume read-only at
`/vol`, use writable scratch for the Hugging Face cache and run the following
from `experiments/text_to_lora/` in the experiment environment. Probe data,
benchmark quarantine texts and LiveCodeBench may require network access.

```python
from muat.generalist_replay import verify_generalist_resume_rehydration

print(verify_generalist_resume_rehydration())
```

The check reconstructs per-item bindings from cached rows and pinned scoring
rules. The original receipt contains aggregate scorer counts. The command
below attempts the subsequent GPU replay with a fresh output ID. It stops
on any frozen tensor mismatch. The recorded attempt failed that check.
If verification succeeds, raw generations go to
`runs/<run_id>/generalist/arm_generations/` before grading.

```bash
modal run --detach experiments/text_to_lora/muat/modal_runner.py \
  --mode resume-generalist --source-run-id qwen15b_generalist_10b67a8f \
  --run-id qwen15b_generalist_completion
```

## Functional SFT protocol (0.2.0)

The clean split contains 402 training tasks from 145 families and 28 dev
tasks from 18 unseen families. The loader reuses dataset revisions in the
source registry and resolves missing dataset commits on first use. It saves
the resulting lock in the volume cache and each run’s `dataset_revisions.json`.
Each task contributes up to 128 distinct training examples or four validation
examples from the first 256 distinct usable rows. `--regime support_examples`
reserves one additional example per task. The split excludes normalized
problem stems and 13-grams shared across support, training and evaluation.
Chat sequences retain up to 512 tokens, reserving space for the response.

`muat_probes_concat` concatenates four normalized final-layer contrasts.
`muat_probes` averages the same four vectors. `passive_backbone_concat` uses
the same sequence lengths and forward counts. All three projections fit
training tasks only. The remaining inputs are GTE, a fixed derangement
within each split and the training mean. The base model runs without adapters.

The [gate](muat/sft_gate.py) averages the 28 × 28 answer NLL matrix over
both family axes. Matched NLL must beat the base, constant and shuffled
controls. The specificity margin must be positive with one-sided p < 0.05
over 10,000 full family permutations. Every effective update norm must exceed
1e-6 and mean pairwise cosine must be below 0.995. Nonfinite losses or
unequal trainable counts invalidate the run.

The runner saves `hypermods/<medium>/hypermod.pt`, frozen projectors,
`sft_dev_gate_receipts.json` and `train_sft_summary.json` under
`runs/<run_id>/sft/`. To request full vLLM scoring, replace
`--stop-before-benchmarks` with `--eval-benchmarks` and supply
`--official-repro-receipt` as a volume-relative path to an exact upstream
evaluation summary. The selected `--gate-medium` defaults to
`muat_probes_concat` and must pass before benchmark scoring begins.

### Continue an interrupted functional SFT run

Use `resume-sft` when the four experimental hypernetworks and three projectors
are complete and neither synthetic control has a checkpoint. Supply a fresh
output ID. The source directory stays read-only. The runner compares dataset
revisions, refits each projector and checks that every tensor differs by at
most 1e-6 before using the saved projection. A missing artifact, invalid
tensor, head-order mismatch or nonfinite score invalidates the run.

```bash
modal run experiments/text_to_lora/muat/modal_runner.py \
  --mode resume-sft --source-run-id t2l_sft_clean_b7de1c44 \
  --run-id t2l_sft_continued --approve-7b --stop-before-benchmarks
```

The runner scores the base and four restored media once, then commits
`sft_resumed_prebranch_dev.json` with the task and family losses, diversity
statistics and checkpoint digests. Only `muat_probes_concat` can authorize
evaluation. It must beat the base on matched NLL and clear the margin,
permutation and diversity thresholds above. A tie fails. If any check fails,
the summary records `early_dev_stop_necessary_condition_failed` and lists
both controls as unevaluated.

Otherwise, the runner trains `shuffled` and `constant` from scratch for
2,500 steps each with seed 42 and reuses the five saved score matrices in
the full gate. To allow OpenBookQA after a pass, replace
`--stop-before-benchmarks` with `--eval-benchmarks --benchmarks openbookqa`
and supply the exact upstream receipt described above. All new artifacts
go under `runs/<run_id>/sft/` on the volume.
