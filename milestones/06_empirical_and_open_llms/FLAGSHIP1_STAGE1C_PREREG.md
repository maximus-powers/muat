# Flagship 1 Stage-1C Preregistration: T2L Representation Swap and Generalist

Study id `flagship1_stage1c_t2l_generalist`. Schema `muat_flagship1_stage1c_v1`.
Locked on 2026-12-12, before any Stage-1C GPU dispatch.

## 0. Status and honest scope

- This commit adds four files and modifies none. It spent $0.00 on Modal.
- The library, its 62 unit tests and the driver were authored and checked
  only with the Python 3 standard library (`py_compile`, AST lint for line
  length 88, unused imports, import order, bare `except`, `zip(strict=)` and
  similar rules, and a torch-mocked run of the pure-stdlib tests). Torch,
  PEFT, Ruff and pytest have not been run on these files yet. The
  `cpu-preflight` mode is the first real execution.
- The three GPU modes are statically checked only (AST gate, gating flags,
  billing plan). No GPU path has run. Expect first-run defects in the GPU
  pipelines and treat the first dispatch of each mode as an engineering run
  whose results are reported but not interpreted until the pipeline
  completes cleanly.
- Experiment 2 cannot start without an operator-supplied roster
  (`--exp2-roster-json`, schema `muat_stage1c_exp2_roster_v1`). The driver
  fails closed with `EXP2_ROSTER_REQUIRED` otherwise. Section 8 gives a
  candidate roster whose dataset ids, fields, splits and licenses are
  unverified.

## 1. Files

| Path | Role |
| --- | --- |
| `model_zoo/muat_lib/flagship1_stage1c_t2l_generalist.py` | Library: constants, split hygiene, statistics, T2L HyperModulator, gates, Exp 2 operators, merges, LiveCodeBench, smokes |
| `model_zoo/muat_lib/tests/test_flagship1_stage1c_t2l_generalist.py` | 62 unit tests (pure stdlib, torch and PEFT) |
| `milestones/scripts/modal_flagship1_stage1c.py` | Modal driver: CPU preflight, isolated judge, three gated GPU modes |
| `milestones/06_empirical_and_open_llms/FLAGSHIP1_STAGE1C_PREREG.md` | This document |

## 2. Experiment 1: T2L representation swap

Question: holding the Text-to-LoRA (T2L, arXiv:2506.06105) HyperModulator,
its training budget and its LoRA targets fixed, does the condition medium
change what the hypernetwork can reconstruct for tasks it never saw?

### 2.1 Parent, recipe and bank

- Parent `Qwen/Qwen2.5-1.5B-Instruct`, BF16, 1 x L4.
- Same-recipe bank: one LoRA per task, r = 8, alpha = 16, `q_proj` and
  `v_proj`, no dropout, no rsLoRA, 120 steps, batch 8, learning rate 5e-4,
  response-only loss, maximum length 384, per-task seed `20261212 + i`.
- Tasks: the first 72 Super-NaturalInstructions tasks
  (`Muennighoff/natural-instructions`, `train` split, revision resolved to a
  40-hex SHA at run time and recorded) that have at least 96 examples. The
  census fails closed (`EXP1_SNI_CENSUS_SHORTFALL`) if 3,000,000 rows do not
  yield 72 complete tasks.
- Per task, examples 0 to 3 are functional dev prompts, examples 4 to 11 are
  the 1A_supp support prompts, and examples 12 onward train the LoRA.

### 2.2 Evaluation buckets

1. `seen_tasks_unseen_descriptions`. Super-NaturalInstructions has one
   definition per task, so this bucket is empty in this bank. It is reported
   as empty rather than populated with generated paraphrases.
2. `task_disjoint_val` (8 tasks). These are hash-ordered tasks outside every
   held-out source group, and they select the winning medium.
3. `source_group_disjoint_heldout` (at least 12 tasks). Source group is the
   first token after `taskNNN_`. Held-out groups are drawn in hash order and
   closed under the predeclared derivative links in the driver
   (`SNI_DERIVATIVE_LINKS`). Any normalized-hash or hashed 13-gram overlap
   between held-out texts and training texts fails closed.
4. `sealed_downstream_benchmarks`: ARC-Challenge and GSM8K, 100 test items
   each. They open once, after freeze, and only for gate-unlocked arms and
   N0, and only with `--score-sealed-downstream`. No automatic full
   evaluation exists (`assert_no_automatic_full_eval`).

### 2.3 Arms

| Arm | Condition medium | Raw width before the frozen projection |
| --- | --- | --- |
| A `A_gte_text` | `Alibaba-NLP/gte-large-en-v1.5` CLS embedding, L2-normalized | 1024 (identity) |
| C `C_passive_parent` | Mean-pooled parent hidden states at the tapped layers, executed on arm B's exact forward schedule (FLOP-matched) | 4 x 1536 per probe |
| B `B_muat_active_probe` | Active probe contrast `h(s + q_m) - h(s_0 + q_m)` over 8 probe suffixes x 4 positions at the tapped layers, plus log-prob and entropy shifts, against a length-matched neutral baseline | 8 x 4 x (4 x 1536 + 2) |
| N1 `N1_task_shuffled` | Arm A codes under a Sattolo derangement (no fixed points) | 1024 |
| N2 `N2_constant_mean_code` | Training-mean arm A code for every task | 1024 |
| N0 `N0_origin_noop` | Zero adapter (exact parent) | none |

Tapped layers are `round(f * L)` for f in {0.25, 0.5, 0.75, 1.0}. For Qwen
with L = 28 these are 7, 14, 21 and 28.

### 2.4 Pinned HyperModulator

- `factorized=True`, `pred_z_score=True`, `task_emb_size = 1024`
  (`PINNED_TASK_EMB_DIM`), `encoded_task_emb_size = 64`, `latent_size = 256`.
  The TaskEncoder is Linear then LayerNorm.
- Every medium enters through a frozen, train-only projection to 1024-D:
  - identity at width 1024;
  - train PCA plus a seeded orthonormal completion when wider;
  - a seeded isometric embedding when narrower.
  Projections are stored as fp32 buffers, so they add no trainable
  parameters.
- Trainable parameter counts are verified bit-identical across arms. Output
  module sets are verified identical.
- Training uses 2000 steps, AdamW at 1e-3, weight decay 1e-2, batch 32,
  gradient clip 1.0, seed 20261212 and the same initialization for every arm.
  It runs inside `EvalSplitAccessGuard`.
- Z-score statistics are fit on training tasks only. Their fit digest is
  recorded.

### 2.5 Strata

| Stratum | Access regime |
| --- | --- |
| 1A | Descriptions only: zero target adapter and zero test prompt |
| 1A_supp | Description plus 8 support prompts disjoint from the dev prompts (fingerprint-checked) |
| 1B | Adapter in hand, reconstruction or compression. Never called zero-shot. Four encoders (black-box log-prob shift, internal hidden and logit shift, white-box factor probe, effective dW sketch) go through `AdapterCodeBottleneck` with an identical 1024 x fp32 budget. Raw adapter tensors cannot reach the decoder. |
| 1C_loss | The medium that wins on `task_disjoint_val`, retrained under `raw_zscore_factor_l1`, `effective_ba_mse_identity` and `effective_ba_mse_fit_cov` with identical seed and budget |

### 2.6 Mandatory anti-collapse gate

The gate runs on M_ij, the cosine between predicted adapter i and true
adapter j, using the exact low-rank inner product (identity metric, plus the
train-only input-covariance metric where available). An arm unlocks
benchmark scoring only if all six checks pass:

1. Own-vs-deranged target: mean(M_ii - M_i,pi(i)) > 0 with an exact
   one-sided sign-flip permutation p < 0.01 (exact for N <= 20, otherwise
   100,000 Monte Carlo flips).
2. Own-vs-shuffled condition: mean(M_ii - M_pi(i),i) > 0 with p < 0.01.
3. Mean normalized action error < 1 (better than the no-op).
4. Mean normalized action error < the training-mean adapter's error.
5. Functional teacher recovery: KL recovery toward parent + true adapter on
   the task's 4 dev prompts must be > 0. Accuracy recovery is reported. If
   recovery is not evaluated, the check fails.
6. No constant collapse: it is not the case that the output-output
   off-diagonal mean cosine is > 0.95 while |mean M_ii| < 0.05.

PEFT parity: the winning medium's first held-out prediction is exported as
a PEFT LoRA directory, reloaded with `peft`, and compared with the merged
forward. A relative max logit difference above 2e-2 fails
(`PEFT_RELOAD_PARITY_FAILED`).

### 2.7 Mistral-7B adapted public trial

- Parent `mistralai/Mistral-7B-Instruct-v0.2` with up to 64 Lots-of-LoRAs
  adapters labeled `adapted_public_lol_trial`.
- The recipe must be r16 and alpha 32 on q, k and v. Every layer must carry
  q, k and v A and B factors; a missing `k_proj` raises
  `SILENT_K_PROJ_DROP`.
- The mode needs both `--confirm-astra-stage1c-lol7b-approved` and
  `--confirm-max-over-2b-gpu-approved`. The library also refuses any parent
  above 2.0B parameters without the second flag.
- There is no sealed downstream scoring in this mode.

## 3. Experiment 2: generalist from a protected dictionary

Question: can a behavior-conditioned decoder over a protected adapter
dictionary produce one static generalist adapter for Qwen2.5-1.5B-Instruct
that beats every predeclared comparator on a fresh, deduplicated panel?

### 3.1 Design

- 8 packs. Each pack takes one disjoint source family per pillar (coding,
  science_math, general_knowledge, knowledge_work_if), so 32 families in
  total. Each pack has 8 states:
  - `single_code`, `single_math`, `single_gk`, `single_if`;
  - `pair_code_math`, `pair_gk_if`;
  - `skewed_4skill` (0.45/0.35/0.10/0.10, rotated by pack);
  - `balanced_4skill_blind` (0.25 each).
- Families are never duplicated. With fewer than 8 families in any pillar
  the design is underpowered, and the bank phase fails closed
  (`EXP2_DESIGN_UNDERPOWERED`).
- Each state adapter is trained on 512 mixture pairs (counts proportional
  to the weights) for 100 steps at batch 8 and learning rate 3e-4, with the
  same recipe as Experiment 1.
- Sibling states point at a parent and add 0 to independent N.
- The blind balanced references are permanently excluded from every basis,
  decoder, standardizer and dev selection. They are used only as held-out
  references.

### 3.2 Locked 8-fold protocol

Fold f uses test pack f, dev pack (f + 1) mod 8 and the 6 remaining packs
for training. `verify_fold_isolation` rejects any basis, decoder,
standardizer or dev-selection set that touches the test pack, the dev pack
(dev selection excepted) or a blind reference.

### 3.3 Behavior coordinates and panels

- Delta-b is the per-pillar mean teacher-forced reference log-prob gain over
  the parent, on P_probe (32 prompt/reference pairs per pillar from the
  roster's `probe_sources`, a non-test split). P_cap is a disjoint second
  half of the same sources and gives the capability targets.
- D_val holds 8 items per sub-benchmark and D_test_1c holds 16. The 10
  sub-benchmarks are LiveCodeBench, HumanEval+, MBPP+, GSM8K, MATH-500,
  TheoremQA, MMLU-Pro, ARC-Challenge, IFEval (fully supported instruction
  ids only) and BBH (date_understanding, navigate, causal_judgement,
  logical_deduction_five_objects).
- Candidates are deduplicated by raw SHA-256, normalized SHA-256 and hashed
  13-grams (8-grams for coding) against four indices: the pinned Stage-1B
  one-way index (`e6a1cb9fb9bd2447edb69dbda442edc76f482ccdcb1f6eb39f4500c34022806d`,
  read-only mount), P_probe plus P_cap, D_fit and D_val. Intra-panel
  duplicates are also dropped.
- A sub-benchmark short of its quota fails closed (`EXP2_PANEL_SHORTFALL`).

### 3.4 Protected operator and Gate 0

- E_prot = (sB) X^T, where (Sigma_d + tau Sigma_prot + lambda I) X = Sigma_d A^T,
  solved in FP64 by Cholesky.
  - Sigma_d is the state's own input second moment over 32 training prompts.
  - Sigma_prot is the mean second moment of the P_probe prompts of the
    state's minority pillars (weight < 0.25), or of all pillars for balanced
    states.
  - lambda = 1e-3 and tau is in {0, 0.1, 1}.
- A norm-matched shrinkage control is computed for every tau > 0.
- Gate 0 is evaluated per fold on training states only:
  - when the raw gain is >= 0.05, retention must be >= 95%;
  - otherwise the filtered gain must be >= raw - 0.02.
- tau* is the largest tau that passes. If none passes, the raw endpoints
  form the dictionary.

### 3.5 Target, decoder and deconfounder

- Utopia is the per-pillar maximum of training Delta-b. It is projected onto
  the convex hull of {0} and the training Delta-b in training-fold-scaled
  coordinates (scale only, so the origin stays fixed), using FISTA plus a
  Frank-Wolfe duality-gap certificate.
- The target is eta * sum_i w_i Delta-b_i. eta in {0.5, 0.75, 1.0} is
  chosen on D_val only: the highest dev composite among etas whose every
  pillar stays within 0.02 of the parent. If no eta passes, the fold reports
  `NO_ETA_PASSES_RETENTION` and is not evaluated on D_test_1c.
- The decoder is a linear-kernel ridge (lambda 1e-2) from Delta-b to
  coefficients over the training dictionary.
- Static-Hull-Sum uses exactly the same eta * w* coefficients statically. It
  is the mandatory deconfounder for the decoder's linearity.
- The candidate is exported once as a static BF16 checkpoint (single
  `model.safetensors`, 0 PEFT hooks) and reloaded with exact logit parity.

### 3.6 Comparators (all on D_test_1c, paired items)

- The parent.
- 4 specialists: per pillar, the training single-skill state with the
  largest Delta-b on that pillar.
- Static-Hull-Sum.
- Task Arithmetic (lambda 0.5), TIES (density 0.2), DARE-TIES (drop 0.9,
  density 0.2) and KnOTS-TIES (joint SVD from QR cores, density 0.2), all
  over the 4 specialists with fixed hyperparameters and no tuning trials.
- Direct multi-task LoRA:
  - data-matched: same prompts, labels, recipe, validation set, one tuning
    trial and token exposure (within 2%, deviations reported);
  - compute-matched: steps raised to the bank's GPU-seconds.
- External challengers `Qwen/Qwen2.5-Coder-1.5B-Instruct`,
  `Qwen/Qwen2.5-Math-1.5B-Instruct` and `Qwen/Qwen3-1.7B`.

### 3.7 Generation and grading

- Greedy decoding. Caps are 512 tokens for GSM8K, MATH-500, TheoremQA and
  LiveCodeBench; 384 for HumanEval, MBPP and IFEval; 192 for MMLU-Pro, ARC
  and BBH.
- `cap_hit_rate` and `answer_extraction_rate` are reported per arm and
  sub-benchmark.
- LiveCodeBench routes by `starter_code`, `fn_name` or metadata `func_name`.
  Function-interface items run a unit-test call harness; stdin items run
  I/O cases. Private tests are decoded with a restricted unpickler that
  admits primitives only.
- Dual-interface canaries: known-good scores 1.0. Wrong answer, timeout,
  syntax error and cross-interface programs score 0.0. Problem text is never
  clipped.
- All code is graded only in the isolated judge (section 5).

### 3.8 Statistics and claim rules

- Equal-ridge capability prediction: pack-held-out ridge with the same
  lambda grid {0.1, 1, 10, 100}, train-only standardization and dev-pack
  selection for every feature family (Delta-b, mixture weights, effective dW
  sketch). Each family is compared with the training-fold mean.
- Recovery is reported separately for within-span single-skill,
  within-span mixture, dev pack, unseen-source (test pack) and blind
  reference states.
- The IUT pools paired items over all 8 folds. Clusters are resampled within
  pillars, then items within clusters (B = 4000). For comparator c,
  p_c = (1 + #{Delta*_c <= 0}) / (B + 1) and LCB_c is the 1% quantile.
- The candidate beats every comparator only if max_c p_c < 0.01 and
  min_c LCB_c > 0.
- A composite > 0.30 claim is CONFIRMED only if both the observed composite
  and its one-sided lower bound exceed 0.30.
- Any fold without a selected eta makes the pooled claim not confirmable.

## 4. Statistics summary

| Quantity | Locked value |
| --- | --- |
| Anti-collapse permutation alpha | 0.01 (one-sided, exact for N <= 20) |
| Collapse diagnostic | off-diagonal cosine > 0.95 with abs(mean M_ii) < 0.05 |
| Gate 0 | retention >= 95% when gain >= 0.05, else tolerance 0.02 |
| Trust-region eta grid | 0.5, 0.75, 1.0 (dev only) |
| IUT alpha / bootstrap draws | 0.01 / 4000 |
| Composite claim threshold | 0.30 (point and lower bound) |
| Seeds | 20261212 (offsets fixed in code) |

## 5. Driver, isolation and gating

- App `muat-flagship1-stage1c-t2l-generalist` and volume
  `muat-flagship1-stage1c` at `/vol`, resolved with
  `Path("/vol").resolve(strict=True)`. Run directories reject symlinks and
  redirection. The Stage-1B volume is mounted read-only only in the shared
  phase.
- Every non-generator Modal function pins `retries=0`. Modal rejects any
  `retries` argument on generator functions and never retries them, so the
  streaming judge omits it. The AST gate enforces both rules.
- CPU and memory limits are hard `(x, x)` tuples. Zero Hub upload calls
  exist in the library or the driver.
- The judge is a disposable CPU container with `gpu=None, block_network=True,
  secrets=[], volumes={}`. At start it asserts that no secret environment
  variables, `/vol` or the Stage-1B mount are present, and that outbound
  connections fail.
- Payloads travel as inline LZMA (at most 1.4 MB) or as Queue LZMA in 64 KiB
  chunks, both SHA-256 verified. Results stream back through `remote_gen` in
  64 KiB slices.

| Mode | Flags | Function timeout | GPU |
| --- | --- | --- | --- |
| `cpu-preflight` | none | 1200 s | none |
| `exp1-qwen1p5b-gpu` | `--confirm-astra-stage1c-exp1-approved`, `--run-id` | 14400 s | L4 |
| `exp2-qwen1p5b-generalist-gpu` | `--confirm-astra-stage1c-exp2-approved`, `--exp2-roster-json`, `--exp2-phase`, `--exp2-fold` (fold phase), `--run-id` | bank 10800 s, shared 5400 s, fold 7200 s | L4 |
| `exp1-mistral7b-lol-gpu` | `--confirm-astra-stage1c-lol7b-approved` and `--confirm-max-over-2b-gpu-approved` | 7200 s | A100-80GB |

The preflight runs:

- `ruff check --select E9,F,I,B,UP,SIM` (blocking) and default `ruff check`
  (advisory), both at line length 88;
- `py_compile`;
- `pytest -q -W error::RuntimeWarning` on the test file, requiring at least
  35 passes;
- Markdown hygiene (zero local-file or sidecar URI links) and the AST gate;
- LiveCodeBench canaries in-container and through the isolated judge;
- the Exp 1, PEFT, operator-algebra and Exp 2 CPU smokes.

## 6. Budget

Reservations use worst-case rates:

| Resource | Rate |
| --- | --- |
| CPU preflight (8 CPU, 16 GiB) | $0.60/h |
| Isolated judge (2 CPU, 4 GiB) | $0.40/h |
| L4 + 4 CPU + 32 GiB | $1.30/h |
| A100-80GB + 8 CPU + 64 GiB | $3.50/h |

Each worker is also charged 30 s of container overhead. Successful batches
are finalized to elapsed time; failed batches retain the full reservation.

| Mode / phase | Main reservation | Judge reservation |
| --- | --- | --- |
| cpu-preflight | $0.205 | $0.203 (1 call) |
| exp1 Qwen | $5.211 | none |
| exp2 bank | $3.911 | none |
| exp2 shared | $1.961 | $0.203 (1 call) |
| exp2 fold (each of 8) | $2.611 | $0.407 (2 calls) |
| exp1 Mistral LoL | $7.029 | none |

The study sub-cap is $18.00 under the $100 global ceiling. The worst case
for every mode exceeds that sub-cap. The preflight, Experiment 1 on Qwen and
the Experiment 2 bank and shared phases fit with room for roughly one to two
folds at worst case. Completing all 8 folds or the Mistral trial needs a
sub-cap decision by Max. The guard checks the live cap inside the registry
lock and refuses any reservation that would cross it. It never raises a cap.

## 7. Known risks and limitations

- **GPU code paths have not run.** First-run errors are likely in the PEFT
  wrapping dtype, the gte custom code, generation batching and the exact
  static reload parity on CPU.
- **gte custom code.** `gte-large-en-v1.5` loads with
  `trust_remote_code=True`. The model revision is pinned, but the remote code
  repository it references follows its own default revision.
- **Unpinned dataset revisions.** Dataset and model revisions are resolved at
  run time and recorded, not pinned in advance.
- **Delta-b proxy.** Delta-b is a teacher-forced log-prob proxy, not graded
  accuracy, so Gate 0 thresholds are in nats per token.
- **Runtime estimates.** The Experiment 2 fold runtime estimate is about
  1.5 h, against a 2 h timeout.
- **No comparator tuning.** Merge comparators use fixed hyperparameters with
  no dev tuning, and this is stated as a limitation of the comparison.

## 8. Candidate Experiment 2 roster (unverified)

The operator must verify every id, field, split and license before use. The
driver fails closed on missing fields, test splits, duplicate source groups,
fewer than 256 usable rows per family, or fewer than 8 families per pillar.

```json
{
  "schema_version": "muat_stage1c_exp2_roster_v1",
  "families": [
    {"family_id": "code_magicoder_oss", "pillar": "coding", "source_group_id": "magicoder", "dataset_id": "ise-uiuc/Magicoder-OSS-Instruct-75K", "config": null, "split": "train", "prompt_field": "problem", "response_field": "solution"},
    {"family_id": "code_codealpaca", "pillar": "coding", "source_group_id": "codealpaca", "dataset_id": "sahil2801/CodeAlpaca-20k", "config": null, "split": "train", "prompt_field": "instruction", "response_field": "output"},
    {"family_id": "math_metamath", "pillar": "science_math", "source_group_id": "metamath", "dataset_id": "meta-math/MetaMathQA", "config": null, "split": "train", "prompt_field": "query", "response_field": "response"},
    {"family_id": "gk_dolly", "pillar": "general_knowledge", "source_group_id": "dolly", "dataset_id": "databricks/databricks-dolly-15k", "config": null, "split": "train", "prompt_field": "instruction", "response_field": "response"},
    {"family_id": "if_helpsteer2", "pillar": "knowledge_work_if", "source_group_id": "helpsteer2", "dataset_id": "nvidia/HelpSteer2", "config": null, "split": "train", "prompt_field": "prompt", "response_field": "response"}
  ],
  "probe_sources": {
    "coding": {"dataset_id": "nampdn-ai/tiny-codes", "config": null, "split": "train", "prompt_field": "prompt", "response_field": "response"},
    "science_math": {"dataset_id": "microsoft/orca-math-word-problems-200k", "config": null, "split": "train", "prompt_field": "question", "response_field": "answer"},
    "general_knowledge": {"dataset_id": "yahma/alpaca-cleaned", "config": null, "split": "train", "prompt_field": "instruction", "response_field": "output"},
    "knowledge_work_if": {"dataset_id": "teknium/GPTeacher-General-Instruct", "config": null, "split": "train", "prompt_field": "instruction", "response_field": "response"}
  }
}
```

The JSON shows one family per pillar to fix the schema. A runnable roster
needs 8 disjoint families per pillar. Further candidates to verify:

| Pillar | Candidates |
| --- | --- |
| Coding | `m-a-p/CodeFeedback-Filtered-Instruction`, `glaiveai/glaive-code-assistant`, `bigcode/self-oss-instruct-sc2-exec-filter-50k`, `TokenBender/code_instructions_122k_alpaca_style`, `nampdn-ai/tiny-codes` (then pick another coding probe source) |
| Science and math | `TIGER-Lab/MathInstruct`, `AI-MO/NuminaMath-CoT`, `camel-ai/physics`, `camel-ai/chemistry`, `camel-ai/biology`, `allenai/sciq` |
| General knowledge | `google-research-datasets/nq_open`, `Stanford/web_questions`, `THUDM/webglm-qa`, `akoksal/LongForm`, `vicgalle/alpaca-gpt4`, `WizardLMTeam/WizardLM_evol_instruct_70k` |
| Knowledge work and IF | `allenai/tulu-3-sft-personas-instruction-following`, `argilla/ifeval-like-data`, `CohereForAI/aya_dataset` (English rows only) |

Benchmark-derived sources (for example MetaMathQA, which is built from the
GSM8K and MATH training splits) remain eligible. Every panel item is still
deduplicated against D_fit.

## 9. Verification in this commit

The following ran on the orchestration host with the Python 3 standard
library only:

- `py_compile` on the three Python files;
- an AST lint for line length 88, module and function-local unused imports,
  redefinitions, f-strings without placeholders, bare `except`, mutable
  defaults, `raise` without `from` inside `except`, `zip` without `strict=`,
  `== None` and simple ternary candidates;
- an isort-style order check;
- a torch-mocked run of the 37 tests that need no tensor math (37 of 37
  pass);
- a 28-check driver smoke with `modal` stubbed. It covered:
  - the AST gate and four tamper cases;
  - the census and its shortfall;
  - derivative closure;
  - wire SHA-256 and 64 KiB slicing;
  - run-id validation;
  - reservation plans equal to the decorated timeouts;
  - panel item builders, D_val/D_test disjointness and Stage-1B exclusion;
  - roster validation and Mistral task collection.

The remaining 25 tests need torch and PEFT, or the Flagship 1 sandbox, and
run first in `cpu-preflight`.
