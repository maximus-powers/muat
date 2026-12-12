# Stage 1C: Sakana `Text-to-LoRA` + `Lots-of-LoRAs` Metadata, Architecture & Decontamination Audit

**Status:** Complete (`$0.00` Modal spend, `0` `.safetensors`/`.bin` weight downloads, pure Python 3.13 stdlib)  
**Audit Script:** `milestones/06_empirical_and_open_llms/stage1c_lots_of_loras_audit.py`  
**Canonical JSON Artifact:** `milestones/06_empirical_and_open_llms/stage1c_lots_of_loras_479_audit.json`  
**JSON Schema Version:** `stage1c_lots_of_loras_479_audit_v1`

---

## 1. Hash-Pinned Upstream Provenance

| Upstream Artifact | Source / Commit | Exact SHA-256 |
|---|---|---|
| `SakanaAI/text-to-lora` repo (`main`) | Commit `8ba77493eb8c732bac41c22ca76117dcacfcf2a4` | Tarball `7ff9c34b3f0bde0466530896379a32788faa962e4b68e53c876e9bbd54770a73` |
| `configs/hyper_lora_decontam_lol_tasks.yaml` (`26,736 B`) | `SakanaAI/text-to-lora@main` | `f38284efcbf9e01aebfe60746c0024e615ef4432667b540c52dc5f055a79e96f` |
| `configs/lora_gsm8k.yaml` (`492 B`) | `SakanaAI/text-to-lora@main` | `386b80fd4f81617486208a1d07c4307508b9fb5ae3e7209580c0fb9db6c67473` |
| `src/hyper_llm_modulator/utils/model_loading.py` | `SakanaAI/text-to-lora@main` | `21bc7a06a7baf66f96cf5fc3f13b992a5f63d807ce418b3c257c566d59d50e20` |
| `Lots-of-LoRAs/lots_of_loras_index` (`lots_of_loras_index.yaml`, `1,172` entries) | HF Dataset Commit `71c6694eec6a7023a6340252cefb4a515565dcd0` | `3edd5f4d4b3a7c8e0c2b31e646f6691e08d89d0d1f29206bb77963c11115f00f` (exact match) |
| `allenai/natural-instructions` `tasks/README.md` | `master` | `6fd323d26079656a671e2903fe290204000bc65890c41b29d2f88c205479c8d6` |
| Hugging Face `author=Lots-of-LoRAs` bulk model listing | `1,268` repos across 2 paginated API pages | All `490/490` active repos matched with 40-char `hf_commit_sha` |

---

## 2. Published `Text-to-LoRA` Split Structure (`hyper_lora_decontam_lol_tasks.yaml`)

- **`train_ds_names`:** `479` unique `lol_*` tasks (`0` duplicates).
- **`eval_ds_info` (`31` total keys):**
  - **`10` seen training tasks evaluated with unseen descriptions:** `lol_1711`, `lol_140`, `lol_1448`, `lol_636`, `lol_742`, `lol_1198`, `lol_717`, `lol_705`, `lol_275`, `lol_084` (all verified `issubset(train_ds_names)`).
  - **`11` task-disjoint unseen validation tasks:** `lol_701`, `lol_706`, `lol_710`, `lol_726`, `lol_035`, `lol_039`, `lol_202`, `lol_304`, `lol_362`, `lol_614`, `lol_1557` (exact match to expected set; `0` overlap with `train_ds_names`).
  - **`10` downstream zero-shot benchmarks (`3` official descriptions each = `30` descriptions):** `arc_challenge`, `arc_easy`, `boolq`, `gsm8k`, `hellaswag`, `humaneval`, `mbpp`, `openbookqa`, `piqa`, `winogrande`.
- **Total unique active `lol_*` adapters:** `479 + 11 = 490`.
- **Note on `SakanaAI/text-to-lora/tasks/lol_*` (`500` directories):** Sakana omitted `10` tasks from the `490` active set (`lol_033`, `lol_034`, `lol_080`, `lol_081`, `lol_228`, `lol_380`, `lol_381`, `lol_1286`, `lol_1389`, `lol_1391`) — corresponding to WinoGrande, PIQA, ARC-Easy, BoolQ, OpenBookQA, and HellaSwag — yet missed `4` additional direct benchmark derivatives still present in the `490` set (Section 4).

---

## 3. Architecture Audit of All `490` Public `Lots-of-LoRAs` Adapters & Parity Contract

All `490/490` `Lots-of-LoRAs/Mistral-7B-Instruct-v0.2-4b-r16-task<num>` adapters were fetched and verified (`0` missing `adapter_config.json`, `0` missing `hf_commit_sha`, `0` gated repos):

| Field | Audited Distribution (`490/490`) | Sakana Self-Trained Oracle (`configs/lora_gsm8k.yaml` + `model_loading.py`) |
|---|---|---|
| `base_model_name_or_path` | `"mistralai/Mistral-7B-Instruct-v0.2"` (`490/490`) | `models/Mistral-7B-Instruct-v0.2/` (or `Llama-3.1-8B-Instruct` in `hyper_lora_decontam_lol_tasks.yaml`) |
| `peft_type` | `"LORA"` (`490/490`) | `PeftType.LORA` |
| `r` | `16` (`490/490`) | `8` (`r=8 if peft_type == PeftType.LORA else 64`) |
| `lora_alpha` | `32` (`490/490`) | `16` (`peft_conf_kwargs["r"] * 2`) |
| `target_modules` (sorted) | `["k_proj", "q_proj", "v_proj"]` (`490/490`) | `["q_proj", "v_proj"]` |
| `use_rslora` / `use_dora` | `False` / `False` (`490/490`) | `False` / `False` |
| `gated` | `False` (`490/490`) | N/A |

**Mandatory Target-Module Parity Contract:** Public `Lots-of-LoRAs` checkpoints are `r=16, lora_alpha=32, target_modules=["k_proj", "q_proj", "v_proj"]` substitute targets rather than Sakana's self-trained `r=8, alpha=16, ["q_proj", "v_proj"]` oracles. Every Stage 1C arm trained or evaluated on `Lots-of-LoRAs` **MUST preserve all three `[q_proj, k_proj, v_proj]` modules identically across every arm (`0` silent `k_proj` dropping)**.

---

## 4. Upstream SNI Source-Group Overlap & Benchmark Decontamination Findings

Across the `490` active tasks, official Super-NaturalInstructions headers yield **`218` unique raw `Source` strings**, which collapse cleanly to **`189` unique canonical `source_group_id` families** (merging exact same-corpus variants such as `qasc`/`eqasc`, `wiki_auto`/`wiki_auto_all_data`, `squad_1.1`/`xquad`/`disfl_qa`, `snli`/`e_snli`/`defeasible_nli_snli`, `aqua`/`mathqa`, `country_*_dataset`, `amazon_*`, `yelp_*`, and SNI metadata typos like `multilingual_ted` on `task110_logic2text`).

### 4.1 Family Leakage Between Sakana's `479` Train Tasks and `11` "Unseen" Validation Tasks

| Canonical `source_group_id` | Unseen Val Tasks (`eval_ds_info`) | Overlapping Train Tasks (`train_ds_names`) | Overlap Basis |
|---|---|---|---|
| `mmmlu` | **4:** `lol_701`, `lol_706`, `lol_710`, `lol_726` | **38** (incl. seen-eval `lol_705`, `lol_717`) | Exact raw SNI Source (`measuring_massive_multitask_language_understanding`) |
| `mnli` | **1:** `lol_202` (`mnli_contradiction`) | **1:** `lol_201` (`mnli_neutral`) | Exact raw SNI Source (`multinli`) |
| `qasc` | **1:** `lol_039` (`qasc_find_overlapping_words`) | **1:** `lol_1581` (`eqasc-perturbed`) | Canonical corpus derivative (`eQASC` is built directly on `QASC`) |

- **Raw SNI Source overlap:** `5/11` unseen val tasks (`45.5%`) share an identical raw SNI `Source` with `train_ds_names`.
- **Canonical family overlap:** `6/11` unseen val tasks (`54.5%`) share an upstream `source_group_id` with `train_ds_names`.

### 4.2 Direct Downstream Benchmark Leakage & Lineage Cousins in the `490` Set

- **Tier-1 Direct Benchmark Derivatives (`4` tasks across `2` families — MUST EXCLUDE):**
  1. `lol_035` (**in unseen val!**) — `task035_winogrande_question_modification_person` (`Source=["winogrande"]`, direct derivative of **`winogrande`**).
  2. `lol_1398` (**in train!**) — `task1398_obqa_question_generation` (`Source=["openbookqa"]`, direct derivative of **`openbookqa`**).
  3. `lol_1400` (**in train!**) — `task1400_obqa_incorrect_answer_generation` (`Source=["openbookqa"]`, direct derivative of **`openbookqa`**).
  4. `lol_1401` (**in train!**) — `task1401_obqa_sentence_generation` (`Source=["openbookqa"]`, direct derivative of **`openbookqa`**).  
  *(Sakana excluded `lol_1286` because its slug contained `openbookqa`, but missed `lol_1398/1400/1401` because their slugs abbreviated it to `obqa`, and missed `lol_035` in `eval_ds_info`.)*

- **Tier-2 Upstream Predecessor / Lineage-Cousin Families (`15` tasks across `6` families — also excluded in strict split):**
  - `swag` (`lol_453`, `lol_454`, `lol_455` in train) — predecessor to **`hellaswag`**.
  - `essential_terms_science` (`lol_043`, `lol_044`) & `miscellaneous_science_qa` (`lol_047` in train) — AI2 Elementary Science / Regents lineage ancestor to **`arc_easy` / `arc_challenge`**.
  - `winograd_wsc` (`lol_249`, `lol_275` [seen-eval], `lol_648`, `lol_1390`), `mwsc` (`lol_489`, `lol_492`), `winomt` (`lol_341`, `lol_343`, `lol_351`) — Winograd Schema Challenge lineage cousins of **`winogrande`**.

- **Net survival of Sakana's `11` published unseen validation tasks:**
  - `1/11` (`lol_035`) is a direct Tier-1 `winogrande` benchmark derivative.
  - `6/11` (`lol_701`, `lol_706`, `lol_710`, `lol_726`, `lol_202`, `lol_039`) overlap `train_ds_names` families.
  - Only **`4/11` (`36.4%`)** survive strict canonical family disjointness + benchmark cleanliness: **`lol_304`** (`numeric_fused_head`), **`lol_362`** (`spolin`), **`lol_614`** (`glucose`), **`lol_1557`** (`jfleg`).
  - Furthermore, `lol_614` (`glucose`) is annotated on the ROCStories sentence substrate shared with `rocstories`/`timetravel`/`storycommonsense` in train — leaving only **`3/11` (`27.3%`)** completely free of even secondary text-substrate overlap (`lol_304`, `lol_362`, `lol_1557`).

---

## 5. Exported `family_disjoint_decontaminated_split`

Built deterministically (`split_hash_seed="stage1c_family_split_v1"`) after excluding all `19` Tier-1 + Tier-2 benchmark-linked tasks (`486` tasks retained under Tier-1-only; `471` tasks across `181` clean canonical families retained under strict Tier-1 + Tier-2 exclusion):

| Split | Families (`181` total) | Tasks (`471` total) | Cross-Split Family Overlap |
|---|---:|---:|---:|
| `train` (pins oversized `atomic`, `mmmlu`, `synthetic`) | `145` | `402` | `0` |
| `dev` | `18` | `28` | `0` |
| `held_out_family_test` | `18` | `41` | `0` |

---

## 6. Experiment 2 (`qwen1p5b_stage1c_8pack_4pillar_plan`): Coding Pillar Bottleneck

For MUAT's own 4-pillar `D_eval` (`MMLU-Pro-64`, `ARC-Challenge-64`, `GSM8K-64`, `MATH-500-64`, `TheoremQA-64`, `HumanEval-64`, `MBPP-64`, `LiveCodeBench-64`, `IFEval-64`, `BBH-64`), **`mmmlu` (`42` tasks) is additionally excluded** because MMLU is the direct parent corpus of `MMLU-Pro-64`. That leaves `180` strictly clean, firewalled `source_group_id` families across the 4 pillars:

| MUAT Pillar | Clean Disjoint `source_group_id` Families in `Lots-of-LoRAs` | Supports `N = 8` from LoL Alone? |
|---|---:|---|
| `coding` (real corpora only) | **`5`** (`conala`, `splash`, `leetcode`, `logic2text`, `scan`; only `3` strict programming-language corpora: `conala`, `splash`, `leetcode`) | **NO (`< 8`)** |
| `coding` (including `synthetic` pooled as `1` family) | **`6`** (adds `1` pooled family covering all `57` SNI `synthetic` algorithmic tasks) | **NO (`< 8`)** |
| `science_math` | **`23`** (`5` pure math + `8` natural science + `10` biomedical/clinical) | Yes (`>= 8`) |
| `general_knowledge` | **`54`** (after excluding `mmmlu`, `openbookqa`, `winogrande`, `swag`, `essential`, WSC) | Yes (`>= 8`) |
| `knowledge_work_if` | **`97`** | Yes (`>= 8`) |

**Honest Experimental Recommendation:**
- A `32`-pack (`8 x 4`) design **cannot** be populated solely from `Lots-of-LoRAs` with `100%` genuinely disjoint upstream families because the `coding` pillar tops out at **`5` real non-synthetic families** (`6` if pooling all `57` `synthetic` tasks as `1` single family).
- **NEVER** split `synthetic` or `conala` across multiple packs to manufacture `N = 8`.
- **Option A (LoL-only, strictly balanced):** Reduce to **`5`-pack x `4`-pillar (`20` disjoint families)** using real corpora only — or **`6`-pack x `4`-pillar (`24` disjoint families)** with `1` pooled `synthetic` pack.
- **Option B (Preserve `8 x 4 = 32` for Qwen2.5-1.5B-Instruct):** Use the `5` real LoL coding families (or `6` with `1` synthetic pack) and supplement the remaining `2-3` coding packs with genuinely disjoint open coding corpora firewalled from `HumanEval` / `MBPP` / `LiveCodeBench`.
