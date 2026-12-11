# Prospective Preregistration & Unified Flagship 1 Specification (`v1.2`): Co-Headline `MUAT-Atlas` ($\Phi$ Open-Model Behavioral Encoder) & `Hyper-TANGENT` ($\Psi$ Multi-Modal, Multi-Scale Behavioral Hyper-Decoder)

- **Study & Phase:** **Flagship 1 · Phase 1A + Runnable Stage-1B Pipeline (`v1.2` Pre-GPU Bundle · `Off-Pi Modal CPU Preflight, F1..F10 <1s Falsifiers & End-to-End CPU Dry-Run` · `0` GPU Runs Dispatched · Stage-1B 3-Wave `6 x L4` GPU Execution AST-Gated Behind `--confirm-astra-flagship1-stage1b-approved`, Default `False`)**
- **Frozen Phase 1A Census (`244` Total Atlas Nodes = `199` Stage-1 Active `<= 2.0B` + `45` Stage-2 Evidence-Gated `3B–8B`):** [flagship1_phase1a_census.json](flagship1_phase1a_census.json) · **SHA-256:** `c4726c2b56df1bb4b0350a17f89b4b7568795de3e35ff0f60bcf88cb91cd92b4` *(preserved byte-for-byte untouched)*
- **Phase 1A + Stage-1B Manifest (`v1.2`):** [flagship1_phase1a_manifest_v1_2.json](flagship1_phase1a_manifest_v1_2.json) *(historical `v1.1` manifest [flagship1_phase1a_manifest_v1_1.json](flagship1_phase1a_manifest_v1_1.json) preserved byte-for-byte at `c66d643617333cc4afa3adf0cac12345ed9cccd476f90e89f72894648cbd43b9`; historical `v1.0` manifest [flagship1_phase1a_manifest_v1.json](flagship1_phase1a_manifest_v1.json) preserved byte-for-byte at `94ff1e7831ba285df7ee0b12b8905df86cbc4a89cf603d54245dac9720f3ce07`)*
- **CPU Falsifier & Preflight Receipt (`v1.2`):** [flagship1_phase1a_falsifier_receipt_v1_2.json](flagship1_phase1a_falsifier_receipt_v1_2.json) *(historical `v1.1` receipt [flagship1_phase1a_falsifier_receipt_v1_1.json](flagship1_phase1a_falsifier_receipt_v1_1.json) preserved byte-for-byte at `85269f0c3af166a224edc63295d08656b401caf2e823c64f51a99e674c78d61a`; historical `v1.0` receipt [flagship1_phase1a_falsifier_receipt_v1.json](flagship1_phase1a_falsifier_receipt_v1.json) preserved byte-for-byte at `734b574fd8416f4e0cff8ba93f9bf2a3c0565027bba2db80ef4e091401fb2c52`)*
- **Implementation & Test Suite:**
  - Unified Co-Headline Engine: [hyper_tangent_flagship1.py](../../model_zoo/muat_lib/hyper_tangent_flagship1.py)
  - Unit, `<1s` `F1..F10` Falsifier, & End-to-End Stage-1B CPU Dry-Run Tests: [test_hyper_tangent_flagship1.py](../../model_zoo/muat_lib/tests/test_hyper_tangent_flagship1.py)
  - Off-Pi Modal Driver: [modal_flagship1_hyper_decoder.py](../scripts/modal_flagship1_hyper_decoder.py)
- **Budget, Parameter Ceilings, & Human Publication Gate:**
  - **Study Ledger Key:** `flagship1_hyper_decoder` (**`$12.00` total sub-cap** inside the **`$50.00` global project cap**).
  - **Phase 1A CPU Ceiling (`v1.0` + `v1.1` + Neon Audits + `v1.2` Preflight):** Strictly **`< $0.54` all-in** on Modal CPU (`0` GPUs, `0` Modal Volume mounts; retaining full `$0.036667` worst-case reservations on failed preflight iterations alongside `$0.429178` prior `v1.0`/`v1.1`/Neon CPU spend = **`~$0.510 < $0.54`**, leaving **`> $11.46 / $12.00`** of the study sub-cap before Stage 1B and **`> $4.50` unreserved safety buffer** even after Stage 1B's `$6.957500` `6 x L4` worst-case reservation).
  - **Active Stage-1 Parameter Ceiling:** **`<= 2,000,000,000` (`2.0B`) exact unique storage parameters** (counting tied embeddings + `lm_head` strictly once across both materialized and `meta` devices) on **`100%` (`199 / 199`) of scheduled Stage-1 nodes** (`137` Stage-1 full-weight models + `36` Stage-1 precision trajectories + `26` Stage-1 `peft_type == "LORA"` adapters; **`0` `> 2.0B` bases or LoRAs scheduled in Stage 1**). All `30` Stage-2 (`3B / 4B / 7B / 8B`) frontier full-weight models and all `15` Stage-2 (`4B–8B`) PEFT `LORA` nodes (`45` total Stage-2 nodes) are audited strictly by HTTP `Range` `safetensors` header metadata with `stage2_evidence_gated_only = True` and **`$0.00` Stage-1 GPU execution**.
  - **Human Publication Gate:** **NEVER** push or publish any model or dataset to public Hugging Face (`0` HF Hub upload calls enforced by AST verification). Stage 1B stages all decoded standalone `BF16` `model.safetensors` checkpoints, `INT8` QLoRA-stable edge artifacts, and `muat_hf_atlas.json` strictly on private Modal Volume `muat-flagship1-hyper-decoder`.

---

## 1. Executive Summary: Full Subject Models Everywhere Across Two Co-Headline Deliverables

Unlike weight-space probes confined to a single fine-tuning ancestor tree or PEFT LoRA-only hypernetworks, **Flagship 1** operates over **full open-weight subject models end-to-end** (`Vision 1.28M–88.0M`, `Masked Text Encoders 4.39M–124.6M`, and `Autoregressive Causal LLMs 70M–1.78B` in Stage 1, with a natively `8B`-ready architecture scaling directly to `Qwen3-8B`, `DeepSeek-R1-Distill-Llama-8B`, `Llama-3.1-8B-Instruct`, and `Qwen2.5-7B` in Stage 2):

1. **Co-Headline 1 — `MUAT-Atlas` ($\Phi$ Behavioral Encoder & `244`-Node Open-Model Behavioral Atlas, `muat_hf_atlas.json`):**
   - Evaluates **full subject models end-to-end** (full-weight open HF models, merged PEFT `LORA`s, and `BF16 -> INT8 -> NF4 -> INT2` full-checkpoint quantizations) on contamination-firewalled `256`-prompt behavioral probe packets ($P_{\text{enc}}^{\text{text}}$, $P_{\text{enc}}^{\text{vis}}$) in `~1–4s` (`< $0.001`) per model, mapping **`137` verified Stage-1 full-weight open HF checkpoints** (`+36` Stage-1 precision trajectory nodes `+26` verified Stage-1 `<= 2.0B` PEFT `LORA` nodes = **`199` Stage-1 active nodes**, `100%` strictly `<= 2,000,000,000` unique storage params, plus **`30` Stage-2 `3B–8B` full-weight frontier nodes + `15` Stage-2 `4B–8B` PEFT `LORA` nodes = `45` Stage-2 evidence-gated nodes** = **`244` total atlas nodes**) across incompatible architectures, hidden widths, vocabularies, specialties, and precisions into **ONE unified 10-D behavioral space** $z = \Phi(M)$.
   - Reuses the exact same cached behavioral signatures $z$ and 4-Pillar AA-Mirror evaluations as the Hyper-Decoder (`~$0` incremental GPU cost).

2. **Co-Headline 2 — `Hyper-TANGENT` ($\Psi$ Unified Multi-Modal, Multi-Scale, Multi-Architecture Behavioral Hyper-Decoder):**
   - Trains **ONE single neural network** $D_\psi(z, \text{layer\_desc}, \mathcal{F}_0) \to (B_{\text{bal}}, A_{\text{bal}})$ primarily on **full-weight specialist & generalist checkpoints** by extracting exact full-layer shifts $\Delta W_\ell = W_{\text{full},\ell} - W_{0,\ell}$ across all adapted layers and canonicalizing them via `M2` sign-anchored balanced SVD ($B_{\text{bal}}^\top B_{\text{bal}} = A_{\text{bal}} A_{\text{bal}}^\top = \mathrm{diag}(s)$), supervised by **full-model behavioral forward-KL** alongside `M2` balanced-factor alignment.
   - Decodes all adapted layers of any registered Vision (`ConvNeXtV2`, `MobileViT`, `ViT/DeiT`), Encoder (`BERT`), or Causal LLM (`SmolLM2`, `Llama-3.2`, `Falcon3`, `OLMo`, `Pythia`, `Qwen2.5`, `Qwen3` QK-Norm, and Stage-2 `8B`) model in **ONE single forward pass with ZERO specialist checkpoint input at decode time**.
   - **Exports a standalone merged full-weight open checkpoint** ($W_{\text{decoded},\ell} = W_{0,\ell} + B_{\text{bal},\ell}(z^*) A_{\text{bal},\ell}(z^*)$ serialized as standard `BF16` `model.safetensors` + `config.json` + tokenizer, loadable directly in `transformers` and `vLLM` with **zero PEFT dependency**) alongside an **`INT8` Unmerged QLoRA-Stable edge variant** ($Q_{\text{INT8}}(W_0) + B_{16}(z^*) A_{16}(z^*)$).

---

## 2. Live Authenticated Phase 1A HF Census Summary (`137` Stage-1 Full-Weight + `26` Stage-1 LoRAs + `30` Stage-2 Frontier Models + `15` Stage-2 LoRAs)

Executed off-Pi on Modal CPU (`ap-XXH9kAI3UJBofZFNkupVPJ` `v1.1` refresh of `ap-IoJ5XqzfVXBo5A3fp7DvG2`, `cpu=4.0`, `timeout=300s`, `0` GPUs, `zeno-hf-token` authenticated HTTP `Range: bytes=0-262143` `safetensors` & `model.safetensors.index.json` header reads, `trust_remote_code=False`, exact `meta`-device unique storage parameter counting, strict `peft_type == "LORA"` & non-empty `lora_A`/`lora_B` modality-matched filtering, and `dHash <= 2` visual firewall):

### 2.1 Scale & Modality Inventory (`flagship1_phase1a_census.json` & `flagship1_phase1a_manifest_v1_1.json`)

| Atlas Tier | Modality / Role | Verified Models / Nodes | Parameter / Rank Range (Exact Unique Storage) | Stage-1 GPU Execution |
|---|---|---|---|---|
| Stage 1 Full-Weight | Modality A — Vision (`MobileViT`, `ConvNeXtV2`, `ViT/DeiT`, `Swin`, `ResNet`, `MobileNetV2`, `EfficientNet`) | `30` | `1,276,168` (`1.28M`) $\to$ `88,045,824` (`88.05M`) | Active (`<= 2.0B`) |
| Stage 1 Full-Weight | Modality B — Masked Text Encoders (`BERT-Tiny/L2..L12`, SST-2, MNLI, MASSIVE, `ELECTRA`, `ALBERT`, `DistilBERT`, `RoBERTa`) | `23` | `4,386,178` (`4.39M`) $\to$ `124,645,632` (`124.65M`) | Active (`<= 2.0B`) |
| Stage 1 Full-Weight | Modality C — Sub-2B Causal LLMs (`SmolLM2`, `Qwen2.5`, `Qwen3`, `DeepSeek-R1/Coder`, `Llama-3.2`, `Falcon3`, `OLMo-1/2`, `TinyLlama`, `Pythia`, `StableLM2`, `Phi`, `GPT-2`, `OPT`, `BLOOM` + `31` community fine-tunes) | `84` | `70,426,624` (`70.4M`) $\to$ `1,777,088,000` (`1.78B`) | Active (`<= 2.0B`) |
| Stage 1 Precision | Full-Checkpoint Trajectories (`INT8`, `NF4`, `INT2` across `12` Stage-1 core family representatives) | `36` | `5,233,240` (`5.23M`) $\to$ `1,777,088,000` (`1.78B`) | Active (`<= 2.0B`) |
| Stage 1 PEFT LoRAs | Strictly Filtered Stage-1 Community `LORA` Samples (`peft_type == "LORA"`, `adapter_tensor_count > 0`, modality-matched) | `26` | Ranks `r = 8 .. 256` (`r in {8, 16, 32, 64, 128, 256}`) across `13` Stage-1 bases (`4.43M` $\to$ `1.78B`) | Active (`<= 2.0B`) |
| **Stage 1 Active Total** | **Unified Stage-1 `MUAT-Atlas` Nodes (`0` Stage-2 Bases/LoRAs)** | **`199`** | **`1.28M` $\to$ `1.78B` (`100% <= 2,000,000,000`)** | **Active (`<= $11.00` L4 cap)** |
| Stage 2 Frontier Models | `3B / 4B / 7B / 8B` Metadata-Only Full-Weight Frontier (`Qwen3-4B/8B`, `Qwen2.5-3B/7B` Quartet, `R1-Qwen-7B`, `R1-Llama-8B`, `Llama-3.1-8B`, `Falcon3-7B`, `OLMo-2-7B`, `Mistral-7B`) | `30` | `3,085,938,688` (`3.09B`) $\to$ `8,190,735,360` (`8.19B`) | **`$0.00` (`stage2_evidence_gated_only = True`)** |
| Stage 2 Frontier LoRAs | Strictly Filtered Stage-2 `4B–8B` Community `LORA` Samples (`peft_type == "LORA"`, `adapter_tensor_count > 0`) | `15` | Ranks `r = 8 .. 64` (`r in {8, 16, 32, 64}`) across `8` Stage-2 bases (`4.02B` $\to$ `8.19B`) | **`$0.00` (`stage2_evidence_gated_only = True`)** |
| **Stage 2 Evidence-Gated Subtotal** | **Metadata-Audited Stage-2 `MUAT-Atlas` Expansion Nodes** | **`45`** | **`3.09B` $\to$ `8.19B`** | **`$0.00` Stage-1 GPU** |
| **Combined Atlas Total** | **Stage 1 (`199`) + Stage 2 (`45`) `MUAT-Atlas` Nodes** | **`244`** | **`1.28M` $\to$ `8.19B` (`6,418x` parameter span)** | **Stage 2 Gated on Max Review** |

### 2.2 Pinned Core Stage-1 Anchor & Full-Weight Specialist Models (`<= 2.0B`)

| Modality | Family | Repository ID | Immutable 40-Char `sha` | Exact Unique Storage Params | Dimensions (`H`, `L`) | License |
|---|---|---|---|---|---|---|
| Vision | `mobilevit` | `apple/mobilevit-xx-small` | `6703997f9e940e312a04b8b7c26463d631c0d1f8` | `1,276,168` | `H=96` (Hybrid `1x1`+ViT) | `apple-amlr` |
| Vision | `mobilevit` | `apple/mobilevit-small` | `6c8612545dc98676d27bc518fa521d9e9af23e34` | `5,590,920` | `H=240` (Matched `~5.5M` Triad) | `apple-amlr` |
| Vision | `convnextv2` | `facebook/convnextv2-femto-1k-224` | `05179f87f208539e5e3632c5742b06cb99f5fb63` | `5,233,240` | `H=384, L=12` (Matched Triad) | `apache-2.0` |
| Vision | `convnextv2` | `facebook/convnextv2-tiny-1k-224` | `f4db009e63145e02b3c075aa64d90ce41bcca4b1` | `28,635,496` | `H=768, L=18` | `apache-2.0` |
| Vision | `vit_deit` | `facebook/deit-tiny-patch16-224` | `b3428f18dcc7b543470d07f14b4a4157815d1880` | `5,717,416` | `H=192, L=12` (Matched Triad) | `apache-2.0` |
| Vision | `vit_deit` | `WinKawaks/vit-tiny-patch16-224` | `77d1485af66b34d4ed0fe95dbb0c60c7496f950b` | `5,717,416` | `H=192, L=12` | `apache-2.0` |
| Vision | `vit_deit` | `google/vit-base-patch16-224` | `3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3` | `86,567,656` | `H=768, L=12` (`68x` Vision Top) | `apache-2.0` |
| Encoder | `bert_encoder` | `prajjwal1/bert-tiny` | `6f75de8b60a9f8a2fdf7b69cbd86d9e64bcb3837` | `4,433,980` | `H=128, L=2` | `mit` |
| Encoder | `bert_encoder` | `lindeberg/tiny-bert-sst2-distilled` | `55a3d2336d7ea753795c2ac50a3097f8cf566478` | `4,386,178` | `H=128, L=2` (SST-2) | `apache-2.0` |
| Encoder | `bert_encoder` | `google/bert_uncased_L-4_H-128_A-2` | `c29bee83fc7f003ac8c5e6e135529da4ecddb7c3` | `4,830,012` | `H=128, L=4` | `apache-2.0` |
| Encoder | `bert_encoder` | `gokulsrinivasagan/bert_uncased_L-4_H-128_A-2_mnli` | `7a6efb68deb12205f175e8bf89f83a694bdaf86d` | `4,782,851` | `H=128, L=4` (MNLI) | `apache-2.0` |
| Encoder | `bert_encoder` | `gokuls/bert_uncased_L-4_H-128_A-2_massive` | `0162e37f3d296b9b77f45995e90444b30d9db4b6` | `4,790,204` | `H=128, L=4` (MASSIVE) | `apache-2.0` |
| Causal LLM | `smollm2` | `HuggingFaceTB/SmolLM2-135M` | `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` | `134,515,008` | `H=576, L=30` | `apache-2.0` |
| Causal LLM | `smollm2` | `HuggingFaceTB/SmolLM2-135M-Instruct` | `12fd25f77366fa6b3b4b768ec3050bf629380bac` | `134,515,008` | `H=576, L=30` | `apache-2.0` |
| Causal LLM | `smollm2` | `HuggingFaceTB/SmolLM2-360M` | `f8027fd0eaeea54caa13c31d31b9fdc459c38b49` | `361,821,120` | `H=960, L=32` | `apache-2.0` |
| Causal LLM | `smollm2` | `HuggingFaceTB/SmolLM2-360M-Instruct` | `a10cc1512eabd3dde888204e902eca88bddb4951` | `361,821,120` | `H=960, L=32` | `apache-2.0` |
| Causal LLM | `smollm2` | `HuggingFaceTB/SmolLM2-1.7B` | `effd688a12921b4cc83e3312b6feb579f70f9c71` | `1,711,376,384` | `H=2048, L=24` | `apache-2.0` |
| Causal LLM | `smollm2` | `HuggingFaceTB/SmolLM2-1.7B-Instruct` | `31b70e2e869a7173562077fd711b654946d38674` | `1,711,376,384` | `H=2048, L=24` | `apache-2.0` |
| Causal LLM | `qwen2_5` | `Qwen/Qwen2.5-0.5B` | `060db6499f32faf8b98477b0a26969ef7d8b9987` | `494,032,768` | `H=896, L=24` | `apache-2.0` |
| Causal LLM | `qwen2_5` | `Qwen/Qwen2.5-0.5B-Instruct` | `7ae557604adf67be50417f59c2c2f167def9a775` | `494,032,768` | `H=896, L=24` | `apache-2.0` |
| Causal LLM | `qwen2_5` | `Qwen/Qwen2.5-Coder-0.5B-Instruct` | `ea3f2471cf1b1f0db85067f1ef93848e38e88c25` | `494,032,768` | `H=896, L=24` | `apache-2.0` |
| Causal LLM | `qwen3` | `Qwen/Qwen3-0.6B-Base` | `da87bfb608c14b7cf20ba1ce41287e8de496c0cd` | `596,049,920` | `H=1024, L=28` (QK-Norm) | `apache-2.0` |
| Causal LLM | `qwen3` | `Qwen/Qwen3-0.6B` | `c1899de289a04d12100db370d81485cdf75e47ca` | `596,049,920` | `H=1024, L=28` (QK-Norm) | `apache-2.0` |
| Causal LLM | `llama3_2` | `meta-llama/Llama-3.2-1B-Instruct` | `9213176726f574b556790deb65791e0c5aa438b6` | `1,235,814,400` | `H=2048, L=16` (Selected Bridge) | `llama3.2` |
| Causal LLM | `falcon3` | `tiiuae/Falcon3-1B-Instruct` | `28ba2251970a01dd1edc7ba7dad2eb71216ccfdf` | `1,669,408,768` | `H=2048, L=18` (Ungated Bridge) | `falcon-llm` |
| Causal LLM | `olmo2` | `allenai/OLMo-2-0425-1B-Instruct` | `48d788eca847d4d7548f375ad03d3c9312f6139e` | `1,484,916,736` | `H=2048, L=16` | `apache-2.0` |
| Causal LLM | `tinyllama` | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | `fe8a4ea1ffedaf415f4da2f062534de366a451e6` | `1,100,048,384` | `H=2048, L=22` | `apache-2.0` |
| Causal LLM | `deepseek_coder` | `deepseek-ai/deepseek-coder-1.3b-instruct` | `e063262dac8366fc1f28a4da0ff3c50ea66259ca` | `1,346,471,936` | `H=2048, L=24` | `deepseek` |
| Causal LLM | `qwen2_5` | `Qwen/Qwen2.5-1.5B` | `8faed761d45a263340a0528343f099c05c9a4323` | `1,543,714,304` | `H=1536, L=28` (Base Origin) | `apache-2.0` |
| Causal LLM | `qwen2_5` | `Qwen/Qwen2.5-1.5B-Instruct` | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` | `1,543,714,304` | `H=1536, L=28` (Instruct Spec.) | `apache-2.0` |
| Causal LLM | `qwen2_5` | `Qwen/Qwen2.5-Coder-1.5B-Instruct` | `2e1fd397ee46e1388853d2af2c993145b0f1098a` | `1,543,714,304` | `H=1536, L=28` (Coder Spec.) | `apache-2.0` |
| Causal LLM | `qwen2_5` | `Qwen/Qwen2.5-Math-1.5B-Instruct` | `aafeb0fc6f22cbf0eaeed126eff8be45b0360a35` | `1,543,714,304` | `H=1536, L=28` (Math Spec.) | `apache-2.0` |
| Causal LLM | `deepseek_r1_qwen` | `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` | `ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562` | `1,777,088,000` | `H=1536, L=28` (Exact 28-L Match) | `mit` |
| Causal LLM | `qwen3` | `Qwen/Qwen3-1.7B-Base` | `ea980cb0a6c2ae4b936e82123acc929f1cec04c1` | `1,720,574,976` | `H=2048, L=28` (QK-Norm) | `apache-2.0` |
| Causal LLM | `qwen3` | `Qwen/Qwen3-1.7B` | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | `1,720,574,976` | `H=2048, L=28` (2026 Sub-2B SOTA) | `apache-2.0` |

- **Key Architectural Verification Findings (`ap-XXH9kAI3UJBofZFNkupVPJ`):**
  1. **Native `Qwen3ForCausalLM` QK-Norm Support (`trust_remote_code=False`) & Exact `meta`-Device Storage Parity:** Verified on `transformers 5.27.1` across `Qwen3-0.6B`, `Qwen3-1.7B`, `Qwen3-4B`, and `Qwen3-8B` (`has_native_qk_norm = true` via `.q_norm` and `.k_norm` RMSNorm submodules), with `count_subject_unique_storage_params()` matching exact `safetensors` unique storage parameter counts to the integer on `torch.device("meta")` across both tied (`SmolLM2-135M = 134,515,008`, `Qwen2.5-1.5B = 1,543,714,304`, `Qwen3-1.7B = 1,720,574,976`) and untied (`DeepSeek-R1-Distill-Qwen-1.5B = 1,777,088,000`) multi-layer models. Both `Qwen3-0.6B-Base` and `Qwen3-1.7B-Base` (and Stage-2 `Qwen3-4B-Base`, `Qwen3-8B-Base`) are published and byte-verified.
  2. **`DeepSeek-R1-Distill-Qwen-1.5B` vs. `Qwen/Qwen2.5-1.5B` Exact Trunk Tensor Parity:** All `28` transformer layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) share identical tensor shapes (`trunk_shapes_sha256 = 59df954008acb57e6bedb98cb9492d7d4f1115f4131b0f6b948540cbfa800fbf`) and identical `vocab_size = 151,936`. `Qwen2.5-1.5B` ties `embed_tokens` and `lm_head` (`1,543,714,304` unique storage params), whereas `DeepSeek-R1-Distill-Qwen-1.5B` unties `lm_head.weight` (`+151,936 x 1,536 = +233,373,696` -> `1,777,088,000 <= 2,000,000,000` unique storage params), enabling exact layer-for-layer full-weight specialist subtraction $\Delta W_\ell = W_{\text{R1},\ell} - W_{\text{Qwen2.5-1.5B},\ell}$ across all `196` trunk matrices.
  3. **`~1.0B–1.3B` 3rd-Family Bridge Resolution:** Authenticated `zeno-hf-token` HTTP `Range` `safetensors` check succeeded (`HTTP 200/206`) on **`meta-llama/Llama-3.2-1B-Instruct`** (`1,235,814,400` unique params, `sha = 92131767...`), selecting it as primary 3rd-family `~1B` bridge alongside ungated full-weight peers `tiiuae/Falcon3-1B-Instruct`, `allenai/OLMo-2-0425-1B-Instruct`, `TinyLlama/TinyLlama-1.1B-Chat-v1.0`, and `deepseek-ai/deepseek-coder-1.3b-instruct`.

### 2.3 Stage-2 (`4B / 7B / 8B`) Metadata-Only Frontier Crown Audit (`stage2_evidence_gated_only = True`, `$0` Stage-1 GPU)

| Family | Stage-2 Repository ID | Immutable 40-Char `sha` | Exact Unique Storage Params | Dimensions (`H`, `d_ff`, `L`) | Public PEFT LoRAs (`<=100` Cap) |
|---|---|---|---|---|---|
| `qwen3` | `Qwen/Qwen3-4B` (+ `Qwen3-4B-Base`) | `1cfa9a7208912126459214e8b04321603b3df60c` | `4,022,468,096` | `H=2560, d_ff=9728, L=36` | `100+` (`r=16` verified) |
| `qwen3` | **`Qwen/Qwen3-8B`** (+ `Qwen3-8B-Base`) | `b968826d9c46dd6066d109eabc6255188de91218` | **`8,190,735,360`** | **`H=4096, d_ff=12288, L=36`** | `100+` (`r=16, 64` verified) |
| `qwen2_5` | `Qwen/Qwen2.5-7B` (Base Origin) | `d149729398750b98c0af14eb82c78cfe92750796` | `7,615,616,512` | `H=3584, d_ff=18944, L=28` | `100+` |
| `qwen2_5` | `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` | `7,615,616,512` | `H=3584, d_ff=18944, L=28` | `100+` (`r=32` verified) |
| `qwen2_5` | `Qwen/Qwen2.5-Coder-7B-Instruct` | `c03e6d358207e414f1eca0bb1891e29f1db0e242` | `7,615,616,512` | `H=3584, d_ff=18944, L=28` | `100+` |
| `qwen2_5` | `Qwen/Qwen2.5-Math-7B-Instruct` | `ef9926d75ab1d54532f6a30dd5e760355eb9aa4d` | `7,615,616,512` | `H=3584, d_ff=18944, L=28` | Shared `Qwen2.5-7B` tree |
| `deepseek_r1_qwen` | `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` | `916b56a44061fd5cd7d6a8fb632557ed4f724f60` | `7,615,616,512` | `H=3584, d_ff=18944, L=28` | `100+` (`r=32` verified) |
| `deepseek_r1_llama` | **`deepseek-ai/DeepSeek-R1-Distill-Llama-8B`** | `6a6f4aa4197940add57724a7707d069478df56b1` | **`8,030,261,248`** | **`H=4096, d_ff=14336, L=32`** | `100+` (`r=16` verified) |
| `llama3_1` | **`meta-llama/Llama-3.1-8B-Instruct`** | `0e9e39f249a16976918f6564b8830bc894c89659` | **`8,030,261,248`** | **`H=4096, d_ff=14336, L=32`** | `100+` (`r=8, 64` verified) |
| `falcon3` | `tiiuae/Falcon3-7B-Instruct` | `1e57a0ecd176c7c139f289c60a74e57f887c3dfb` | `7,455,550,464` | `H=3072, d_ff=23040, L=28` | `11` (`r=16` verified) |
| `olmo2` | `allenai/OLMo-2-1124-7B-Instruct` | `470b1fba1ae01581f270116362ee4aa1b97f4c84` | `7,298,617,344` | `H=4096, d_ff=11008, L=32` | `56` (`r=16` verified) |
| `mistral` | `mistralai/Mistral-7B-Instruct-v0.3` | `c170c708c41dac9275d15a8fff4eca08d52bab71` | `7,248,023,552` | `H=4096, d_ff=14336, L=32` | `100+` |

*(Plus `18` additional Stage-2 `3B–8B` base, coder, SFT, DPO, and chat checkpoints and `15` Stage-2 verified PEFT `LORA` samples recorded in `flagship1_phase1a_census.json`, totaling `30` Stage-2 full-weight models + `15` Stage-2 `LORA`s = `45` Stage-2 evidence-gated nodes.)*

---

## 3. Open 4-Pillar AA-Mirror Intelligence Index (`25% x 4`), 3-Domain Vision Benchmarks, & Zero-Contamination Firewalls

Verified on `datasets 5.2.0` (`pyarrow` Parquet / direct JSONL streaming — zero legacy `.py` dataset scripts):

### 3.1 Quarantined Evaluation Benchmarks (`quarantined_eval_benchmark`)

1. **LLM Pillar 1 — Executable Coding (`25%`):**
   - `livecodebench/code_generation_lite` (`sha = 0fe84c3912ea0c4d4a78037083943e8f0c4dd505`, `direct_json_data_files:test.jsonl`),
   - `evalplus/humanevalplus` (`sha = d32357cf319e50e9c8d8dab5ea876c72b0fd321b`, `test`),
   - `evalplus/mbppplus` (`sha = b2d74c91837c3f2a20c1299ae98133cbe7cfa077`, `test`),
   - Companion references: `openai/openai_humaneval` (`7dce6050...`) & `google-research-datasets/mbpp` `sanitized` (`4bb6404f...`).
   - Graded in an isolated process-group Python sandbox (`3.0s`/problem timeout, sanitized `env`, `finally: os.killpg(proc.pid, signal.SIGKILL)` + subreaper child reaping on both timeout and normal exit `0`, guaranteeing `0` surviving detached background child processes).
2. **LLM Pillar 2 — Science & Math Reasoning (`25%`):**
   - `Idavidrein/gpqa` (`gpqa_diamond`, `sha = 83022cefff930aea54f654c0b282e74b9eeda5c6`) was tested FIRST with `zeno-hf-token` and confirmed gated (`gated = true` manual approval required on HF Hub);
   - Primary ungated Parquet graduate-science benchmark **`TIGER-Lab/TheoremQA`** (`sha = a340b1782960a712843aae3ed25f1e013cc008a5`, `test`) + **`HuggingFaceH4/MATH-500`** (`sha = 6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be`, `test`) + **`openai/gsm8k`** (`sha = 740312add88f781978c0658806c59bc2815b9866`, `test` for `<1B` rungs).
3. **LLM Pillar 3 — General Knowledge & Accuracy (`25%`):**
   - **`TIGER-Lab/MMLU-Pro`** (`10`-choice `A..J`, `sha = b189ec765aa7ed75c8acfea42df31fdae71f97be`, `test`) + **`allenai/ai2_arc`** (`ARC-Challenge` `4`-choice, `sha = 210d026faf9955653af8916fad021475a3f00453`, `test`).
4. **LLM Pillar 4 — Knowledge Work & Instruction Following (`25%`):**
   - **`google/IFEval`** (`sha = 966cd89545d6b6acfd7638bc708b98261ca58e84`, `541`-prompt `train` eval split; `allenai/IFBench` returned `HTTP 404` unpublished) + **`SaylorTwift/bbh`** (`sha = b5306be6f827cfafbb545ff5a51f96916029b0fd`, `test`) & **`lukaemon/bbh`** (`sha = 982bb89fd79532a8ac676a61fc42eb1aeec63f99`, `test`).
5. **AA Companion Efficiency Metrology:** Every evaluated checkpoint logs `mean_output_tokens_per_problem`, `tokens_per_sec`, `latency_ms`, and `live_peak_vram_bytes`.
6. **Vision 3-Domain Single-Checkpoint Benchmark Suite:**
   - **Domain V1 Fine-Grained:** `nelorth/oxford-flowers` (`sha = a37b1891609c0376fa81eced756e7863e1bd873b`, `test`) & `timm/oxford-iiit-pet` (`sha = 089695c834a7deb60505b7cc506672db1c31a6aa`, `test`),
   - **Domain V2 Aerial/Texture Shift:** `blanchon/EuroSAT_RGB` (`sha = 655ef66ef2be07f89aec61407f24c772802eb87d`, `test`) & `timm/eurosat-rgb` (`sha = b4e28552cd5f3932b6abc37eb20d3e84901ad728`, `test`),
   - **Domain V3 Clean & 15-Corruption Robustness:** `uoft-cs/cifar100` (`sha = aadb3af77e9048adbea6b47c21a81e47dd092ae5`, `test`) evaluated simultaneously on clean inputs and all `15` deterministic Hendrycks & Dietterich corruptions (`gaussian_noise`, `shot_noise`, `impulse_noise`, `defocus_blur`, `glass_blur`, `motion_blur`, `zoom_blur`, `snow`, `frost`, `fog`, `brightness`, `contrast`, `elastic_transform`, `pixelate`, `jpeg_compression`).

### 3.2 Disjoint `train_and_probe_only` Sources & Live Zero-Contamination Firewall Audit

- **Pinned Disjoint Sources:** `sahil2801/CodeAlpaca-20k` (`train`, `152bb5e9...`), `openai/gsm8k` (`train`, `740312ad...`), `allenai/ai2_arc` (`ARC-Challenge` `train`, `210d026f...`), `HuggingFaceH4/ultrachat_200k` (`train_sft`, `8049631c...`), plus `train` splits of `nelorth/oxford-flowers`, `blanchon/EuroSAT_RGB`, and `uoft-cs/cifar100`.
- **Programmatic Zero-Contamination Firewalls (`TextContaminationFirewall` & `VisionContaminationFirewall`):**
  - Enforces raw & normalized `SHA-256` deduplication, Python `def <func>(` benchmark identifier ban (`56` quarantined identifiers indexed in live sample), normalized word `8-gram` (`10,908` indexed) and `13-gram` (`10,270` indexed) bans, and visual `RGB SHA-256` + `8x8` perceptual `dHash` (`dhash_max_hamming = 2`, `60` quarantined reference images indexed).
  - **Live Census Detection Proof:** During `ap-XXH9kAI3UJBofZFNkupVPJ`, `TextContaminationFirewall` caught and purged `2` genuine raw coding n-gram/identifier collisions in `sahil2801/CodeAlpaca-20k:train` and `VisionContaminationFirewall(..., dhash_max_hamming=2)` verified all 3 vision probe sources, enforcing **`admitted_text_probe_overlaps == 0`** and **`admitted_vision_probe_overlaps == 0`** across all admitted probe banks.

---

## 4. Co-Headline 1 Architecture (`v1.2`): Tokenizer-Invariant `MUAT-Atlas` ($\Phi$), Continuous-Spectrum Diagnostics, & `muat_hf_atlas.json`

1. **Tokenizer-Invariant `256`-Probe Keyed `MUAT-Atlas` Protocol (`encode_hf_subject_keyed_behavioral_packet`):**
   - **Disjoint Synthetic Keyed Probe Suites (`P_enc`, Sensing ONLY):** `build_disjoint_keyed_text_probe_suite()` (`64` Coding + `64` Science/Math + `64` General-Knowledge + `64` Knowledge-Work/IF micro-probes, each `(axis, prompt, reference_continuation, foil_continuation)`) and `build_disjoint_keyed_vision_probe_suite()` (`86` fine-grained multi-frequency/color-contrast + `85` aerial/oriented-texture + `85` 15-corruption contrast pairs), verified through `TextContaminationFirewall` and `VisionContaminationFirewall(..., dhash_max_hamming=2)` with **`0` overlaps** against all 10 AA-Mirror evaluation benchmarks and all 3 Vision evaluation benchmarks.
   - **Heterogeneous Vocabulary & Modality Invariance:** Computes batched teacher-forced length-normalized log-likelihood contrasts $\delta_p(M) = \frac{1}{|y_p^+|}\log P_M(y_p^+ \mid x_p) - \frac{1}{|y_p^-|}\log P_M(y_p^- \mid x_p)$ across `Qwen` (`152K`), `Llama` (`128K`), `Falcon3` (`131K`), `SmolLM2` (`49K`), `Pythia` (`50K`), masked pseudo-log-likelihood contrasts on `BERT` (`30K`), and entropy/margin/15-corruption KL invariance on Vision (`MobileViT`/`ConvNeXtV2`/`ViT`), emitting both `probe_response_256` $\in \mathbb{R}^{256}$ and `10`-D `z_universal` / `z_centered` (guaranteeing exact `z_centered(W_0) = 0`).
   - **Stratified Evaluation Sample Specification:** `n=64 per sub-benchmark (640 total held-out items across 10 open benchmarks)` across the 4-Pillar AA-Mirror Index (`25% x 4`, with 1,000-draw paired bootstrap 95% CIs and SHA-256 item-ID manifest frozen before scoring) + `n=256 test images per domain` across the 3-Domain Vision Suite.
2. **Five Built-In Interpretability, Continuous-Spectrum, & Forensics Modules (`hyper_tangent_flagship1.py`):**
   - **Fold-Standardized Leave-One-Family-Out (`LOFO`) Linear Geometry (`evaluate_held_out_family_linear_geometry`):** Standardizes features strictly inside each training fold (`0` test-fold leakage!) and compares `MUAT-Atlas z` head-to-head against `extract_probex_dsprobe_weight_summary(model)` (`16`-D trunk singular-value quantile, Frobenius/spectral norm, stable-rank, and kurtosis summary), $\log_{10}(N_{\text{params}})$ scale-only, and training-fold-mean / permutation chance baselines with 1,000-draw paired bootstrap 95% CIs on `R^2`, Spearman `rho`, and `MAE`.
   - **Continuous-Spectrum Effective Rank & Column-Pivoted QR Continuous-Blend Leverage (`analyze_continuous_spectrum_and_qr_probe_leverage`):** Computes discrete `d_z_95_integer`, piecewise-linear continuous `b_eff_95_continuous`, participation ratio `b_eff_participation_ratio`, Roy-Vetterli `b_eff_shannon_singular_entropy`, and energy entropy `b_eff_energy_entropy` globally and per modality, plus column-pivoted QR (`scipy.linalg.qr(..., pivoting=True)`) probe leverage across interior continuous Dirichlet capability blends $\alpha \in \Delta^{K-1}$ comparing QR-pivoted vs. matched-budget random subsets at $P_{\text{sub}} \in \{16, 32, 64, 128\}$ on condition number $\kappa_2$, D-optimality $\log\det(G + 10^{-6} I)$, and held-out simplex-blend recovery $R^2$ & max error.
   - **Post-Training Capability Geometry (`analyze_post_training_capability_geometry`):** Logs exact `[0, 90]` deg subspace principal angles AND `[0, 180]` deg signed directional cosine angles across `Qwen2.5-1.5B` Base $\to$ `{Coder, Math, R1-Distill, Instruct}`, `Qwen2.5-1.5B-Instruct` $\to$ `{Coder, Math, R1-Distill}`, `Qwen2.5-0.5B`, and `Qwen3-0.6B/1.7B` shifts.
   - **Zero-Label Model Forensics & Quantization Health Auditing (`audit_zero_label_forensics_and_quant_collapse`, `fingerprint_distillation_ancestry`, `search_cross_architecture_functional_neighbors`):** Cross-architecture functional search via `M7` anchor bridges, distillation ancestry recovery, and `BF16 -> INT8 -> NF4 -> INT2` collapse detection.
   - **Canonical Interactive Atlas Exporter (`export_muat_behavioral_atlas_json` -> `muat_hf_atlas.json`):** Exports `199` measured Stage-1 nodes + `45` Stage-2 metadata-only frontier schema slots (`244` total nodes, fitting 3D SVD strictly over measured Stage-1 nodes) alongside `"continuous_spectrum_and_qr_diagnostics"` and `"capability_geometry"`.

---

## 5. Co-Headline 2 Architecture (`v1.2`): Two-Regime Honest Tangent Framing for Unified `Hyper-TANGENT` ($\Psi$)

1. **ONE Unified `Hyper-TANGENT` Checkpoint (`HyperTangentUnifiedDecoder`, `basis_k=48`, `lora_rank=16`, `hidden_dim=192`, Natively `8B`-Ready):**
   - Consumes `(z*, UniversalLayerDescriptor, BaseOriginTangentFrame)` and emits exact `M2` balanced-SVD factors ($B_{\text{bal}}^\top B_{\text{bal}} = A_{\text{bal}} A_{\text{bal}}^\top = \mathrm{diag}(s)$, $\|z\|_2 = 0 \implies \Delta W \equiv 0$, $\mu$P scaling $\sqrt{d_{\text{ref}}/d_{\text{in}}}$) in ONE forward pass with **zero specialist weights passed to `decode_layer` at decode time**.
2. **Two Scientifically Airtight, Explicitly Separated Tangent Framing Regimes:**
   - **Regime A — Within-Backbone Multi-Skill Behavioral Composition via Unified `Hyper-TANGENT` (`extract_trained_backbone_skill_tangent_frame`):** Because top-32 SVD of pretrained $W_0$ alone spans `< 0.1%` of post-training shift energy on `1536 x 8960` LLM matrices, Regime A constructs an FP64 QR-orthonormalized dictionary frame from the **training specialists'** top-$r_{\text{each}}$ `M2` balanced singular directions padded with $W_0$'s top SVD vectors up to `basis_k = 48` on a trained backbone origin (e.g. `Qwen2.5-1.5B-Instruct` + `Coder`/`Math`/`R1-Distill` across all `196` trunk matrices, `Qwen2.5-0.5B-Instruct`, `BERT`, Vision). Competes apples-to-apples on the **exact same adapted trunk matrices and exact same $W_0$** against `Origin z=0`, `Task Arithmetic`, `TIES`, `DARE-TIES`, `Naive Factor Avg`, and `Ablations 1–3`.
   - **Regime B — Zero-Shot Unseen-Architecture Behavioral-Jacobian Transfer via Unified `Hyper-TANGENT` (`extract_zero_shot_behavioral_jacobian_frame`):** Constructed on genuinely unseen target architectures (`Qwen3-0.6B`, `Qwen3-1.7B`, `Llama-3.2-1B-Instruct`) where **ZERO specialist checkpoints on that target architecture exist or are touched** (and where `Task Arithmetic`, `TIES`, and `DARE-TIES` are structurally `N/A`: `STRUCTURALLY_NA_ZERO_TARGET_ADAPTERS`). Extracts low-rank SVD directions of firewalled `D_kl_train` per-axis probe gradients $\{\nabla_{W_\ell} \mathcal{L}_{\text{axis}}(W_0)\}$ at $W_0$ only, concatenated with $W_0$'s top SVD vectors and orthonormalized in FP64 via QR (`basis_k = 48`).
3. **4-Role Data Split, Generalist $z^*$ Selection on `D_kl_val`, & Standalone `BF16` Export (`0` PEFT Dependency):**
   - `P_enc` (`MUAT-Atlas` sensing ONLY), `D_kl_train` (`Hyper-TANGENT` + `INT8` behavioral forward-KL supervision ONLY), `D_kl_val` (generalist $z^*$ selection ONLY — **`0` `D_eval_benchmark` access**), and `D_eval_benchmark` (`640` held-out LLM items + `768` Vision test images).
   - Exports standalone merged `BF16` `model.safetensors` + `config.json` + tokenizer (`export_standalone_merged_hf_pretrained`), reloaded in Wave 3 directly via `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=False)` with `0` PEFT imports alongside `INT8` unmerged QLoRA-stable and `INT8` fixed-scale merged variants.

---

## 6. Ten-Part `<1s` CPU Falsifier Suite (`F1..F10`) & End-to-End Stage-1B CPU Dry-Run

All `10` falsifiers (`run_flagship1_unified_subsecond_falsifiers`) execute end-to-end in **`< 1.0s`** on Modal CPU:

1. **F1 (`M2` Continuous $(G, G^{-1})$ Gauge Invariance):** `<= 1e-11` balanced-SVD factor drift vs. `> 10x` raw-factor MSE & naive factor-averaging distortion.
2. **F2 (Anisotropic $\Sigma_H$ Behavioral KL Advantage):** Empirical $\widehat{\Sigma}_H$ behavioral KL achieves `> 10x` lower functional forward-KL than weight-only Frobenius MSE (`Ablation 2`).
3. **F3 (Single-Instance 5-Topology 1-Forward Decode & Isometric `1x1` Conv2d Equivalence):** ONE `Hyper-TANGENT` decodes all `5` Vision/BERT/Qwen3 models in 1 forward pass with exact $\Delta W(0) \equiv 0$ and `1x1` Conv2d $\leftrightarrow$ Linear error `<= 1e-13`.
4. **F4 (Cross-Modal Interference Diagnostic):** Structured $z$ routing enforces `0.0` cross-modal leakage norm vs. non-zero unrouted leakage.
5. **F5 (Programmatic Text & Vision Contamination Firewalls):** Catches `100%` (`4/4` text + `2/2` vision) of planted leaks with `0` leaks on clean probe banks.
6. **F6 (Isolated Executable Code Sandbox):** Passes valid code, rejects buggy code, kills infinite loops via process-group `SIGKILL` in `0.15s`, and reaps detached child processes on exit `0`.
7. **F7 (Natively `8B`-Ready Single-Forward Shape Decode):** Emits exact balanced-SVD factors (`<= 1e-11` gauge error, $\Delta W(0) \equiv 0$) at `8B` shapes (`4096 x 14336`) with `0` `8B` weights downloaded.
8. **F8 (`MUAT-Atlas` Fold-Standardized LOFO Linear Geometry & `INT2` Collapse Audit):** Verifies `MUAT-Atlas` $R^2 > 0.90$ across unaligned family rotations where `ProbeX` breaks ($R^2 < 0.35$) with `0` test-fold leakage and flags `INT2` collapse where `ProbeX` cosine stays `> 0.98`.
9. **F9 (Standalone Merged Full-Weight `safetensors` Export & Reload Parity):** Verifies standalone `FP32` & `BF16` `model.safetensors` + `config.json` export and reload parity (`0` PEFT dependency).
10. **F10 (Continuous-Spectrum `B_eff`, Column-Pivoted QR Continuous-Simplex Probe Leverage, & Two-Regime Tangent Frames):** Verifies `B_eff_PR`, `B_eff_Shannon`, continuous `B_eff(95%)`, column-pivoted QR D-optimality & simplex-blend recovery gains over random probes across $P_{\text{sub}} \in \{16, 32, 64, 128\}$, Regime A shift-energy capture (`> 99.9%`), and Regime B Jacobian FP64 orthonormality (`<= 1e-12`).
- **End-to-End Stage-1B Miniature CPU Dry-Run (`test_stage1b_end_to_end_miniature_pipeline_and_report_verifier`):** Executes the complete 3-Wave Stage-1B orchestration, `256`-probe sensing, continuous-spectrum/QR diagnostics, LOFO vs `16`-D `ProbeX`/`DSProbe`, Regime A + Regime B `Hyper-TANGENT` + `Ablations 1–3` + `Task Arithmetic`/`TIES`/`DARE-TIES`, `AutoModelForCausalLM.from_pretrained` standalone `BF16` `safetensors` reload, `muat_hf_atlas.json` export, and `render_and_verify_flagship1_stage1_report` in `< 5s` on CPU.

---

## 7. Stage 1B Causally Clean 3-Wave `6 x L4` GPU Execution Plan (`$6.957500 <= $11.00` Reserved) & Stage 2 `8B` Scale-Up Proposal

### 7.1 Causally Clean 3-Wave `6 x L4` Stage-1B Execution DAG (Inside `$12.00` Sub-Cap & `$50.00` Global Cap)

- **AST-Enforced Gate:** Held strictly behind `--mode phase1b-stage1-gpu --confirm-astra-flagship1-stage1b-approved` (default `False`), staging outputs exclusively on Modal Volume `muat-flagship1-hyper-decoder` (`0` public HF uploads!).
- **Exact Worst-Case Reservation:** `6` `L4` (`24 GB` VRAM) invocations $\times$ `(3,600s + 30.0s overhead)` at `$1.15/hr` = **`$6.957500 <= $11.00` reserved** (`~$3.40–$5.20` expected metered USD), leaving **`> $4.50` unreserved safety buffer** inside the `$12.00` `flagship1_hyper_decoder` sub-cap:
  - **Wave 1 (`3` parallel `L4` workers via `.map`):**
    * **Shard 0 (`atlas_199_nodes`):** Senses all `199` Stage-1 `<= 2.0B` nodes (`137` full-weight + `36` `INT8`/`NF4`/`INT2` + `26` Stage-1 `LORA`s, `trust_remote_code=False`), `16`-D `ProbeX`/`DSProbe` summaries, continuous-spectrum / QR-pivoted continuous-blend diagnostics, & real pairwise principal angles $\to$ `/vol/flagship1/stage1b/shard0_atlas.pt`.
    * **Shard 1 (`vision_bert_sub1b_prep_and_anchors`):** Firewalls 4-role splits, extracts Vision + `BERT` + `0.5B`/`0.6B` `M2` targets, Regime A/B frames, & `D_kl` caches, and evaluates Sub-1B Tier-2 LLM anchors (`640` items) + `7` Vision anchors (`256 x 3` images + `15` corruptions) $\to$ `/vol/flagship1/stage1b/shard1_sub1b_vis.pt`.
    * **Shard 2 (`1b_to_1_78b_prep_and_anchors`):** Extracts `1.5B` `Qwen2.5-1.5B-Instruct` + `Coder`/`Math`/`R1-Distill` (`196`-matrix trunk) `M2` targets, Regime A frame, & `D_kl` teacher caches + `Qwen3-1.7B` & `Llama-3.2-1B-Instruct` Regime B Behavioral-Jacobian frames, and evaluates all `1B–1.78B` Tier-2 LLM anchors (`640` items) $\to$ `/vol/flagship1/stage1b/shard2_1b_1_7b.pt`.
  - **Wave 2 (`1` `L4` worker after `.reload()`):**
    * **Shard 3 (`train_unified_hyper_tangent_and_stage_checkpoints`):** Trains **ONE single Unified `Hyper-TANGENT` checkpoint** (`/vol/flagship1/checkpoints/unified_hyper_tangent_v1.pt`, `basis_k=48, lora_rank=16, hidden_dim=192`) + `Ablations 1–3` with `INT8`-subject behavioral forward-KL on `D_kl_train`, selects generalist $z^*$ strictly on `D_kl_val` (`0` `D_eval_benchmark` access!), and stages standalone `BF16` `model.safetensors` + `config.json` + tokenizer (`0` PEFT dependency, `0` public HF uploads!) and `INT8` QLoRA-stable artifacts onto `/vol/flagship1/checkpoints/`.
  - **Wave 3 (`2` parallel `L4` workers via `.map` after `.reload()`):**
    * **Shard 4 (`eval_vision_and_sub1b_decoded_and_baselines`):** Reloads standalone `BF16` `0.5B` & `0.6B` `model.safetensors` via `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=False)` (`0` PEFT imports!) and evaluates Vision 3-Domain/15-C & `0.5B`/`0.6B` Regime A + Regime B + `Ablations 1–3` + `Task Arithmetic`/`TIES`/`DARE-TIES`/`Naive Factor Avg` $\to$ `/vol/flagship1/stage1b/shard4_eval.json`.
    * **Shard 5 (`eval_1_5b_1_7b_decoded_and_lofo_atlas`):** Reloads standalone `BF16` `1.5B`, `1.7B`, & `1B` `model.safetensors` (`0` PEFT imports!), evaluates `1.5B` Regime A + `Qwen3-1.7B`/`Llama-3.2-1B-Instruct` Regime B on the `640`-item 4-Pillar AA-Mirror Index, runs fold-standardized `LOFO` validation, and exports `/vol/flagship1/artifacts/muat_hf_atlas.json` (`199` Stage-1 + `45` Stage-2 slots = `244` nodes) $\to$ `/vol/flagship1/stage1b/shard5_eval.json`, aggregated locally into deterministic `flagship1_stage1_results_v1_2.json` and `FLAGSHIP1_STAGE1_REPORT.md` (`render_and_verify_flagship1_stage1_report`).

### 7.2 Stage 2 Evidence-Gated `4B / 7B / 8B` Frontier Crown Scale-Up Proposal (`$0.00` Stage-1 Spend, For Max's Post-Stage-1 Review)

Upon completing Stage 1B and reviewing empirical 4-Pillar AA-Mirror gains + `MUAT-Atlas` held-out-family $R^2$ with Max, the exact same `8B`-ready `Hyper-TANGENT` and `MUAT-Atlas` codebase scales directly to the **`8B` Frontier Crown Weight Class** (`Qwen3-8B`, `DeepSeek-R1-Distill-Llama-8B`, `Llama-3.1-8B-Instruct`, `Qwen2.5-7B` Specialist Quartet, `DeepSeek-R1-Distill-Qwen-7B`, `Falcon3-7B`, `OLMo-2-7B`) under two turnkey Modal options:

| Stage-2 Execution Option | Modal GPU Fleet | Decorated Timeout | Worst-Case Reserved USD | Expected Metered USD | Scope & `$50` Cap Fit |
|---|---|---|---|---|---|
| **Option A (Zero Cap Increase — Fits Inside Remaining `~$9.26` of Existing `$50.00` Cap)** | `3 x A100-80GB` (`$2.90/hr`) | `3,600s` (`+30s`) | **`$8.772500`** | **`~$5.80–$7.20`** | Embeds all `30` Stage-2 frontier checkpoints + `15` Stage-2 `LORA`s (`45` Stage-2 nodes) into `muat_hf_atlas.json` (`244` total nodes), trains `7B–8B` full-weight specialist `Hyper-TANGENT` projection (`Qwen2.5-7B` Quartet + `R1-Qwen-7B` + `R1-Llama-8B` + `Qwen3-8B`), and exports standalone `BF16` **`MUAT-8B`** + `INT8` QLoRA-8B evaluated on the 4-Pillar AA-Mirror Index. |
| **Option B (Expanded `H100` `8B` Frontier Sprint — If Max Authorizes `+$5` Stage-2 Envelope)** | `4 x H100-80GB` (`$4.35/hr`) | `2,700s` (`+30s`) | **`$13.195000`** | **`~$7.80–$9.60`** | Full `244`-node `MUAT-Atlas` (`199` Stage-1 + `45` Stage-2) + complete `4B` (`Qwen3-4B`) and `7B/8B` (`Qwen3-8B`, `Llama-3.1-8B`, `Qwen2.5-7B`) multi-family ablation & merging matrix (`Task Arithmetic`, `TIES`, `DARE-TIES`, cross-family zero-shot `7B -> Qwen3-8B` decode) at `2x` FlashAttention/FP8 throughput. |
