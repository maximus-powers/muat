# Prospective Preregistration & Unified Flagship 1 Specification (`v1.3`): Co-Headline `MUAT-Atlas` ($\Phi$ Open-Model Behavioral Encoder) & `Hyper-TANGENT` ($\Psi$ Multi-Modal, Multi-Scale Behavioral Hyper-Decoder)

- **Study & Phase:** **Flagship 1 · Phase 1A + Production-Hardened Stage-1B Pipeline (`v1.3` Pre-GPU Remediation Bundle · `Off-Pi Modal CPU Preflight, Live Isolated CPU Code Judge Smoke Check, F1..F10 <1s Falsifiers, Items 1..8 Unit Tests & End-to-End CPU Dry-Run` · `0` GPU Runs Dispatched · Stage-1B 3-Wave `6 x L4 + 2 x Isolated CPU Judge` Execution AST-Gated Behind `--confirm-astra-flagship1-stage1b-approved --authoritative-reservation-entry-id <id>`, Default `False`)**
- **Frozen Phase 1A Census (`244` Total Atlas Nodes = `199` Stage-1 Active `<= 2.0B` + `45` Stage-2 Evidence-Gated `3B–8B`):** [flagship1_phase1a_census.json](flagship1_phase1a_census.json) · **SHA-256:** `c4726c2b56df1bb4b0350a17f89b4b7568795de3e35ff0f60bcf88cb91cd92b4` *(preserved byte-for-byte untouched)*
- **Phase 1A + Stage-1B Manifest (`v1.3`):** [flagship1_phase1a_manifest_v1_3.json](flagship1_phase1a_manifest_v1_3.json) *(historical `v1.2` manifest [flagship1_phase1a_manifest_v1_2.json](flagship1_phase1a_manifest_v1_2.json) preserved byte-for-byte at `8820a02f8895a5902d46fc1019aa7c69794dc78ac2e3c80c87c7282c4ba93980`; historical `v1.1` manifest [flagship1_phase1a_manifest_v1_1.json](flagship1_phase1a_manifest_v1_1.json) preserved byte-for-byte at `c66d643617333cc4afa3adf0cac12345ed9cccd476f90e89f72894648cbd43b9`; historical `v1.0` manifest [flagship1_phase1a_manifest_v1.json](flagship1_phase1a_manifest_v1.json) preserved byte-for-byte at `94ff1e7831ba285df7ee0b12b8905df86cbc4a89cf603d54245dac9720f3ce07`)*
- **CPU Falsifier & Preflight Receipt (`v1.3`):** [flagship1_phase1a_falsifier_receipt_v1_3.json](flagship1_phase1a_falsifier_receipt_v1_3.json) *(historical `v1.2` receipt [flagship1_phase1a_falsifier_receipt_v1_2.json](flagship1_phase1a_falsifier_receipt_v1_2.json) preserved byte-for-byte at `b2b305932938a880388dfbba540c5d4d39aa7740e1b6aac15802c07b06ba5b45`; historical `v1.1` receipt [flagship1_phase1a_falsifier_receipt_v1_1.json](flagship1_phase1a_falsifier_receipt_v1_1.json) preserved byte-for-byte at `85269f0c3af166a224edc63295d08656b401caf2e823c64f51a99e674c78d61a`; historical `v1.0` receipt [flagship1_phase1a_falsifier_receipt_v1.json](flagship1_phase1a_falsifier_receipt_v1.json) preserved byte-for-byte at `734b574fd8416f4e0cff8ba93f9bf2a3c0565027bba2db80ef4e091401fb2c52`)*
- **Implementation & Test Suite:**
  - Unified Co-Headline Engine: [hyper_tangent_flagship1.py](../../model_zoo/muat_lib/hyper_tangent_flagship1.py)
  - Unit, `<1s` `F1..F10` Falsifier, `Items 1..8` Production-Path Tests, & End-to-End Stage-1B CPU Dry-Run Tests: [test_hyper_tangent_flagship1.py](../../model_zoo/muat_lib/tests/test_hyper_tangent_flagship1.py)
  - Off-Pi Modal Driver: [modal_flagship1_hyper_decoder.py](../scripts/modal_flagship1_hyper_decoder.py)
- **Budget, Parameter Ceilings, & Human Publication Gate:**
  - **Study Ledger Key:** `flagship1_hyper_decoder` (**`$12.00` total sub-cap** inside the **`$50.00` global project cap**).
  - **Reconciled Phase 1A CPU & Review Ledger + Stage-1B Worst-Case Reservation:**
    * Reconciled 18-app Phase-1A CPU baseline (`v1.0` + `v1.1` + Neon audits + `v1.2` preflights): **`$0.070347` provider-settled / `$0.511871` conservative** (`0` GPUs),
    * Astra `v1.2` independent CPU review (`ap-At2wGPPvh0nbRuggTJLlNS`): **`$0.072716` provider-settled / `$0.250000` reserved** (`$0.143063` cumulative settled / `$0.761871` conservative prior to `v1.3`),
    * `v1.3` off-Pi Modal CPU preflight (`cpu=4.0`, `timeout=360s`, `$0.043333` reserved) + live isolated CPU code judge smoke check (`cpu=2.0`, `timeout=600s`, `$0.070000` reserved, `block_network=True, secrets=[], volumes={}`): **`$0.113333` combined worst-case reserved** (`~$0.015` metered; cumulative Phase-1A `< $1.05` CPU ceiling),
    * **Stage-1B Pre-Bound Authoritative Worst-Case Reservation (`--authoritative-reservation-entry-id`):** `6 x L4` (`6 * (3600 + 30) / 3600 * $1.15 = $6.957500`) + `2 x Isolated CPU Code Judge` (`2 * (600 + 30) / 3600 * $0.40 = $0.140000`) = **`$7.097500 <= $11.00` total Stage-1B worst-case reserved**, keeping cumulative conservative study commitment (`~$0.78 + $7.097500 = ~$7.88`) strictly **`<= $12.00` `flagship1_hyper_decoder` sub-cap** (`> $4.00` unreserved safety buffer) and inside the **`$50.00` global project cap**.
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
| Vision | `vit_deit` | `google/vit-base-patch16-224` | `3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3` | `86,567,656` | `H=768, L=12` (`68x` Vision Top / Regime-A Origin) | `apache-2.0` |
| Vision | `vit_deit` | `ISxOdin/vit-base-oxford-iiit-pets` | `6fcb4ce433d4b43a19bd9b4d2d906b2646858d45` | `85,827,109` | `H=768, L=12` (Same-Trunk ViT-Base Specialist 1) | `apache-2.0` |
| Vision | `vit_deit` | `sharmajai901/UL_base_classification` | `88ecbeb415b195b7610578d3560e5947fa9f5e7a` | `85,801,732` | `H=768, L=12` (Same-Trunk ViT-Base Specialist 2) | `apache-2.0` |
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

1. **LLM Pillar 1 — Executable Coding (`25%` Pillar Weight Across `3 x 64 = 192` Items):**
   - `LiveCodeBench-PublicIO-64`: `livecodebench/code_generation_lite` (`sha = 0fe84c3912ea0c4d4a78037083943e8f0c4dd505`, `test`, all non-empty `(input, output)` `public_test_cases` parsed and required to pass, `min_test_cases_per_item >= 1`),
   - `HumanEval-OfficialCheck-64`: `evalplus/humanevalplus` (`sha = d32357cf319e50e9c8d8dab5ea876c72b0fd321b`, `test`, official `test` + `check(entry_point)` assertion suite),
   - `MBPP-TestList-64`: `evalplus/mbppplus` (`sha = b2d74c91837c3f2a20c1299ae98133cbe7cfa077`, `test`, full `test_list` + `challenge_test_list` assertions, `min_test_cases_per_item >= 1`).
   - **Credential-Free, Network-Blocked, Volume-Free Isolated CPU Code Judge (`Item 5`):** Zero model-generated Python ever executes inside token- or volume-bearing GPU workers (`0` calls AST-verified). All coding candidates are graded exclusively inside `run_flagship1_isolated_cpu_code_judge_remote` (`gpu=None, block_network=True, secrets=[], volumes={}`) with scrubbed child environment (`PYTHONNOUSERSITE=1`), POSIX `RLIMIT_AS` / `RLIMIT_CPU` / `RLIMIT_FSIZE` / `RLIMIT_NPROC`, process-group `SIGKILL` cleanup, and fail-closed harness validation (`"pass"` guaranteed to score `0.0`).
2. **LLM Pillar 2 — Science & Math Reasoning (`25%`):**
   - `Idavidrein/gpqa` (`gpqa_diamond`, `sha = 83022cefff930aea54f654c0b282e74b9eeda5c6`) was tested FIRST with `zeno-hf-token` and confirmed gated (`gated = true` manual approval required on HF Hub);
   - Primary ungated Parquet graduate-science benchmark **`TIGER-Lab/TheoremQA`** (`sha = a340b1782960a712843aae3ed25f1e013cc008a5`, `test`) + **`HuggingFaceH4/MATH-500`** (`sha = 6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be`, `test`) + **`openai/gsm8k`** (`sha = 740312add88f781978c0658806c59bc2815b9866`, `test` for `<1B` rungs).
3. **LLM Pillar 3 — General Knowledge & Accuracy (`25%`):**
   - **`TIGER-Lab/MMLU-Pro`** (`10`-choice `A..J`, `sha = b189ec765aa7ed75c8acfea42df31fdae71f97be`, `test`) + **`allenai/ai2_arc`** (`ARC-Challenge` `4`-choice, `sha = 210d026faf9955653af8916fad021475a3f00453`, `test`).
4. **LLM Pillar 4 — Knowledge Work & Instruction Following (`25%` Pillar Weight Across `2 x 64 = 128` Items):**
   - **`IFEval-64`** (`google/IFEval`, `sha = 966cd89545d6b6acfd7638bc708b98261ca58e84`, `train`, filtered strictly to items where `100%` of `instruction_id_list` belong to the `25` explicitly implemented fail-closed rules in `SUPPORTED_IFEVAL_INSTRUCTION_IDS`, including `language:response_language` verified via `langdetect>=1.0.9` + script/function-word fallback; unrecognized rules raise `ValueError`) + **`BBH-64`** (`SaylorTwift/bbh`, `sha = b5306be6f827cfafbb545ff5a51f96916029b0fd`, `test`, graded with strict token/number/option boundaries so `"Answer: 12"` or `"-2"` never false-matches `"2"`).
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

## 4. Co-Headline 1 Architecture (`v1.3`): Tokenizer-Invariant `MUAT-Atlas` ($\Phi$), Distinct Weight-Space Baselines, & `muat_hf_atlas.json`

1. **Tokenizer-Invariant `256`-Probe Keyed `MUAT-Atlas` Protocol & Fail-Closed `199`-Node Reconciliation:**
   - **Disjoint Synthetic Keyed Probe Suites (`P_enc`, Sensing ONLY):** `build_disjoint_keyed_text_probe_suite()` (`64 x 4` axes) and `build_disjoint_keyed_vision_probe_suite()` (`86 + 85 + 85`), verified with **`0` overlaps** against all 10 AA-Mirror and 3 Vision benchmarks.
   - **Deterministic Masked-Encoder Loading (`Item 3.1`):** `load_deterministic_masked_encoder_subject` loads `*ForSequenceClassification` checkpoints with their exact saved `[B, C]` classification head, `*ForMaskedLM` checkpoints with their saved MLM head, and headless `*Model` / `ElectraModel` checkpoints via `AutoModel` with a parameter-free masked L2-cosine readout (`0` random head initialization, `max_logit_drift == 0.0` across reloads).
   - **Scheduled-vs-Sensed Reconciliation & Non-Zero PEFT LoRA Audit (`Items 1.2–1.3`):** `reconcile_scheduled_vs_sensed_atlas_nodes` accounts for all `199` scheduled Stage-1 nodes (`>= 95%` measured coverage, `100%` mandatory anchor/training/trajectory nodes), and `apply_and_audit_peft_lora_on_subject` enforces `applied_pair_count > 0` and `total_weight_delta_fro_norm > 0` on every measured LoRA node.
   - **Exact Hierarchical 4-Pillar (`0.25 x 4`) Paired Bootstrap (`Item 4.1`):** `compute_hierarchical_aa_mirror_bootstrap` resamples item indices with replacement inside each of the `10` sub-benchmarks ($n_s = 64$), averages sub-benchmarks within each pillar (`3, 3, 2, 2`), and weights pillars equally (`0.25 x 4`) with paired arm $\Delta I^{(b)}$ and exported `item_ids` / `per_item_scores`.
2. **Five Built-In Interpretability, Continuous-Spectrum, & Forensics Modules (`hyper_tangent_flagship1.py`):**
   - **Fold-Standardized `LOFO` Linear Geometry Against Two Distinct Weight-Space Baselines (`Item 6.1`):** Compares `MUAT-Atlas z` (`10`-D) head-to-head against **`ProbeX` (`extract_probex_spectral_features`, `16`-D spectral SVD singular-value decay, energy shares, & stable rank)**, **`DSProbe` (`extract_dsprobe_neuron_moment_features`, `16`-D DeepSets permutation-invariant neuron row/column $L_1/L_2/L_\infty$ ratios, skewness/kurtosis, & inter-neuron cosine dispersion)**, their **`32`-D non-duplicated concatenation (`probex_dsprobe_combined`)**, $\log_{10}(N_{\text{params}})$, and training-fold chance baselines (`0` test-fold leakage).
   - **Synthetic Simplex Inverse-Problem $R^2$ vs. Measured Real-Model Sub-Packet Transfer $R^2$ (`Item 6.2`):** `analyze_continuous_spectrum_and_qr_probe_leverage` reports both `"synthetic_simplex_inverse_problem_r2"` and leave-one-model-out `"measured_real_model_subpacket_transfer_r2"` across $P_{\text{sub}} \in \{16, 32, 64, 128\}$.
   - **Same-Size Post-Training Shifts vs. Cross-Scale Contrasts (`Item 6.3`):** `partition_and_analyze_capability_shift_geometries` computes `same_size_post_training_geometries` strictly over same-size, same-trunk trees (`Qwen2.5-1.5B`, `Qwen2.5-1.5B-Instruct`, `Qwen2.5-0.5B`, `Qwen3-0.6B-Base -> 0.6B`, `Qwen3-1.7B-Base -> 1.7B`, `SmolLM2-1.7B -> 1.7B-Instruct`) while isolating cross-size comparisons (`Qwen3-0.6B-Base -> 1.7B`, `Qwen2.5-0.5B -> 1.5B`) in `cross_scale_size_and_training_contrasts`.
   - **Zero-Label Model Forensics & Canonical Atlas Exporter (`muat_hf_atlas.json`):** Exports `199` Stage-1 nodes + `45` Stage-2 metadata-only frontier slots (`244` total nodes).

---

## 5. Co-Headline 2 Architecture (`v1.3`): Two-Regime Tangent Framing, 3-Modality Masked Forward-KL, Width/Objective-Matched `Ablation 3`, & Streaming `BF16`/`INT8` Deployment

1. **ONE Unified `Hyper-TANGENT` Checkpoint + Unconfounded `1:1` Matched `Ablation 3` (`Item 6.4`):**
   - Primary `HyperTangentUnifiedDecoder` (`basis_k=48, lora_rank=16, hidden_dim=192`) and `Ablation 3` (`SingleModalityHyperDecoderBank`, `ablation3_hidden_dim=192`) share identical per-forward active parameter counts (`active_forward_param_ratio == 1.0`, `3.0x` stored bank params), identical `kl_weight = 0.30`, and identical step budgets, with `int8_kl_bundle` forward-KL supervision active across **all 3 modalities (`Vision`, `BERT`, `Causal LLM`)**.
2. **Two Explicitly Separated Tangent Framing Regimes & Exact `attention_mask` Threading (`Item 3.2`):**
   - **Regime A (`extract_trained_backbone_skill_tangent_frame`):** Trained-backbone skill-tangent dictionary across verified same-trunk pairs in `STAGE1B_TRAINING_AND_REGIME_B_REPOS` (`google/vit-base-patch16-224` $\to$ `{ISxOdin/vit-base-oxford-iiit-pets, sharmajai901/UL_base_classification}`, `google/bert_uncased_L-4_H-128_A-2` $\to$ `{MNLI, MASSIVE}` with `PinnedHeadSequenceClassifierWrapper`, `Qwen2.5-0.5B-Instruct` $\to$ `Coder-0.5B`, `Qwen2.5-1.5B-Instruct` $\to$ `{Coder-1.5B, Math-1.5B, R1-Distill-1.5B}`).
   - **Regime B (`extract_zero_shot_behavioral_jacobian_frame`):** Zero-shot unseen-architecture transfer on `Qwen3-0.6B`, `Qwen3-1.7B`, and `Llama-3.2-1B-Instruct` (`0` target specialists) using `compute_masked_causal_jacobian_loss` (`labels[attention_mask == 0] = -100`), with `attention_mask` threaded end-to-end through teacher extraction, student forward-KL, and `D_kl_val` $z^*$ selection (`max_logit_drift < 1e-12` in FP64 between padded and unpadded sequences).
3. **Physical & Temporal Four-Role Isolation & Streaming `BF16`/`INT8` Evaluation (`Items 2, 7`):**
   - Active `EvalSplitAccessGuard(forbid_eval_access=True)` blocks all `D_eval` / `"test"` split access throughout Wave 1 (`Shards 0–2`) and Wave 2 (`Shard 3`). All dataset loads bind exact 40-char `PINNED_STAGE1B_DATASET_REVISIONS` (`0` split fallback), `fit_only/fit_splits.pt` and `eval_only/eval_splits.pt` recompute SHA-256 on every read, Vision readout heads derive `num_classes` and `train_label_to_idx` 100% from `D_kl_train`, and Wave 2 seals `pre_eval_freeze_manifest.json` (`0` held-out scores on disk) before Wave 3 touches `D_eval`.
   - `1.0B–1.78B` Causal LLMs load in native `torch.bfloat16` (`~3.1–3.55 GB`) inside `32 GiB` RAM workers (`memory=32768`), and `iter_subject_precision_variants_streaming` yields precision variants one at a time using factored `O(r(d_out + d_in))` `UnmergedQuantizedAdapterLinear`/`Conv2d` (`int8_execution_mode = "dequantized_bf16_simulation_exact_int8_grid"`, peak co-resident model storage **`<= 6.69 GiB <= 8.0 GiB`** at `1.78B`).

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

## 7. Stage 1B Temporally Isolated 3-Wave `6 x L4 + 2 x Isolated CPU Judge` Execution Plan (`$7.097500 <= $11.00` Reserved) & Stage 2 `8B` Scale-Up Proposal

### 7.1 Temporally Isolated 3-Wave `6 x L4 + 2 x CPU Judge` Stage-1B Execution DAG (Inside `$12.00` Sub-Cap & `$50.00` Global Cap)

- **AST-Enforced Gate & Single-Writer Pre-Bound Ledger Handshake (`Item 8`):** Held strictly behind `--mode phase1b-stage1-gpu --confirm-astra-flagship1-stage1b-approved --authoritative-reservation-entry-id <entry_id>` (default `False`), pre-validating every referenced repo against `flagship1_phase1a_manifest_v1_3.json` before touching GPUs, verifying `status == "RESERVED"` and `reserved_upper_bound_usd >= $7.097500` in the authoritative shared billing registry, atomically binding the live Modal `app.app_id`, and staging outputs exclusively on Modal Volume `muat-flagship1-hyper-decoder` (`0` public HF uploads!).
- **Exact Worst-Case Reservation:** `6` `L4` (`24 GB` VRAM, `32 GiB` host RAM) invocations $\times$ `(3,600s + 30.0s)` at `$1.15/hr` (`$6.957500`) + `2` isolated `block_network=True, secrets=[], volumes={}` CPU Code Judge invocations $\times$ `(600s + 30.0s)` at `$0.40/hr` (`$0.140000`) = **`$7.097500 <= $11.00` reserved** (`~$3.55–$5.35` expected metered USD, all 6 shards estimated `~1,050s–1,920s <= 3,600s` timeout), leaving **`> $4.00` unreserved safety buffer** inside the `$12.00` `flagship1_hyper_decoder` sub-cap:
  - **Wave 1 (`3` parallel `L4` workers via `.map` — Active `EvalSplitAccessGuard(forbid_eval_access=True)`, `0` `D_eval` Access!):**
    * **Shard 0 (`atlas_199_nodes`):** Senses & reconciles all `199` Stage-1 `<= 2.0B` nodes (`>= 95%` coverage, `100%` mandatory nodes, non-zero audited PEFT `LORA`s), distinct `16`-D `ProbeX` spectral SVD + `16`-D `DSProbe` neuron-moment features, synthetic + measured real-model QR transfer $R^2$, and separated same-size post-training geometries vs. cross-scale contrasts $\to$ `/vol/flagship1/stage1b/shard0_atlas.pt`.
    * **Shard 1 (`vision_bert_sub1b_fit_prep_only`):** Builds hash-verified `fit_only/fit_splits.pt` at pinned 40-char dataset SHAs (`0` `"test"` split access!), extracts Vision (`vit-base` $\to$ `oxford-iiit-pets` & `UL_base`) + `BERT` (`L-4` $\to$ `MNLI` & `MASSIVE`) + `0.5B` (`0.5B-Instruct` $\to$ `Coder-0.5B`) `M2` targets, masked `D_kl_train`/`D_kl_val` teacher probability caches across **all 3 modalities**, & masked `Qwen3-0.6B` Regime-B Behavioral-Jacobian frames $\to$ `/vol/flagship1/stage1b/shard1_sub1b_vis.pt`.
    * **Shard 2 (`1b_to_1_78b_fit_prep_only`):** Extracts `1.5B` `Qwen2.5-1.5B-Instruct` + `Coder`/`Math`/`R1-Distill` (`196`-matrix trunk) `M2` targets & masked `D_kl_train`/`D_kl_val` teacher caches + masked `Qwen3-1.7B` & `Llama-3.2-1B-Instruct` Regime-B Behavioral-Jacobian frames (`0` `D_eval` access!) $\to$ `/vol/flagship1/stage1b/shard2_1b_1_7b.pt`.
  - **Wave 2 (`1` `L4` worker after `.reload()` — Active `EvalSplitAccessGuard(forbid_eval_access=True)`, Seals `pre_eval_freeze_manifest.json`!):**
    * **Shard 3 (`train_unified_hyper_tangent_and_seal_pre_eval_freeze`):** Trains Unified `Hyper-TANGENT` (`hidden_dim=192`) + width/objective-matched `Ablations 1–3` (`ablation3_hidden_dim=192, kl_weight=0.30` across Vision, BERT, & Causal LLM), selects generalist $z^*$ strictly on masked `D_kl_val`, freezes `D_kl_train`-only Vision linear readout heads, stages standalone `BF16` `model.safetensors`, and seals `/vol/flagship1/stage1b/pre_eval_freeze_manifest.json` (`0` held-out scores exist on disk!).
  - **Wave 3 (`2` parallel `L4` workers + `2` Isolated Credential-Free CPU Code Judges — Post-Freeze Evaluation ONLY):**
    * **Shard 4 + Isolated CPU Judge #1 (`post_freeze_eval_vision_and_sub1b_anchors_and_arms`):** Verifies `pre_eval_freeze_manifest.json`, builds hash-verified `eval_only/eval_splits.pt`, scores Tier-2 Vision & Sub-1B LLM anchors + Vision & `0.5B`/`0.6B` standalone `BF16` (`0` PEFT!), streaming `INT8`, & ablation arms (raw coding completions only on GPU; Python grading exclusively in Isolated CPU Judge #1).
    * **Shard 5 + Isolated CPU Judge #2 (`post_freeze_eval_1b_1_78b_anchors_and_arms`):** Verifies `pre_eval_freeze_manifest.json`, scores Tier-2 `1B–1.78B` LLM anchors + `1.5B`/`1.7B`/`Llama-1B` standalone `BF16`, streaming `INT8` (`<= 6.69 GiB` peak), ablation, & merging arms, grades coding completions in Isolated CPU Judge #2, and emits hierarchical `0.25 x 4` paired bootstraps, fold-standardized `LOFO` tables, `muat_hf_atlas.json`, `flagship1_stage1_results_v1_3.json`, and cell-verified `FLAGSHIP1_STAGE1_REPORT.md`.

### 7.2 Stage 2 Evidence-Gated `4B / 7B / 8B` Frontier Crown Scale-Up Proposal (`$0.00` Stage-1 Spend, For Max's Post-Stage-1 Review)

Upon completing Stage 1B and reviewing empirical 4-Pillar AA-Mirror gains + `MUAT-Atlas` held-out-family $R^2$ with Max, the exact same `8B`-ready `Hyper-TANGENT` and `MUAT-Atlas` codebase scales directly to the **`8B` Frontier Crown Weight Class** (`Qwen3-8B`, `DeepSeek-R1-Distill-Llama-8B`, `Llama-3.1-8B-Instruct`, `Qwen2.5-7B` Specialist Quartet, `DeepSeek-R1-Distill-Qwen-7B`, `Falcon3-7B`, `OLMo-2-7B`) under two turnkey Modal options:

| Stage-2 Execution Option | Modal GPU Fleet | Decorated Timeout | Worst-Case Reserved USD | Expected Metered USD | Scope & `$50` Cap Fit |
|---|---|---|---|---|---|
| **Option A (Zero Cap Increase — Fits Inside Remaining `~$9.26` of Existing `$50.00` Cap)** | `3 x A100-80GB` (`$2.90/hr`) | `3,600s` (`+30s`) | **`$8.772500`** | **`~$5.80–$7.20`** | Embeds all `30` Stage-2 frontier checkpoints + `15` Stage-2 `LORA`s (`45` Stage-2 nodes) into `muat_hf_atlas.json` (`244` total nodes), trains `7B–8B` full-weight specialist `Hyper-TANGENT` projection (`Qwen2.5-7B` Quartet + `R1-Qwen-7B` + `R1-Llama-8B` + `Qwen3-8B`), and exports standalone `BF16` **`MUAT-8B`** + `INT8` QLoRA-8B evaluated on the 4-Pillar AA-Mirror Index. |
| **Option B (Expanded `H100` `8B` Frontier Sprint — If Max Authorizes `+$5` Stage-2 Envelope)** | `4 x H100-80GB` (`$4.35/hr`) | `2,700s` (`+30s`) | **`$13.195000`** | **`~$7.80–$9.60`** | Full `244`-node `MUAT-Atlas` (`199` Stage-1 + `45` Stage-2) + complete `4B` (`Qwen3-4B`) and `7B/8B` (`Qwen3-8B`, `Llama-3.1-8B`, `Qwen2.5-7B`) multi-family ablation & merging matrix (`Task Arithmetic`, `TIES`, `DARE-TIES`, cross-family zero-shot `7B -> Qwen3-8B` decode) at `2x` FlashAttention/FP8 throughput. |
