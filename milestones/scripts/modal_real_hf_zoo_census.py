"""Off-Pi Modal CPU Hugging Face Hub Real-Tree Discovery & Feasibility Census (< $0.10).

Inventories real open-weight parent models and verified community fine-tunings / PEFT
adapters across all six `Size x Modality` cells:
  - Size Buckets (strictly <= 10,000,000 unique storage parameters, including heads & embeddings):
      * Bucket A: `100K_to_1M`   (`100,000 <= unique_params <= 1,000,000`)
      * Bucket B: `1M_to_5M`     (`1,000,000 < unique_params <= 5,000,000`)
      * Bucket C: `5M_to_10M`    (`5,000,000 < unique_params <= 10,000,000`)
  - Modalities: `vision`, `text`

Enforces:
1. Strict off-Pi execution: 0 bytes of HF checkpoints or datasets ever touch `agents.zeno`;
   all inspection runs inside an ephemeral Modal CPU container and returns compact JSON.
2. Exact unique parameter counting BEFORE binning: loads real `safetensors` / PyTorch
   state dicts + instantiated `transformers` / `timm` configs where supported, counting
   tied tensor storage ONCE and including full token/position embeddings, norms, and
   task/LM heads. Explicitly verifies and logs >10M exclusions (e.g., `TinyStories-8M`,
   `prajjwal1/bert-mini`).
3. Genuine fine-tuning verification: pins immutable 40-char parent & child revisions,
   filters out dummy/random unit-test fixtures, quantizations, merges, and byte-identical
   format conversions, verifies PEFT/LoRA adapters trace to the exact loaded parent
   shapes, and measures `backbone_rel_l2_delta` + `backbone_mean_cosine` + SHA-256 digests.
4. Explicit architecture family taxonomy (`architecture_family_rule`): width/depth/seed
   variants of one topology count as ONE architecture family (supporting within-family
   size contrasts), while genuinely distinct topologies in the same `Size x Modality`
   cell support within-size architecture contrasts.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

import modal

_THIS_FILE = Path(__file__).resolve()
REPO_ROOT = (
    _THIS_FILE.parents[2]
    if len(_THIS_FILE.parents) > 2 and (_THIS_FILE.parents[2] / "milestones").exists()
    else Path("/workspace/muat")
)

HARD_UNIQUE_PARAM_CEILING = 10_000_000
MIN_UNIQUE_PARAM_FLOOR = 100_000
CENSUS_CPU_TIMEOUT_SEC = 300
CENSUS_SOFT_BUDGET_SEC = 225.0
CENSUS_CPU_RATE_USD_PER_HR = 0.40
CENSUS_STUDY_ID = "real_zoo_census"
CENSUS_STUDY_SUBCAP_USD = 0.35

ARCHITECTURE_FAMILY_RULE = (
    "Models are grouped into macro architecture families by operator topology "
    "(e.g., vision: pure patch ViT/DeiT, hybrid Conv-Transformer MobileViT/EdgeNeXt/LeViT, "
    "modern 7x7 depthwise ConvNeXt/ConvNeXtV2, inverted-bottleneck MBConv MobileNet/EfficientNet, "
    "classical residual/fire ResNet/SqueezeNet/ShuffleNet; text: bidirectional masked encoder "
    "BERT/RoBERTa, factorized/discriminator encoder ALBERT/ELECTRA/MobileBERT, autoregressive "
    "causal decoder GPT-Neo/GPT-2/Llama/Qwen/OPT, encoder-decoder T5/BART, state-space/recurrent "
    "Mamba/RWKV). Different parameter scales, widths, depths, or pretraining seeds of the same "
    "topology count as ONE architecture family."
)

# Explicit mapping from HF `model_type` / timm arch prefix -> (modality, family_id, family_label)
MODEL_TYPE_TO_FAMILY: dict[str, tuple[str, str, str]] = {
    # Vision families
    "vit": ("vision", "V_patch_vit", "Pure Patch Vision Transformer (ViT/DeiT)"),
    "deit": ("vision", "V_patch_vit", "Pure Patch Vision Transformer (ViT/DeiT)"),
    "swin": ("vision", "V_hier_swin_vit", "Hierarchical Windowed ViT (Swin)"),
    "swinv2": ("vision", "V_hier_swin_vit", "Hierarchical Windowed ViT (Swin)"),
    "cvt": ("vision", "V_hybrid_conv_vit", "Hybrid Conv-Transformer (MobileViT/LeViT/CvT)"),
    "mobilevit": ("vision", "V_hybrid_conv_vit", "Hybrid Conv-Transformer (MobileViT/LeViT/CvT)"),
    "mobilevitv2": ("vision", "V_hybrid_conv_vit", "Hybrid Conv-Transformer (MobileViT/LeViT/CvT)"),
    "levit": ("vision", "V_hybrid_conv_vit", "Hybrid Conv-Transformer (MobileViT/LeViT/CvT)"),
    "edgenext": ("vision", "V_hybrid_conv_vit", "Hybrid Conv-Transformer (MobileViT/LeViT/CvT)"),
    "convnext": ("vision", "V_modern_convnext", "Modern Depthwise-7x7 ConvNet (ConvNeXt/V2)"),
    "convnextv2": ("vision", "V_modern_convnext", "Modern Depthwise-7x7 ConvNet (ConvNeXt/V2)"),
    "mobilenet_v1": ("vision", "V_mbconv_mobilenet", "Depthwise/MBConv ConvNet (MobileNet/EfficientNet)"),
    "mobilenet_v2": ("vision", "V_mbconv_mobilenet", "Depthwise/MBConv ConvNet (MobileNet/EfficientNet)"),
    "mobilenet_v3": ("vision", "V_mbconv_mobilenet", "Depthwise/MBConv ConvNet (MobileNet/EfficientNet)"),
    "efficientnet": ("vision", "V_mbconv_mobilenet", "Depthwise/MBConv ConvNet (MobileNet/EfficientNet)"),
    "resnet": ("vision", "V_classical_res_fire_cnn", "Classical Residual/Fire ConvNet (ResNet/SqueezeNet/ShuffleNet)"),
    "regnet": ("vision", "V_classical_res_fire_cnn", "Classical Residual/Fire ConvNet (ResNet/SqueezeNet/ShuffleNet)"),
    "squeezenet": ("vision", "V_classical_res_fire_cnn", "Classical Residual/Fire ConvNet (ResNet/SqueezeNet/ShuffleNet)"),
    "shufflenet_v2": ("vision", "V_classical_res_fire_cnn", "Classical Residual/Fire ConvNet (ResNet/SqueezeNet/ShuffleNet)"),
    "poolformer": ("vision", "V_metaformer_mixer", "Token-Pooling / MLP MetaFormer (PoolFormer/Mixer)"),
    # Text families
    "bert": ("text", "T_bi_encoder_bert", "Bidirectional Masked Encoder (BERT/RoBERTa)"),
    "roberta": ("text", "T_bi_encoder_bert", "Bidirectional Masked Encoder (BERT/RoBERTa)"),
    "distilbert": ("text", "T_bi_encoder_bert", "Bidirectional Masked Encoder (BERT/RoBERTa)"),
    "albert": ("text", "T_factorized_disc_encoder", "Factorized / Discriminator Encoder (ALBERT/ELECTRA)"),
    "electra": ("text", "T_factorized_disc_encoder", "Factorized / Discriminator Encoder (ALBERT/ELECTRA)"),
    "mobilebert": ("text", "T_factorized_disc_encoder", "Factorized / Discriminator Encoder (ALBERT/ELECTRA)"),
    "roformer": ("text", "T_rotary_bi_encoder", "Rotary Bidirectional Encoder (RoFormer/ModernBERT)"),
    "modernbert": ("text", "T_rotary_bi_encoder", "Rotary Bidirectional Encoder (RoFormer/ModernBERT)"),
    "gpt2": ("text", "T_causal_decoder_lm", "Autoregressive Causal Decoder LM (GPT-2/GPT-Neo/Llama/Qwen)"),
    "gpt_neo": ("text", "T_causal_decoder_lm", "Autoregressive Causal Decoder LM (GPT-2/GPT-Neo/Llama/Qwen)"),
    "gptj": ("text", "T_causal_decoder_lm", "Autoregressive Causal Decoder LM (GPT-2/GPT-Neo/Llama/Qwen)"),
    "llama": ("text", "T_causal_decoder_lm", "Autoregressive Causal Decoder LM (GPT-2/GPT-Neo/Llama/Qwen)"),
    "mistral": ("text", "T_causal_decoder_lm", "Autoregressive Causal Decoder LM (GPT-2/GPT-Neo/Llama/Qwen)"),
    "qwen2": ("text", "T_causal_decoder_lm", "Autoregressive Causal Decoder LM (GPT-2/GPT-Neo/Llama/Qwen)"),
    "qwen3": ("text", "T_causal_decoder_lm", "Autoregressive Causal Decoder LM (GPT-2/GPT-Neo/Llama/Qwen)"),
    "opt": ("text", "T_causal_decoder_lm", "Autoregressive Causal Decoder LM (GPT-2/GPT-Neo/Llama/Qwen)"),
    "gemma": ("text", "T_causal_decoder_lm", "Autoregressive Causal Decoder LM (GPT-2/GPT-Neo/Llama/Qwen)"),
    "phi": ("text", "T_causal_decoder_lm", "Autoregressive Causal Decoder LM (GPT-2/GPT-Neo/Llama/Qwen)"),
    "t5": ("text", "T_seq2seq_enc_dec", "Encoder-Decoder Seq2Seq Transformer (T5/BART)"),
    "mt5": ("text", "T_seq2seq_enc_dec", "Encoder-Decoder Seq2Seq Transformer (T5/BART)"),
    "bart": ("text", "T_seq2seq_enc_dec", "Encoder-Decoder Seq2Seq Transformer (T5/BART)"),
    "mamba": ("text", "T_ssm_recurrent_lm", "State-Space / Linear-Recurrent LM (Mamba/RWKV)"),
    "mamba2": ("text", "T_ssm_recurrent_lm", "State-Space / Linear-Recurrent LM (Mamba/RWKV)"),
    "rwkv": ("text", "T_ssm_recurrent_lm", "State-Space / Linear-Recurrent LM (Mamba/RWKV)"),
}

# Seed parent repositories to check (including explicit >10M boundary controls!)
SEED_CANDIDATE_PARENTS: list[str] = [
    # Explicit >10M boundary verification controls (must be caught and excluded!)
    "roneneldan/TinyStories-8M",
    "prajjwal1/bert-mini",
    # Text candidate parents (100K -> 10M)
    "prajjwal1/bert-tiny",
    "google/bert_uncased_L-2_H-128_A-2",
    "google/bert_uncased_L-4_H-128_A-2",
    "google/bert_uncased_L-6_H-128_A-2",
    "google/bert_uncased_L-8_H-128_A-2",
    "google/bert_uncased_L-12_H-128_A-2",
    "google/bert_uncased_L-2_H-256_A-4",
    "roneneldan/TinyStories-1M",
    "roneneldan/TinyStories-3M",
    "arnir0/Tiny-LLM",
    "Maykeye/TinyLLama-v0",
    "google/t5-efficient-tiny",
    "google/electra-small-generator",
    "albert/albert-base-v2",
    # Vision candidate parents (100K -> 10M)
    "apple/mobilevit-xx-small",
    "apple/mobilevit-x-small",
    "apple/mobilevit-small",
    "google/mobilenet_v2_0.35_96",
    "google/mobilenet_v2_0.75_160",
    "google/mobilenet_v2_1.0_224",
    "google/efficientnet-b0",
    "google/efficientnet-b1",
    "facebook/convnextv2-atto-1k-224",
    "facebook/convnextv2-femto-1k-224",
    "facebook/convnextv2-pico-1k-224",
    "WinKawaks/vit-tiny-patch16-224",
    "facebook/deit-tiny-patch16-224",
    "facebook/deit-tiny-distilled-patch16-224",
    "facebook/levit-128S",
    "timm/mobilenetv3_small_050.lamb_in1k",
    "timm/mobilenetv3_small_075.lamb_in1k",
    "timm/mobilenetv3_small_100.lamb_in1k",
    "timm/lcnet_050.ra2_in1k",
    "timm/convnext_atto.d2_in1k",
    "timm/edgenext_xx_small.in1k",
]

DUMMY_OR_TEST_REPO_PATTERNS = re.compile(
    r"(^hf-internal-testing/|^trl-internal-testing/|^peft-internal-testing/"
    r"|^fxmarty/|^sshleifer/tiny-|tiny-random|random-tiny|-random-|dummy|unittest|test-model)",
    re.IGNORECASE,
)

QUANT_OR_MERGE_TAG_PATTERNS = re.compile(
    r"(^gguf$|^awq$|^gptq$|^bnb$|^bitsandbytes$|^quantized$|^merge$|^mergekit$|^mlx$)",
    re.IGNORECASE,
)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "huggingface_hub>=0.26.0",
        "numpy>=1.26.4",
        "peft>=0.13.0",
        "safetensors>=0.4.5",
        "timm>=1.0.11",
        "torch>=2.4.0",
        "transformers>=4.46.0",
    )
    .add_local_dir(
        str(REPO_ROOT / "model_zoo" / "muat_lib"),
        remote_path="/workspace/muat/model_zoo/muat_lib",
        ignore=["**/__pycache__", "**/*.pyc", "**/related_works/**/*.pdf"],
    )
)

app = modal.App("muat-real-hf-zoo-cpu-census", image=image)


def assign_size_bucket(unique_params: int) -> str:
    """Assign strict parameter bucket from verified unique storage count."""
    if unique_params < MIN_UNIQUE_PARAM_FLOOR:
        return "EXCLUDED_UNDER_100K"
    if unique_params <= 1_000_000:
        return "100K_to_1M"
    if unique_params <= 5_000_000:
        return "1M_to_5M"
    if unique_params <= HARD_UNIQUE_PARAM_CEILING:
        return "5M_to_10M"
    return "EXCLUDED_OVER_10M_CAP"


@app.function(
    cpu=4.0,
    memory=16384,
    timeout=CENSUS_CPU_TIMEOUT_SEC,
    secrets=[modal.Secret.from_name("zeno-hf-token")],
)
def run_hf_real_zoo_census_remote(max_children_per_parent: int = 8) -> dict[str, Any]:
    """Discover and tensor-verify real <=10M parent & fine-tuned child trees on HF Hub."""
    import huggingface_hub as hf_hub
    import torch
    from huggingface_hub import HfApi, hf_hub_download
    from safetensors.torch import load_file as load_safetensors_file

    t0 = time.time()
    token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or os.environ.get("HUGGINGFACE_TOKEN")
        or None
    )
    api = HfApi(token=token)

    def infer_family(
        repo_id: str, config: dict[str, Any], tags: list[str]
    ) -> tuple[str, str, str] | None:
        mtype = str(config.get("model_type") or "").strip().lower()
        if mtype in MODEL_TYPE_TO_FAMILY:
            return MODEL_TYPE_TO_FAMILY[mtype]
        arch_str = " ".join(str(x) for x in (config.get("architectures") or [])).lower()
        timm_arch = str(config.get("architecture") or "").lower()
        probe = f"{mtype} {arch_str} {timm_arch} {repo_id.lower()}"
        if any(k in probe for k in ("mobilevit", "edgenext", "levit")):
            return ("vision", "V_hybrid_conv_vit", "Hybrid Conv-Transformer (MobileViT/LeViT/CvT)")
        if "convnext" in probe:
            return ("vision", "V_modern_convnext", "Modern Depthwise-7x7 ConvNet (ConvNeXt/V2)")
        if any(k in probe for k in ("mobilenet", "efficientnet", "lcnet", "tinynet")):
            return ("vision", "V_mbconv_mobilenet", "Depthwise/MBConv ConvNet (MobileNet/EfficientNet)")
        if any(k in probe for k in ("deit", "vit")):
            return ("vision", "V_patch_vit", "Pure Patch Vision Transformer (ViT/DeiT)")
        if "swin" in probe:
            return ("vision", "V_hier_swin_vit", "Hierarchical Windowed ViT (Swin)")
        if any(k in probe for k in ("resnet", "squeezenet", "shufflenet", "regnet", "vgg")):
            return (
                "vision",
                "V_classical_res_fire_cnn",
                "Classical Residual/Fire ConvNet (ResNet/SqueezeNet/ShuffleNet)",
            )
        if any(k in probe for k in ("electra", "albert", "mobilebert")):
            return ("text", "T_factorized_disc_encoder", "Factorized / Discriminator Encoder (ALBERT/ELECTRA)")
        if any(k in probe for k in ("roformer", "modernbert")):
            return ("text", "T_rotary_bi_encoder", "Rotary Bidirectional Encoder (RoFormer/ModernBERT)")
        if any(k in probe for k in ("bert", "roberta", "minilm")):
            return ("text", "T_bi_encoder_bert", "Bidirectional Masked Encoder (BERT/RoBERTa)")
        if any(k in probe for k in ("mamba", "rwkv")):
            return ("text", "T_ssm_recurrent_lm", "State-Space / Linear-Recurrent LM (Mamba/RWKV)")
        if any(k in probe for k in ("t5", "bart")):
            return ("text", "T_seq2seq_enc_dec", "Encoder-Decoder Seq2Seq Transformer (T5/BART)")
        if any(k in probe for k in ("gpt", "llama", "qwen", "mistral", "opt", "gemma", "phi")):
            return (
                "text",
                "T_causal_decoder_lm",
                "Autoregressive Causal Decoder LM (GPT-2/GPT-Neo/Llama/Qwen)",
            )
        return None

    def load_repo_state_dict_and_meta(
        repo_id: str,
    ) -> dict[str, Any]:
        """Download config + weights inside Modal CPU and compute exact unique tensor counts."""
        info = api.model_info(repo_id, files_metadata=True)
        rev = str(info.sha)
        siblings = {s.rfilename: (s.size or 0) for s in (info.siblings or [])}
        tags = list(info.tags or [])
        card_data = dict(info.cardData.__dict__) if getattr(info, "cardData", None) else {}

        if DUMMY_OR_TEST_REPO_PATTERNS.search(repo_id):
            return {"ok": False, "repo_id": repo_id, "reason": "dummy_or_internal_test_repo"}
        for tg in tags:
            if QUANT_OR_MERGE_TAG_PATTERNS.search(tg):
                return {"ok": False, "repo_id": repo_id, "reason": f"excluded_tag:{tg}"}

        is_peft_adapter = "adapter_config.json" in siblings and (
            "adapter_model.safetensors" in siblings or "adapter_model.bin" in siblings
        )
        config: dict[str, Any] = {}
        if "config.json" in siblings:
            cfg_path = hf_hub_download(repo_id, "config.json", revision=rev, token=token)
            with open(cfg_path, encoding="utf-8") as f:
                config = json.load(f)
        if config.get("quantization_config"):
            return {"ok": False, "repo_id": repo_id, "reason": "pre_quantized_config"}
        if config.get("auto_map") and str(config.get("model_type") or "").lower() not in MODEL_TYPE_TO_FAMILY:
            return {"ok": False, "repo_id": repo_id, "reason": "requires_custom_remote_code"}

        adapter_cfg: dict[str, Any] = {}
        if is_peft_adapter:
            acfg_path = hf_hub_download(repo_id, "adapter_config.json", revision=rev, token=token)
            with open(acfg_path, encoding="utf-8") as f:
                adapter_cfg = json.load(f)

        weight_file = None
        weight_format = None
        if is_peft_adapter:
            if "adapter_model.safetensors" in siblings:
                weight_file = "adapter_model.safetensors"
                weight_format = "safetensors"
            elif "adapter_model.bin" in siblings:
                weight_file = "adapter_model.bin"
                weight_format = "pytorch_bin"
        else:
            if "model.safetensors" in siblings:
                weight_file = "model.safetensors"
                weight_format = "safetensors"
            elif "pytorch_model.bin" in siblings:
                weight_file = "pytorch_model.bin"
                weight_format = "pytorch_bin"

        if weight_file is None:
            return {"ok": False, "repo_id": repo_id, "reason": "no_single_safetensors_or_bin"}
        w_size = siblings.get(weight_file, 0)
        # Allow up to 135 MB for explicit seed boundary controls (e.g. TinyStories-8M ~112 MB),
        # 65 MB for general candidates (since 10M FP32 is ~40 MB).
        max_bytes = 135_000_000 if repo_id in SEED_CANDIDATE_PARENTS else 65_000_000
        if w_size > max_bytes:
            return {
                "ok": False,
                "repo_id": repo_id,
                "reason": f"weight_file_exceeds_byte_cap:{w_size}>{max_bytes}",
                "weight_bytes": w_size,
            }

        local_w = hf_hub_download(repo_id, weight_file, revision=rev, token=token)
        file_sha256 = hashlib.sha256(Path(local_w).read_bytes()).hexdigest()
        if weight_format == "safetensors":
            sd = load_safetensors_file(local_w, device="cpu")
        else:
            raw_sd = torch.load(local_w, map_location="cpu", weights_only=True)
            if isinstance(raw_sd, dict) and "state_dict" in raw_sd and isinstance(raw_sd["state_dict"], dict):
                sd = raw_sd["state_dict"]
            elif isinstance(raw_sd, dict):
                sd = raw_sd
            else:
                return {"ok": False, "repo_id": repo_id, "reason": "unsupported_bin_structure"}

        # Skip standard boolean/int64 mask & index buffers while strictly rejecting int8/uint8/qint quantized weights
        NON_PARAM_BUFFER_SUBSTRINGS = (
            "position_ids",
            "token_type_ids",
            "num_batches_tracked",
            "masked_bias",
            ".bias_mask",
            "attention.bias",
            "attn.bias",
            "bias_idxs",
            "relative_position_index",
        )
        param_tensors: dict[str, torch.Tensor] = {}
        dtypes_seen: set[str] = set()
        for k, v in sd.items():
            if not isinstance(v, torch.Tensor):
                continue
            if v.dtype == torch.bool:
                continue
            if v.dtype in (torch.int64, torch.int32) and any(
                sub in k for sub in NON_PARAM_BUFFER_SUBSTRINGS
            ):
                continue
            if not v.is_floating_point():
                return {"ok": False, "repo_id": repo_id, "reason": f"non_float_weight_tensor:{k}:{v.dtype}"}
            dtypes_seen.add(str(v.dtype).replace("torch.", ""))
            param_tensors[k] = v

        if not param_tensors:
            return {"ok": False, "repo_id": repo_id, "reason": "empty_param_tensors"}

        # Deduplicate exact tied/aliased tensors in state_dict (same shape + byte-identical values
        # on known tied embedding/head pairs, AND instantiate transformers/timm module when full model!)
        instantiated_unique_params: int | None = None
        instantiated_arch_class: str | None = None
        tied_pairs: list[list[str]] = []

        if not is_peft_adapter:
            # Try instantiating exact module from config to account for any missing tied head/embedding keys
            # in safetensors (since HF safetensors often omits tied `lm_head.weight` on disk!).
            try:
                import timm
                import transformers

                if config.get("architectures"):
                    arch_cls_name = config["architectures"][0]
                    cls_obj = getattr(transformers, arch_cls_name, None)
                    if cls_obj is not None:
                        cfg_obj = transformers.AutoConfig.from_pretrained(
                            repo_id,
                            revision=rev,
                            token=token,
                            trust_remote_code=False,
                        )
                        with torch.device("meta"):
                            meta_mod = cls_obj(cfg_obj)
                        # `parameters()` in PyTorch yields unique Parameter objects once (`remove_duplicate=True`)
                        total_u = 0
                        for _n, p in meta_mod.named_parameters(remove_duplicate=True):
                            total_u += int(p.numel())
                        instantiated_unique_params = total_u
                        instantiated_arch_class = arch_cls_name
                elif repo_id.startswith("timm/") or config.get("architecture"):
                    timm_name = f"hf_hub:{repo_id}" if repo_id.startswith("timm/") else str(config["architecture"])
                    meta_mod = timm.create_model(
                        str(config.get("architecture") or repo_id.split("/")[-1]),
                        pretrained=False,
                        num_classes=int(config.get("num_classes", 1000)),
                    )
                    instantiated_unique_params = sum(
                        int(p.numel()) for _n, p in meta_mod.named_parameters(remove_duplicate=True)
                    )
                    instantiated_arch_class = type(meta_mod).__name__
                    _ = timm_name
            except Exception:  # noqa: BLE001
                instantiated_unique_params = None

        # State-dict unique parameter count (deduplicating tied `lm_head` / `embed_tokens` / `wte` / `decoder.weight`
        # if both are serialized identically in state_dict)
        sd_raw_params = sum(int(t.numel()) for t in param_tensors.values())
        tensor_sha_map: dict[str, str] = {}
        embed_like_shas: dict[tuple[tuple[int, ...], str], str] = {}
        dedup_subtract = 0
        for k in sorted(param_tensors.keys()):
            t = param_tensors[k].detach().to(torch.float32).contiguous()
            h = hashlib.sha256(t.numpy().tobytes()).hexdigest()
            tensor_sha_map[k] = h
            is_tie_candidate = any(
                tok in k.lower()
                for tok in ("wte", "word_embeddings", "embed_tokens", "lm_head", "decoder.weight", "shared.weight")
            )
            sig = (tuple(t.shape), h)
            if is_tie_candidate and sig in embed_like_shas:
                tied_pairs.append([embed_like_shas[sig], k])
                dedup_subtract += int(t.numel())
            elif is_tie_candidate:
                embed_like_shas[sig] = k

        sd_unique_params = sd_raw_params - dedup_subtract
        # Take max(instantiated_unique_params, sd_unique_params) when instantiated module adds an untied task head,
        # or instantiated_unique_params when exact architecture class loaded cleanly (catches tied/untied heads!).
        effective_unique_params = (
            instantiated_unique_params if instantiated_unique_params is not None else sd_unique_params
        )

        # Breakdown: embedding vs head vs backbone in state_dict
        emb_params = 0
        head_params = 0
        counted_tie_shas: set[tuple[tuple[int, ...], str]] = set()
        for k, t in param_tensors.items():
            kl = k.lower()
            sig = (tuple(t.shape), tensor_sha_map[k])
            is_tie_cand = any(
                tok in kl
                for tok in ("wte", "word_embeddings", "embed_tokens", "lm_head", "decoder.weight", "shared.weight")
            )
            if is_tie_cand:
                if sig in counted_tie_shas:
                    continue
                counted_tie_shas.add(sig)
            if any(tok in kl for tok in ("embed", "wte", "wpe", "pos_embed", "cls_token")):
                emb_params += int(t.numel())
            elif any(tok in kl for tok in ("classifier", "lm_head", "head.", "fc.", "score.")):
                head_params += int(t.numel())

        # Preprocessor / tokenizer / label-map inspection
        preproc_info: dict[str, Any] = {}
        if "preprocessor_config.json" in siblings:
            pp_path = hf_hub_download(repo_id, "preprocessor_config.json", revision=rev, token=token)
            with open(pp_path, encoding="utf-8") as f:
                pp = json.load(f)
            preproc_info = {
                "image_processor_type": pp.get("image_processor_type") or pp.get("feature_extractor_type"),
                "size": pp.get("size") or pp.get("crop_size"),
                "image_mean": pp.get("image_mean"),
                "image_std": pp.get("image_std"),
            }
        elif "tokenizer_config.json" in siblings or config.get("vocab_size"):
            tok_cls = None
            if "tokenizer_config.json" in siblings:
                tk_path = hf_hub_download(repo_id, "tokenizer_config.json", revision=rev, token=token)
                with open(tk_path, encoding="utf-8") as f:
                    tk = json.load(f)
                tok_cls = tk.get("tokenizer_class")
            preproc_info = {
                "tokenizer_class": tok_cls,
                "vocab_size": config.get("vocab_size"),
                "max_position_embeddings": config.get("max_position_embeddings"),
            }

        id2label = config.get("id2label") if isinstance(config.get("id2label"), dict) else {}
        num_labels = (
            int(config["num_labels"])
            if "num_labels" in config
            else (len(id2label) if id2label else int(config.get("num_classes", 0)))
        )
        datasets_declared = sorted(
            {
                *(
                    [str(d) for d in card_data.get("datasets", [])]
                    if isinstance(card_data.get("datasets"), list)
                    else ([str(card_data["datasets"])] if card_data.get("datasets") else [])
                ),
                *[tg.split("dataset:", 1)[1] for tg in tags if tg.startswith("dataset:")],
            }
        )

        return {
            "ok": True,
            "repo_id": repo_id,
            "revision": rev,
            "downloads": int(getattr(info, "downloads", 0) or 0),
            "likes": int(getattr(info, "likes", 0) or 0),
            "license": card_data.get("license")
            or next((tg.split("license:", 1)[1] for tg in tags if tg.startswith("license:")), "unspecified"),
            "is_peft_adapter": is_peft_adapter,
            "adapter_config": adapter_cfg if is_peft_adapter else None,
            "weight_file": weight_file,
            "weight_format": weight_format,
            "weight_bytes": int(w_size),
            "weight_file_sha256": file_sha256,
            "native_dtypes": sorted(dtypes_seen),
            "unique_params": int(effective_unique_params),
            "instantiated_unique_params": instantiated_unique_params,
            "state_dict_unique_params": int(sd_unique_params),
            "state_dict_raw_params": int(sd_raw_params),
            "embedding_unique_params": int(emb_params),
            "head_unique_params": int(head_params),
            "tied_tensor_pairs": tied_pairs,
            "size_bucket": assign_size_bucket(int(effective_unique_params)),
            "config": config,
            "instantiated_arch_class": instantiated_arch_class,
            "preprocessing": preproc_info,
            "num_labels": int(num_labels),
            "sample_labels": [str(id2label[k]) for k in sorted(id2label.keys(), key=lambda x: str(x))[:8]],
            "declared_datasets": datasets_declared,
            "tags": tags,
            "param_tensors": param_tensors,
            "tensor_sha_map": tensor_sha_map,
        }

    def strip_module_prefixes(name: str) -> str:
        """Canonicalize common HF base/task-wrapper tensor prefixes for parent-child comparison."""
        prefixes = (
            "base_model.model.",
            "bert.",
            "roberta.",
            "distilbert.",
            "electra.",
            "albert.",
            "vit.",
            "deit.",
            "mobilevit.",
            "mobilenet_v2.",
            "mobilenet_v1.",
            "convnext.",
            "convnextv2.",
            "efficientnet.",
            "resnet.",
            "transformer.",
            "model.",
            "backbone.",
        )
        cur = name
        changed = True
        while changed:
            changed = False
            for p in prefixes:
                if cur.startswith(p):
                    cur = cur[len(p) :]
                    changed = True
        return cur

    def verify_child_against_parent(
        parent_rec: dict[str, Any], child_rec: dict[str, Any]
    ) -> dict[str, Any]:
        """Verify genuine fine-tuning delta or traceable PEFT adapter against loaded parent."""
        p_tensors: dict[str, torch.Tensor] = parent_rec["param_tensors"]
        c_tensors: dict[str, torch.Tensor] = child_rec["param_tensors"]

        if child_rec["is_peft_adapter"]:
            acfg = child_rec["adapter_config"] or {}
            base_declared = str(acfg.get("base_model_name_or_path") or "")
            # Verify lora_A / lora_B pairs resolve to actual parent tensor keys & shapes
            p_by_canon = {strip_module_prefixes(k): v for k, v in p_tensors.items()}
            lora_a_map: dict[str, tuple[int, ...]] = {}
            lora_b_map: dict[str, tuple[int, ...]] = {}
            nonzero_lora = 0
            adapter_param_count = int(child_rec["state_dict_unique_params"])
            total_combined = int(parent_rec["unique_params"]) + adapter_param_count
            if total_combined > HARD_UNIQUE_PARAM_CEILING:
                return {"eligible": False, "reason": f"parent_plus_adapter_exceeds_10m:{total_combined}"}
            for ck, ct in c_tensors.items():
                if float(ct.detach().float().norm().item()) > 1e-7:
                    nonzero_lora += 1
                if ".lora_A." in ck or ck.endswith(".lora_A.weight"):
                    mod_key = strip_module_prefixes(ck.split(".lora_A")[0] + ".weight")
                    lora_a_map[mod_key] = tuple(ct.shape)
                elif ".lora_B." in ck or ck.endswith(".lora_B.weight"):
                    mod_key = strip_module_prefixes(ck.split(".lora_B")[0] + ".weight")
                    lora_b_map[mod_key] = tuple(ct.shape)
            shape_verified_modules = 0
            for mod_key, a_shape in lora_a_map.items():
                b_shape = lora_b_map.get(mod_key)
                pw = p_by_canon.get(mod_key)
                if b_shape is not None and pw is not None and len(a_shape) == 2 and len(b_shape) == 2:
                    p_shape = tuple(pw.shape)
                    # Standard Linear (out, in) == (B[0], A[1]) or GPT-2 Conv1D (in, out) == (A[1], B[0])
                    if p_shape == (b_shape[0], a_shape[1]) or p_shape == (a_shape[1], b_shape[0]):
                        shape_verified_modules += 1
            if shape_verified_modules == 0 or nonzero_lora == 0:
                return {
                    "eligible": False,
                    "reason": f"unmatched_or_zero_peft_lora_tensors:verified={shape_verified_modules}",
                }
            return {
                "eligible": True,
                "finetune_kind": "peft_lora_adapter",
                "traceable_base_declared": base_declared,
                "combined_unique_params": total_combined,
                "size_bucket": assign_size_bucket(total_combined),
                "matched_lora_tensors": shape_verified_modules * 2,
                "nonzero_lora_tensors": nonzero_lora,
                "backbone_rel_l2_delta": None,
                "backbone_mean_cosine": None,
            }

        # Full fine-tune check
        if child_rec["unique_params"] > HARD_UNIQUE_PARAM_CEILING:
            return {"eligible": False, "reason": f"child_exceeds_10m:{child_rec['unique_params']}"}
        if child_rec["unique_params"] < MIN_UNIQUE_PARAM_FLOOR:
            return {"eligible": False, "reason": f"child_under_100k:{child_rec['unique_params']}"}
        if child_rec["weight_file_sha256"] == parent_rec["weight_file_sha256"]:
            return {"eligible": False, "reason": "byte_identical_alias_of_parent"}

        p_canon = {strip_module_prefixes(k): v for k, v in p_tensors.items()}
        c_canon = {strip_module_prefixes(k): v for k, v in c_tensors.items()}

        shared_keys = [
            k
            for k in sorted(set(p_canon.keys()) & set(c_canon.keys()))
            if p_canon[k].shape == c_canon[k].shape
            and not any(h in k.lower() for h in ("classifier", "head.", "fc.", "score."))
        ]
        shared_elems = sum(int(p_canon[k].numel()) for k in shared_keys)
        parent_backbone_elems = max(
            1,
            int(parent_rec["state_dict_unique_params"]) - int(parent_rec["head_unique_params"]),
        )
        shared_frac = shared_elems / float(parent_backbone_elems)
        if shared_frac < 0.50:
            return {
                "eligible": False,
                "reason": f"insufficient_shared_backbone:{shared_frac:.3f}",
            }

        sq_diff = 0.0
        sq_parent = 0.0
        cos_list: list[float] = []
        changed_tensors = 0
        for k in shared_keys:
            pt = p_canon[k].detach().to(torch.float32).reshape(-1)
            ct = c_canon[k].detach().to(torch.float32).reshape(-1)
            diff = ct - pt
            dn = float(torch.dot(diff, diff).item())
            pn = float(torch.dot(pt, pt).item())
            cn = float(torch.dot(ct, ct).item())
            sq_diff += dn
            sq_parent += pn
            if math.sqrt(dn / max(pn, 1e-20)) > 1e-5:
                changed_tensors += 1
            if pn > 1e-20 and cn > 1e-20:
                cos_list.append(float(torch.dot(pt, ct).item() / math.sqrt(pn * cn)))

        rel_l2 = math.sqrt(sq_diff / max(sq_parent, 1e-20))
        mean_cos = sum(cos_list) / max(1, len(cos_list))

        # Reject trivial format conversions (`rel_l2 < 1e-5` across backbone)
        if rel_l2 < 1e-5 and changed_tensors == 0:
            return {
                "eligible": False,
                "reason": f"zero_backbone_update_conversion_or_head_only:{rel_l2:.3e}",
            }
        # Reject unrelated scratch-initialized models that happen to share architecture shapes (`mean_cos < 0.25`)
        if mean_cos < 0.25:
            return {
                "eligible": False,
                "reason": f"unrelated_scratch_lineage_low_cosine:{mean_cos:.4f}",
            }

        return {
            "eligible": True,
            "finetune_kind": "full_weight_finetune",
            "combined_unique_params": int(child_rec["unique_params"]),
            "size_bucket": str(child_rec["size_bucket"]),
            "shared_backbone_fraction": round(shared_frac, 6),
            "shared_backbone_tensors": len(shared_keys),
            "changed_backbone_tensors": changed_tensors,
            "backbone_rel_l2_delta": round(rel_l2, 6),
            "backbone_mean_cosine": round(mean_cos, 6),
        }

    # Step 1: Dynamic HF Hub graph discovery for compact (`100K..10M`) parent trees
    # Note: `huggingface_hub >= 1.0` removed `direction=-1` from `list_models` (`sort="downloads"` is descending).
    discovered_parent_candidates: dict[str, int] = {pid: 100 for pid in SEED_CANDIDATE_PARENTS}
    broad_tasks = [
        "image-classification",
        "text-classification",
        "text-generation",
        "fill-mask",
        "token-classification",
    ]
    dynamic_safetensors_scan_stats: dict[str, int] = {}
    api_scan_errors: list[str] = []
    for task_tag in broad_tasks:
        in_range = 0
        try:
            for m in api.list_models(
                filter=task_tag,
                sort="downloads",
                limit=2000,
                expand=["safetensors", "tags"],
            ):
                mid = str(m.id)
                if DUMMY_OR_TEST_REPO_PATTERNS.search(mid):
                    continue
                st = getattr(m, "safetensors", None)
                total_p = None
                if st is not None:
                    total_p = getattr(st, "total", None)
                    if total_p is None and isinstance(st, dict):
                        total_p = st.get("total")
                if isinstance(total_p, int) and MIN_UNIQUE_PARAM_FLOOR <= total_p <= HARD_UNIQUE_PARAM_CEILING:
                    in_range += 1
                    mtags = list(getattr(m, "tags", None) or [])
                    if any(QUANT_OR_MERGE_TAG_PATTERNS.search(tg) for tg in mtags):
                        continue
                    base_parents = [
                        tg.split(":", 2)[-1]
                        for tg in mtags
                        if tg.startswith(("base_model:finetune:", "base_model:adapter:"))
                    ]
                    if base_parents:
                        for bp in base_parents:
                            if not DUMMY_OR_TEST_REPO_PATTERNS.search(bp):
                                bonus = 5 if total_p <= 1_000_000 else 1
                                discovered_parent_candidates[bp] = (
                                    discovered_parent_candidates.get(bp, 0) + bonus
                                )
                    elif total_p <= 1_000_000:
                        discovered_parent_candidates[mid] = discovered_parent_candidates.get(mid, 0) + 4
                    elif task_tag in ("text-classification", "text-generation", "fill-mask"):
                        discovered_parent_candidates[mid] = discovered_parent_candidates.get(mid, 0) + 1
        except Exception as exc:  # noqa: BLE001
            api_scan_errors.append(f"task:{task_tag}:{type(exc).__name__}:{exc}")
        dynamic_safetensors_scan_stats[task_tag] = in_range

    # Also specifically search compact <1M vision & text model hubs on HF
    targeted_sub1m_queries = [
        "resnet20",
        "resnet32",
        "resnet44",
        "resnet56",
        "shufflenet",
        "squeezenet",
        "cifar10",
        "cifar100",
        "medmnist",
        "eurosat",
        "tinystories",
        "tinyllama",
        "stories260K",
        "nanogpt",
        "babylm",
        "mobilevit-xx-small",
        "bert-tiny",
        "roformer",
        "rwkv",
        "mamba",
        "electra-tiny",
        "albert-tiny",
    ]
    for q in targeted_sub1m_queries:
        try:
            for m in api.list_models(
                search=q,
                sort="downloads",
                limit=50,
                expand=["safetensors", "tags"],
            ):
                mid = str(m.id)
                if DUMMY_OR_TEST_REPO_PATTERNS.search(mid):
                    continue
                st = getattr(m, "safetensors", None)
                total_p = None
                if st is not None:
                    total_p = getattr(st, "total", None)
                    if total_p is None and isinstance(st, dict):
                        total_p = st.get("total")
                mtags = list(getattr(m, "tags", None) or [])
                if any(QUANT_OR_MERGE_TAG_PATTERNS.search(tg) for tg in mtags):
                    continue
                base_parents = [
                    tg.split(":", 2)[-1]
                    for tg in mtags
                    if tg.startswith(("base_model:finetune:", "base_model:adapter:"))
                ]
                for bp in base_parents:
                    if not DUMMY_OR_TEST_REPO_PATTERNS.search(bp):
                        discovered_parent_candidates[bp] = discovered_parent_candidates.get(bp, 0) + 3
                if isinstance(total_p, int) and MIN_UNIQUE_PARAM_FLOOR <= total_p <= 1_000_000 and not base_parents:
                    discovered_parent_candidates[mid] = discovered_parent_candidates.get(mid, 0) + 4
        except Exception as exc:  # noqa: BLE001
            api_scan_errors.append(f"search:{q}:{type(exc).__name__}:{exc}")

    # Prioritize all seed parents + top discovered parents with fine-tuned children
    ordered_parents = list(SEED_CANDIDATE_PARENTS)
    extra_parents = sorted(
        [p for p in discovered_parent_candidates if p not in SEED_CANDIDATE_PARENTS],
        key=lambda p: (-discovered_parent_candidates[p], p),
    )[:26]
    ordered_parents.extend(extra_parents)

    boundary_exclusions: list[dict[str, Any]] = []
    verified_trees: list[dict[str, Any]] = []
    parent_rejections: list[dict[str, Any]] = []

    for idx_p, pid in enumerate(ordered_parents):
        if time.time() - t0 > CENSUS_SOFT_BUDGET_SEC:
            print(
                f"[soft-budget] Reached {CENSUS_SOFT_BUDGET_SEC}s at parent {idx_p}/{len(ordered_parents)}; "
                "finalizing census receipt cleanly.",
                flush=True,
            )
            break
        try:
            prec = load_repo_state_dict_and_meta(pid)
        except Exception as exc:  # noqa: BLE001
            parent_rejections.append({"repo_id": pid, "reason": f"load_error:{type(exc).__name__}"})
            continue

        if not prec.get("ok"):
            parent_rejections.append({"repo_id": pid, "reason": prec.get("reason")})
            continue

        u_params = int(prec["unique_params"])
        bucket = str(prec["size_bucket"])
        fam_tuple = infer_family(pid, prec["config"], prec["tags"])
        if fam_tuple is None:
            parent_rejections.append({"repo_id": pid, "reason": "unrecognized_architecture_family"})
            continue
        modality, family_id, family_label = fam_tuple

        if bucket == "EXCLUDED_OVER_10M_CAP" or bucket == "EXCLUDED_UNDER_100K":
            boundary_exclusions.append(
                {
                    "repo_id": pid,
                    "revision": prec["revision"],
                    "modality": modality,
                    "family_id": family_id,
                    "unique_params": u_params,
                    "embedding_unique_params": prec["embedding_unique_params"],
                    "head_unique_params": prec["head_unique_params"],
                    "disposition": bucket,
                }
            )
            print(
                f"[{idx_p + 1}/{len(ordered_parents)}] {pid}: {bucket} ({u_params:,} params)",
                flush=True,
            )
            continue

        def _extract_st_total(m_obj: Any) -> int | None:
            st_obj = getattr(m_obj, "safetensors", None)
            if st_obj is None:
                return None
            val = getattr(st_obj, "total", None)
            if val is None and isinstance(st_obj, dict):
                val = st_obj.get("total")
            return int(val) if isinstance(val, int) else None

        # Query HF Hub for fine-tuned & adapter children of `pid`
        child_ids: list[str] = []
        seen_cids: set[str] = {pid}
        for flt in (f"base_model:finetune:{pid}", f"base_model:adapter:{pid}", f"base_model:{pid}"):
            try:
                for cm in api.list_models(
                    filter=flt,
                    sort="downloads",
                    limit=25,
                    expand=["safetensors", "tags"],
                ):
                    cid = str(cm.id)
                    if cid in seen_cids or DUMMY_OR_TEST_REPO_PATTERNS.search(cid):
                        continue
                    c_tot = _extract_st_total(cm)
                    if c_tot is not None and c_tot > HARD_UNIQUE_PARAM_CEILING:
                        continue
                    ctags = list(getattr(cm, "tags", None) or [])
                    if any(
                        tg.startswith(("base_model:quantized:", "base_model:merge:"))
                        or QUANT_OR_MERGE_TAG_PATTERNS.search(tg)
                        for tg in ctags
                    ):
                        continue
                    seen_cids.add(cid)
                    child_ids.append(cid)
            except Exception as exc:  # noqa: BLE001
                api_scan_errors.append(f"children:{flt}:{type(exc).__name__}:{exc}")

        if len(child_ids) < max_children_per_parent * 2:
            short_stem = pid.split("/")[-1].split(".")[0]
            if len(short_stem) >= 6:
                try:
                    for cm in api.list_models(
                        search=short_stem,
                        sort="downloads",
                        limit=20,
                        expand=["safetensors", "tags"],
                    ):
                        cid = str(cm.id)
                        if cid in seen_cids or DUMMY_OR_TEST_REPO_PATTERNS.search(cid):
                            continue
                        c_tot = _extract_st_total(cm)
                        if c_tot is not None and c_tot > HARD_UNIQUE_PARAM_CEILING:
                            continue
                        ctags = list(getattr(cm, "tags", None) or [])
                        if any(
                            tg.startswith(("base_model:quantized:", "base_model:merge:"))
                            or QUANT_OR_MERGE_TAG_PATTERNS.search(tg)
                            for tg in ctags
                        ):
                            continue
                        seen_cids.add(cid)
                        child_ids.append(cid)
                except Exception as exc:  # noqa: BLE001
                    api_scan_errors.append(f"children_search:{short_stem}:{type(exc).__name__}:{exc}")

        eligible_children: list[dict[str, Any]] = []
        rejected_children_count = 0
        seen_child_digests: set[str] = {prec["weight_file_sha256"]}
        candidate_batch = child_ids[: min(len(child_ids), max_children_per_parent * 2 + 4)]

        def _safe_load_child(c_repo: str) -> tuple[str, dict[str, Any] | None]:
            try:
                return c_repo, load_repo_state_dict_and_meta(c_repo)
            except Exception:  # noqa: BLE001
                return c_repo, None

        loaded_children: list[tuple[str, dict[str, Any] | None]] = []
        if candidate_batch:
            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
                loaded_children = list(pool.map(_safe_load_child, candidate_batch))

        for cid, crec in loaded_children:
            if len(eligible_children) >= max_children_per_parent:
                if crec is not None:
                    crec.pop("param_tensors", None)
                continue
            if crec is None or not crec.get("ok"):
                rejected_children_count += 1
                continue
            if crec["weight_file_sha256"] in seen_child_digests:
                rejected_children_count += 1
                crec.pop("param_tensors", None)
                continue

            ver = verify_child_against_parent(prec, crec)
            if not ver.get("eligible"):
                rejected_children_count += 1
                crec.pop("param_tensors", None)
                continue

            seen_child_digests.add(crec["weight_file_sha256"])
            eligible_children.append(
                {
                    "repo_id": cid,
                    "revision": crec["revision"],
                    "downloads": crec["downloads"],
                    "license": crec["license"],
                    "finetune_kind": ver["finetune_kind"],
                    "unique_params": int(ver["combined_unique_params"]),
                    "size_bucket": ver["size_bucket"],
                    "native_dtypes": crec["native_dtypes"],
                    "weight_format": crec["weight_format"],
                    "weight_bytes": crec["weight_bytes"],
                    "weight_file_sha256": crec["weight_file_sha256"],
                    "num_labels": crec["num_labels"],
                    "sample_labels": crec["sample_labels"],
                    "declared_datasets": crec["declared_datasets"],
                    "preprocessing": crec["preprocessing"],
                    "backbone_rel_l2_delta": ver.get("backbone_rel_l2_delta"),
                    "backbone_mean_cosine": ver.get("backbone_mean_cosine"),
                    "changed_backbone_tensors": ver.get("changed_backbone_tensors"),
                    "matched_lora_tensors": ver.get("matched_lora_tensors"),
                }
            )
            crec.pop("param_tensors", None)

        print(
            f"[{idx_p + 1}/{len(ordered_parents)}] {pid}: {bucket} ({modality}/{family_id}, "
            f"{u_params:,} params) -> {len(eligible_children)}/{len(candidate_batch)} verified children "
            f"({time.time() - t0:.1f}s)",
            flush=True,
        )

        # Keep parent if it either has >= 1 verified eligible fine-tuned child OR is a seed / <1M root checkpoint
        if eligible_children or pid in SEED_CANDIDATE_PARENTS or bucket == "100K_to_1M":
            verified_trees.append(
                {
                    "parent_repo_id": pid,
                    "parent_revision": prec["revision"],
                    "modality": modality,
                    "family_id": family_id,
                    "family_label": family_label,
                    "model_type": prec["config"].get("model_type") or prec["config"].get("architecture"),
                    "instantiated_arch_class": prec["instantiated_arch_class"],
                    "parent_unique_params": u_params,
                    "embedding_unique_params": prec["embedding_unique_params"],
                    "head_unique_params": prec["head_unique_params"],
                    "tied_tensor_pairs": prec["tied_tensor_pairs"],
                    "size_bucket": bucket,
                    "license": prec["license"],
                    "downloads": prec["downloads"],
                    "native_dtypes": prec["native_dtypes"],
                    "weight_format": prec["weight_format"],
                    "weight_bytes": prec["weight_bytes"],
                    "weight_file_sha256": prec["weight_file_sha256"],
                    "num_labels": prec["num_labels"],
                    "declared_datasets": prec["declared_datasets"],
                    "preprocessing": prec["preprocessing"],
                    "candidate_children_discovered_on_hub": len(child_ids),
                    "rejected_or_alias_children_filtered": rejected_children_count,
                    "eligible_verified_children_count": len(eligible_children),
                    "eligible_children": eligible_children,
                }
            )
        prec.pop("param_tensors", None)

    # Build the 6-cell (`3 Size Buckets x 2 Modalities`) summary matrix
    buckets_order = ["100K_to_1M", "1M_to_5M", "5M_to_10M"]
    modalities_order = ["vision", "text"]
    six_cell_summary: list[dict[str, Any]] = []

    for b in buckets_order:
        for mod in modalities_order:
            cell_trees = [
                t for t in verified_trees if t["size_bucket"] == b and t["modality"] == mod
            ]
            trees_with_children = [
                t for t in cell_trees if t["eligible_verified_children_count"] > 0
            ]
            distinct_fams_all = sorted({t["family_id"] for t in cell_trees})
            distinct_fams_with_children = sorted({t["family_id"] for t in trees_with_children})
            total_children = sum(t["eligible_verified_children_count"] for t in cell_trees)
            label_cardinalities = sorted(
                {
                    int(c["num_labels"])
                    for t in cell_trees
                    for c in t["eligible_children"]
                    if int(c["num_labels"]) > 0
                }
            )
            missing_status = "COVERED_2PLUS_FAMILIES_WITH_TREES"
            if len(distinct_fams_with_children) == 0:
                missing_status = (
                    "SPARSE_NO_MULTI_CHILD_TREES"
                    if len(distinct_fams_all) > 0
                    else "MISSING_NO_ELIGIBLE_PARENTS"
                )
            elif len(distinct_fams_with_children) == 1:
                missing_status = "PARTIAL_1_FAMILY_WITH_TREES"

            six_cell_summary.append(
                {
                    "size_bucket": b,
                    "modality": mod,
                    "distinct_arch_families_all_parents": len(distinct_fams_all),
                    "distinct_arch_family_ids_all": distinct_fams_all,
                    "distinct_arch_families_with_verified_children": len(distinct_fams_with_children),
                    "distinct_arch_family_ids_with_children": distinct_fams_with_children,
                    "independent_parent_trees_all": len(cell_trees),
                    "independent_parent_trees_with_children": len(trees_with_children),
                    "eligible_verified_children": total_children,
                    "observed_child_label_cardinalities": label_cardinalities,
                    "coverage_status": missing_status,
                }
            )

    # Identify within-family multi-bucket scaling chains supported by the census
    family_to_buckets: dict[str, list[dict[str, Any]]] = {}
    for t in verified_trees:
        family_to_buckets.setdefault(t["family_id"], []).append(
            {
                "parent_repo_id": t["parent_repo_id"],
                "size_bucket": t["size_bucket"],
                "unique_params": t["parent_unique_params"],
                "eligible_children": t["eligible_verified_children_count"],
            }
        )
    within_family_scaling_chains = {
        fid: sorted(items, key=lambda x: x["unique_params"])
        for fid, items in sorted(family_to_buckets.items())
        if len({x["size_bucket"] for x in items}) >= 2
    }

    return {
        "schema_version": "muat_real_hf_zoo_100k_10m_census_v1",
        "hard_unique_param_ceiling": HARD_UNIQUE_PARAM_CEILING,
        "min_unique_param_floor": MIN_UNIQUE_PARAM_FLOOR,
        "architecture_family_rule": ARCHITECTURE_FAMILY_RULE,
        "hf_authenticated": bool(token),
        "elapsed_sec": round(time.time() - t0, 3),
        "hf_hub_version": hf_hub.__version__,
        "api_scan_errors": api_scan_errors[:25],
        "dynamic_safetensors_scan_in_range_counts": dynamic_safetensors_scan_stats,
        "six_cell_size_x_modality_matrix": six_cell_summary,
        "within_family_multi_bucket_scaling_chains": within_family_scaling_chains,
        "explicit_boundary_exclusions": boundary_exclusions,
        "verified_parent_trees": verified_trees,
        "parent_rejections_log": parent_rejections,
    }


@app.local_entrypoint()
def main(
    max_children_per_parent: int = 5,
    out_json: str = "milestones/06_empirical_and_open_llms/real_hf_zoo_100k_10m_census.json",
) -> None:
    """Reserve <$0.08 CPU budget, execute remote HF census on Modal, and write JSON receipt."""
    import sys

    sys.path.insert(0, str(REPO_ROOT))
    from model_zoo.muat_lib.harness.billing_guard import (
        BatchReservationSpec,
        ProjectBillingGuard,
        resolve_shared_billing_registry_path,
    )

    guard = ProjectBillingGuard(resolve_shared_billing_registry_path(REPO_ROOT))
    guard.sync_all_sources(REPO_ROOT)
    app_id = str(getattr(app, "app_id", "") or "")
    entry_id = guard.reserve_batch(
        BatchReservationSpec(
            study_id=CENSUS_STUDY_ID,
            stage="real_hf_zoo_100k_10m_cpu_census",
            decorated_timeout_sec=CENSUS_CPU_TIMEOUT_SEC,
            n_workers=1,
            rate_usd_per_hr=CENSUS_CPU_RATE_USD_PER_HR,
        ),
        study_subcap_usd=CENSUS_STUDY_SUBCAP_USD,
        actual_worker_timeout_sec=CENSUS_CPU_TIMEOUT_SEC,
        app_id=app_id,
    )
    t0 = time.time()
    try:
        result = run_hf_real_zoo_census_remote.remote(
            max_children_per_parent=max_children_per_parent
        )
        actual_app_id = str(getattr(app, "app_id", "") or app_id)
        result["modal_app_id"] = actual_app_id
        guard.finalize_batch(
            entry_id,
            succeeded=True,
            worker_elapsed_secs=[time.time() - t0],
            app_id=actual_app_id,
        )
    except Exception as exc:
        guard.finalize_batch(
            entry_id,
            succeeded=False,
            error_summary=f"{type(exc).__name__}: {exc}",
            app_id=str(getattr(app, "app_id", "") or app_id),
        )
        raise
    result["shared_billing_summary"] = guard.sync_all_sources(REPO_ROOT)

    out_path = (REPO_ROOT / out_json).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    out_path.write_text(payload, encoding="utf-8")
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    print(
        json.dumps(
            {
                "modal_app_id": result.get("modal_app_id"),
                "elapsed_sec": result.get("elapsed_sec"),
                "out_json": str(out_path),
                "census_sha256": digest,
                "six_cell_summary": result.get("six_cell_size_x_modality_matrix"),
                "boundary_exclusions_count": len(result.get("explicit_boundary_exclusions", [])),
                "verified_parent_trees_count": len(result.get("verified_parent_trees", [])),
            },
            indent=2,
        )
    )
