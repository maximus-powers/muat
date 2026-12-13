"""Candidate conditions. The availability manifest determines eligibility."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

REFERENCES = {
    "facebook/dinov2-base",
    "google/siglip-base-patch16-224",
    "google/vit-base-patch16-224",
    "BAAI/bge-large-en-v1.5",
    "openai/whisper-small",
    "facebook/wav2vec2-base-960h",
    "Qwen/Qwen2.5-3B-Instruct",
}
MICRO = {
    "Qwen/Qwen2.5-0.5B",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "unsloth/Llama-3.2-1B",
    "unsloth/Llama-3.2-3B-Instruct",
    "facebook/dinov2-base",
    "google/vit-base-patch16-224",
    "BAAI/bge-large-en-v1.5",
    "openai/whisper-small",
}


@dataclass(frozen=True)
class Condition:
    repo: str
    family: str
    modality: str
    quantization: str

    @property
    def slug(self) -> str:
        return f"{self.repo.replace('/', '--')}-{self.modality}-{self.quantization}"

    @property
    def specialist_tag(self) -> str:
        name = self.repo.lower()
        for keyword, tag in (
            ("abliterated", "abliterated"),
            ("distill", "r1-distilled"),
            ("math", "math/code"),
            ("coder", "math/code"),
            ("instruct", "instruct"),
            ("hermes", "instruct"),
            ("-it", "instruct"),
        ):
            if keyword in name:
                return tag
        return "base"

    @property
    def shard(self) -> str:
        if self.modality != "llm":
            return "vision_embed_audio"
        return "llm_a" if self.family in ("qwen2", "mistral", "pythia") else "llm_b"

    @property
    def micro(self) -> bool:
        return self.repo in MICRO and self.quantization == (
            "bf16" if self.modality == "llm" else "fp32"
        )


def _models(template: str, sizes: str) -> list[str]:
    return [template.format(size) for size in sizes.split()]


LLMS = {
    "qwen2": [
        *[
            f"Qwen/Qwen2.5-{size}B{suffix}"
            for size in ("0.5", "1.5", "3", "7")
            for suffix in ("", "-Instruct")
        ],
        *[
            f"Qwen/Qwen2.5-{task}-{size}B-Instruct"
            for task in ("Coder", "Math")
            for size in ("1.5", "7")
        ],
        *_models("deepseek-ai/DeepSeek-R1-Distill-Qwen-{}B", "1.5 7"),
        "Qwen/Qwen2.5-Coder-3B-Instruct",
        "huihui-ai/Qwen2.5-0.5B-Instruct-abliterated-v3",
        "huihui-ai/Qwen2.5-7B-Instruct-abliterated-v2",
    ],
    "llama": [
        *_models("unsloth/Llama-3.2-{}", "1B 1B-Instruct 3B 3B-Instruct"),
        "NousResearch/Meta-Llama-3-8B",
        "NousResearch/Meta-Llama-3-8B-Instruct",
        "NousResearch/Hermes-3-Llama-3.1-8B",
        "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
        "huihui-ai/Llama-3.2-3B-Instruct-abliterated",
        "mlabonne/NeuralDaredevil-8B-abliterated",
    ],
    "mistral": [
        "mistralai/Mistral-7B-v0.1",
        "mistralai/Mistral-7B-Instruct-v0.2",
        "mistralai/Mistral-7B-Instruct-v0.3",
        "NousResearch/Nous-Hermes-2-Mistral-7B-DPO",
    ],
    "gemma2": [
        *_models("unsloth/gemma-2-{}", "2b 2b-it 9b 9b-it"),
    ],
    "phi3_olmo": [
        "microsoft/Phi-3.5-mini-instruct",
        "allenai/OLMo-2-0425-1B",
        "allenai/OLMo-2-0425-1B-Instruct",
        "allenai/OLMo-2-1124-7B-Instruct",
        *_models("HuggingFaceTB/SmolLM2-{}", "360M-Instruct 1.7B 1.7B-Instruct"),
    ],
    "pythia": _models("EleutherAI/pythia-{}", "160m 410m 1.4b 2.8b"),
}
TOWERS = {
    "clip": [
        "openai/clip-vit-large-patch14",
        "laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
    ],
    "siglip": _models(
        "google/siglip-{}", "base-patch16-224 base-patch16-256 large-patch16-256"
    ),
}
VISION = {
    "vit": [
        "google/vit-base-patch16-224",
        "google/vit-base-patch16-224-in21k",
        "google/vit-base-patch32-224-in21k",
        "google/vit-base-patch32-384",
        "google/vit-large-patch16-224-in21k",
    ],
    "beit": ["microsoft/beit-base-patch16-224"],
    "dinov2": _models(
        "facebook/dinov2-{}",
        "small base large with-registers-small with-registers-base "
        "with-registers-large",
    ),
    "resnet": _models("microsoft/resnet-{}", "18 34 50 152"),
    "convnext": [
        "facebook/convnext-small-224",
        *_models("facebook/convnextv2-{}-1k-224", "nano tiny base large"),
    ],
    "swin": _models("microsoft/swin-{}-patch4-window7-224", "tiny base"),
    **TOWERS,
}
TEXT = {
    "bge": _models("BAAI/bge-{}-en-v1.5", "small base large"),
    "gte": _models("thenlper/gte-{}", "small base large"),
    "e5": [
        *_models("intfloat/e5-{}-v2", "small base large"),
        *_models("intfloat/multilingual-e5-{}", "small base"),
    ],
    "sentence": [
        *_models("sentence-transformers/all-MiniLM-{}-v2", "L6 L12"),
        "sentence-transformers/all-mpnet-base-v2",
    ],
    "arctic": _models("Snowflake/snowflake-arctic-embed-{}", "xs s m l"),
    **TOWERS,
}
AUDIO = {
    "whisper": [
        *_models("openai/whisper-{}", "tiny base small medium large-v3-turbo"),
        "distil-whisper/distil-small.en",
    ],
    "wav2vec2": ["facebook/wav2vec2-base-960h"],
    "ast": ["MIT/ast-finetuned-audioset-10-10-0.4593"],
}


def roster() -> list[Condition]:
    rows = []
    for family, repos in LLMS.items():
        for i, repo in enumerate(repos):
            modes = ["bf16"]
            pair = i == 1 or (i == 3 and family in {"llama", "gemma2", "pythia"})
            if pair or repo == "Qwen/Qwen2.5-7B-Instruct":
                modes.append("nf4")
                if family not in ("phi3_olmo", "pythia"):
                    modes.append("int8")
            rows.extend(Condition(repo, family, "llm", mode) for mode in modes)
    for modality, groups in (("vision", VISION), ("text", TEXT), ("audio", AUDIO)):
        for family, repos in groups.items():
            for i, repo in enumerate(repos):
                modes = ["fp32"]
                if modality == "vision" and i == 0 and family != "resnet":
                    modes.extend(("bf16", "int8"))
                rows.extend(Condition(repo, family, modality, m) for m in modes)
    return rows


def verify(condition: Condition) -> dict[str, Any]:
    import transformers as hf
    from huggingface_hub import HfApi

    repo = condition.repo
    info = HfApi(token=False).model_info(repo, files_metadata=True, token=False)
    if info.private or info.gated or not re.fullmatch("[0-9a-f]{40}", info.sha):
        raise ValueError("Requires public immutable revision")
    weights = [
        f for f in info.siblings
        if re.fullmatch(r"model(-\d+-of-\d+)?\.safetensors", f.rfilename)
    ]
    if not weights or sum(f.size for f in weights) > 23_000_000_000:
        raise ValueError("Missing or oversized SafeTensors weights")
    config = hf.AutoConfig.from_pretrained(
        repo, token=False, revision=info.sha, trust_remote_code=False
    )
    auto = hf.AutoModelForCausalLM if condition.modality == "llm" else hf.AutoModel
    if type(config) not in auto._model_mapping:
        raise ValueError("No native architecture")
    native = auto._model_mapping[type(config)]
    if not native:
        raise ValueError("Missing native class")
    return {"revision_sha": info.sha, "model_type": config.model_type}
