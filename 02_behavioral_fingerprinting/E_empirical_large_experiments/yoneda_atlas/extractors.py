"""One immutable HF revision per extraction, with disposable weight storage."""

from __future__ import annotations

import gc
import json
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from behavioral_fingerprinting import (
    BANK_VERSION,
    DualChannelAnchorExtractor,
    RosettaProbeBank,
    compute_double_centered_cka_kernel,
    masked_non_silence_pool,
)
from behavioral_fingerprinting.capability_panel import CAPABILITY_PANEL, panel_accuracy
from behavioral_fingerprinting.scoring import score_sequences
from roster import REFERENCES, TOWERS, Condition


def _load(c: Condition, sha: str, cache: str):
    import torch
    import transformers as hf

    args = {"revision": sha, "cache_dir": cache, "token": False}
    auto = hf.AutoModel
    processor = hf.AutoTokenizer
    if c.modality == "llm":
        auto = hf.AutoModelForCausalLM
    elif c.modality == "vision":
        processor = hf.AutoImageProcessor
    elif c.modality == "audio":
        processor = hf.AutoFeatureExtractor
    if c.family in TOWERS:
        auto = {
            ("clip", "vision"): hf.CLIPVisionModel,
            ("clip", "text"): hf.CLIPTextModel,
            ("siglip", "vision"): hf.SiglipVisionModel,
            ("siglip", "text"): hf.SiglipTextModel,
        }[c.family, c.modality]
    proc = processor.from_pretrained(c.repo, trust_remote_code=False, **args)
    quant = c.quantization
    if quant in {"int8", "nf4"}:
        args["quantization_config"] = hf.BitsAndBytesConfig(
            load_in_8bit=quant == "int8", load_in_4bit=quant == "nf4",
            bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
        )
    model = auto.from_pretrained(
        c.repo, trust_remote_code=False, use_safetensors=True, device_map={"": 0},
        torch_dtype=torch.float32 if quant == "fp32" else torch.bfloat16, **args,
    ).eval()
    if quant in {"int8", "nf4"} and not any(
        "bitsandbytes" in type(layer).__module__ for layer in model.modules()
    ):
        raise ValueError("No eligible quantized layer")
    return model, proc


def _audio(model, proc, family: str, file: Path):
    import soundfile as sf
    import torch
    from torch.nn.functional import adaptive_max_pool1d, pad

    wave, rate = sf.read(file, dtype="float32")
    samples = torch.tensor(wave, device=model.device).abs()
    if family == "ast":
        # AST uses 16-frame patches with a frequency-major token ordering.
        inputs = proc(wave, sampling_rate=rate, return_tensors="pt")
        h = model(inputs.input_values.to(model.device)).last_hidden_state[:, 2:]
        cfg = model.config
        time = (cfg.max_length - cfg.patch_size) // cfg.time_stride + 1
        padded = cfg.max_length * 160
        h = h.reshape(1, -1, time, h.size(-1)).mean(1)
    elif family == "whisper":
        features = proc(wave, sampling_rate=rate, return_tensors="pt").input_features
        h = model.get_encoder()(features.to(model.device)).last_hidden_state
        padded = proc.n_samples
    else:
        features = proc(wave, sampling_rate=rate, return_tensors="pt").input_values
        h = model(features.to(model.device)).last_hidden_state
        padded = len(wave)
    signal = pad(samples[:padded], (0, max(0, padded - len(wave))))
    energy = adaptive_max_pool1d(signal[None, None], h.size(1))[0]
    active = energy > energy.amax() * 0.01
    if padded > len(wave) + padded // h.size(1) and active.all():
        raise ValueError("Padded audio frames retained")
    return masked_non_silence_pool(h, active), [int(active.sum()), h.size(1)]


def _responses(c: Condition, root: Path, model, proc):
    import torch
    from PIL import Image

    bank = RosettaProbeBank()
    captions = [a.caption for a in bank.concepts]
    path = root / "media"
    frames = []
    rows = []
    if c.modality == "audio":
        for i in range(128):
            vector, counts = _audio(model, proc, c.family, path / f"{i}.wav")
            rows.append(vector.cpu())
            frames.append(counts)
    else:
        if c.modality == "llm":
            captions.extend(p.prompt for p in bank.diagnostics)
            if proc.pad_token_id is None:
                proc.pad_token = proc.eos_token
            proc.padding_side = "right"
        for i in range(0, len(captions), 8):
            if c.modality == "vision":
                images = []
                for j in range(i, i + 8):
                    with Image.open(path / f"{j}.png") as image:
                        images.append(image.convert("RGB"))
                batch = proc(images=images, return_tensors="pt")
                pixels = batch.pixel_values.to(model.device, model.dtype)
                h = model(pixel_values=pixels).last_hidden_state
                vector = h.mean((2, 3)) if h.ndim == 4 else h.mean(1)
            else:
                batch = proc(
                    captions[i:i + 8], padding=True, return_tensors="pt"
                ).to(model.device)
                backbone = model.base_model if c.modality == "llm" else model
                h = backbone(**batch).last_hidden_state
                if c.modality == "llm":
                    pos = batch.attention_mask.sum(-1) - 1
                    vector = h[torch.arange(len(h), device=h.device), pos]
                else:
                    vector = masked_non_silence_pool(h, batch.attention_mask)
            rows.append(vector.float().cpu())
    return torch.cat(rows), frames


def _measure(c: Condition, root: Path, sha: str, cache: str):
    import torch

    model, proc = _load(c, sha, cache)
    with torch.inference_mode():
        raw, frames = _responses(c, root, model, proc)
        tensors = {"raw": raw, "K_128": compute_double_centered_cka_kernel(raw[:128])}
        scores = None
        acc = None
        if c.modality == "llm":
            scores = torch.zeros(256, 4)
            scores[128:] = score_sequences(model, proc, RosettaProbeBank.diagnostics)
            tensors["byte_nll"] = scores
            tensors["K_256"] = compute_double_centered_cka_kernel(raw)
            outcome = score_sequences(model, proc, CAPABILITY_PANEL)
            acc = panel_accuracy(outcome.tolist())
            tensors["panel_nll"] = outcome
        tensors["tokens"] = DualChannelAnchorExtractor()(
            raw, torch.arange(len(raw)), scores
        )
        if not all(t.isfinite().all() for t in tensors.values()):
            raise ValueError("Nonfinite checkpoint")
        metadata = {
            **asdict(c), "revision_sha": sha, "bank": BANK_VERSION,
            "slug": c.slug, "specialist_tag": c.specialist_tag,
            "param_count": model.num_parameters(), "y_acc": acc,
            "vocab_size": getattr(model.config, "vocab_size", None),
            "architecture": model.config.model_type, "frames": frames,
        }
        return metadata, tensors


def ready(root: Path, c: Condition, sha: str, stamp: str) -> bool:
    base = root / "models" / c.slug
    record = Path(f"{base}.json")
    if not record.exists() or not Path(f"{base}.safetensors").exists():
        return False
    try:
        meta = json.loads(record.read_text())
    except json.JSONDecodeError:
        return False
    if meta.get("stamp") != stamp:
        return False
    if c.repo in REFERENCES and c.quantization in ("bf16", "fp32"):
        target = root / "anchor_activations" / f"{c.slug}.safetensors"
        if not target.exists():
            return False
    return meta.get("revision_sha") == sha and meta.get("bank") == BANK_VERSION


def _save(path: Path, tensors: dict[str, Any]) -> None:
    from safetensors.torch import save_file

    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    save_file(tensors, str(tmp))
    tmp.replace(path)


def extract(root: Path, c: Condition, sha: str, stamp: str) -> None:
    import torch

    start = time.monotonic()
    try:
        with tempfile.TemporaryDirectory() as cache:
            metadata, tensors = _measure(c, root, sha, cache)
    finally:
        gc.collect()
        torch.cuda.empty_cache()
    base = root / "models" / c.slug
    _save(Path(f"{base}.safetensors"), tensors)
    if c.repo in REFERENCES and c.quantization in ("bf16", "fp32"):
        path = root / "anchor_activations" / f"{c.slug}.safetensors"
        _save(path, {"activations": tensors["raw"][:128].clone()})
    metadata["stamp"] = stamp
    metadata["wall_seconds"] = time.monotonic() - start
    tmp = Path(f"{base}.tmp")
    tmp.write_text(json.dumps(metadata, allow_nan=False))
    tmp.replace(Path(f"{base}.json"))
