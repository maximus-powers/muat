"""Frozen SafeTensors encoders and time-aligned speech pooling."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import Tensor
from torch.nn import functional as F

from .anchors import SETS, Row
from .geometry_ladder import (
    AST,
    AUDIO,
    BASE,
    LLAMA,
    SIGLIP,
    TARGET,
    VISION,
    WHISPER,
)

LAYER = -4


def load(repo: str, revision: str) -> tuple[Any, Any]:
    import transformers as hf

    auto, processor = hf.AutoModel, hf.AutoTokenizer
    if repo in AUDIO:
        processor = hf.AutoFeatureExtractor
    elif repo in VISION:
        processor = hf.AutoImageProcessor
        if repo == SIGLIP:
            auto = hf.SiglipVisionModel
    elif repo in (BASE, LLAMA, TARGET):
        auto = hf.AutoModelForCausalLM
    proc = processor.from_pretrained(
        repo, revision=revision, token=False, trust_remote_code=False
    )
    model = auto.from_pretrained(
        repo, revision=revision, token=False, trust_remote_code=False,
        use_safetensors=True, device_map={"": 0},
        torch_dtype=torch.bfloat16 if repo in (BASE, LLAMA, TARGET) else torch.float32,
    ).eval().requires_grad_(False)
    if repo == TARGET and model.config.hidden_size != 2048:
        raise ValueError("Unexpected target width")
    if repo not in (*VISION, *AUDIO):
        if proc.pad_token_id is None:
            proc.pad_token = proc.eos_token
        proc.padding_side = "right"
    return model, proc


def last_hidden(model: Any, ids: Tensor, mask: Tensor) -> Tensor:
    states = model.base_model(
        input_ids=ids, attention_mask=mask, output_hidden_states=True, use_cache=False
    ).hidden_states[LAYER]
    return states[torch.arange(len(ids), device=ids.device), mask.sum(1) - 1].float()


@torch.no_grad()
def text_vectors(model: Any, proc: Any, texts: list[str], causal: bool) -> Tensor:
    rows = []
    for i in range(0, len(texts), 16):
        batch = proc(
            texts[i:i + 16], padding=True, truncation=True, max_length=256,
            return_tensors="pt",
        ).to(model.device)
        mask = batch.attention_mask
        if causal:
            rows.append(last_hidden(model, batch.input_ids, mask))
        else:
            h = model(**batch).last_hidden_state.float()
            rows.append((h * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True))
    return torch.cat(rows)


def pool(
    hidden: Tensor, wave: Tensor, stride: int, width: int,
) -> tuple[Tensor, tuple[int, int]]:
    """Frame intervals are half-open, measured in 16 kHz waveform samples."""
    if wave.ndim != 1 or hidden.ndim != 2 or not wave.isfinite().all():
        raise ValueError("Invalid frame input")
    total = len(hidden)
    extent = (total - 1) * stride + width
    signal = F.pad(wave[:extent], (0, max(0, extent - len(wave))))
    energy = signal.unfold(0, width, stride).square().mean(-1)
    active = energy > 0.01 * energy.max()
    padding = torch.arange(total, device=wave.device) * stride >= len(wave)
    if not active.any() or (active & padding).any():
        raise ValueError("No active speech or padded silence retained")
    return hidden[active].float().mean(0), (int(active.sum()), total)


def audio(
    repo: str, model: Any, proc: Any, file: Path,
) -> tuple[Tensor, tuple[int, int]]:
    import soundfile as sf

    wave, rate = sf.read(file, dtype="float32")
    if rate != 16000 or wave.ndim != 1:
        raise ValueError("Expected mono 16 kHz")
    inputs = proc(wave, sampling_rate=rate, return_tensors="pt").to(model.device)
    samples = torch.as_tensor(wave, device=model.device)
    if repo == WHISPER:
        h = model.get_encoder()(inputs.input_features).last_hidden_state[0]
        stride = 2 * proc.hop_length
        return pool(h, samples, stride, stride)
    if repo == AST:
        cfg = model.config
        h = model(inputs.input_values).last_hidden_state[0, 2:]
        count = (cfg.max_length - cfg.patch_size) // cfg.time_stride + 1
        h = h.reshape(-1, count, h.size(-1)).mean(0)
        return pool(h, samples, cfg.time_stride * 160, (cfg.patch_size - 1) * 160 + 400)
    h = model(inputs.input_values).last_hidden_state[0]
    stride = width = 1
    for kernel, step in zip(model.config.conv_kernel, model.config.conv_stride,
                            strict=True):
        width += (kernel - 1) * stride
        stride *= step
    return pool(h, samples, stride, width)


@torch.no_grad()
def encode(
    repo: str, model: Any, proc: Any, files: list[Path],
) -> dict[str, Tensor]:
    from PIL import Image

    if repo in AUDIO:
        results = [audio(repo, model, proc, path) for path in files]
        rows, counts = zip(*results, strict=True)
        return {"vectors": torch.stack(rows), "frames": torch.tensor(counts)}
    batches = []
    for i in range(0, len(files), 16):
        images = []
        for path in files[i:i + 16]:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        values = proc(images=images, return_tensors="pt").pixel_values.to(model.device)
        h = model(pixel_values=values).last_hidden_state
        batches.append(h.mean((2, 3)) if h.ndim == 4 else h.mean(1))
    return {"vectors": torch.cat(batches)}


def atomic_tensors(path: Path, tensors: dict[str, Tensor], stamp: str) -> None:
    tmp = path.with_suffix(".tmp")
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(tmp),
              metadata={"stamp": stamp})
    tmp.replace(path)


def matches(path: Path, stamp: str) -> bool:
    if not path.is_file():
        return False
    with safe_open(path, framework="pt") as file:
        return file.metadata().get("stamp") == stamp


def extract(
    root: Path, media: Path, anchors: list[Row], repo: str, revision: str,
    stamp: str, commit: Callable[[], None], tests: dict[str, list[Row]] | None = None,
    *, require_cached: bool = False,
) -> dict[str, Tensor]:
    """Cache support and downstream splits independently under revision stamps."""
    key = repo.replace("/", "_")
    file = root / (key + ("_test" if tests else "") + ".safetensors")
    splits = SETS[:2] if repo in AUDIO else SETS[2:]
    items = [row for s in splits for row in tests[s]] if tests else []
    tag = json.dumps([stamp, revision, [row["file_sha"] for row in items]])
    cached = matches(file, tag)
    if require_cached and not cached:
        raise FileNotFoundError(f"Missing matching support cache for {repo}")
    if cached:
        tensors = load_file(file)
    else:
        model, proc = load(repo, revision)
        if repo in (*VISION, *AUDIO):
            ext = "wav" if repo in AUDIO else "png"
            paths = (
                [root / "held_out" / row["file"] for row in items]
                if tests else [media / f"{i}.{ext}" for i in range(128)]
            )
            tensors = encode(repo, model, proc, paths)
        else:
            texts = [row["caption"] for row in anchors]
            tensors = {"vectors": text_vectors(model, proc, texts,
                                                repo in (BASE, LLAMA, TARGET))}
            if repo == TARGET:
                cues = [row["audio_cue"] for row in anchors]
                tensors["speech"] = text_vectors(model, proc, cues, True)
        del model, proc
        tensors = {name: t.cpu() for name, t in tensors.items()}
        torch.cuda.empty_cache()
    expected = len(items) if tests else 128
    if not all(t.isfinite().all() and len(t) == expected for t in tensors.values()):
        raise ValueError(f"Malformed activation cache for {repo}")
    if repo in AUDIO:
        active, total = tensors["frames"].T
        if (active <= 0).any() or (active > total).any():
            raise ValueError("Invalid active frame count")
        if repo == WHISPER and (active == total).any():
            raise ValueError("Whisper retained padded frames")
    if not cached:
        atomic_tensors(file, tensors, tag)
        commit()
    return tensors
