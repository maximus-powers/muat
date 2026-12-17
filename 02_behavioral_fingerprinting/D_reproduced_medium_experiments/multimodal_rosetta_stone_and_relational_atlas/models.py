"""Pinned local snapshots and fixed feature extraction. No Hub lookup at inference."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from behavioral_fingerprinting.multimodal_rosetta_atlas import (
    Matrix,
    SingleStepDiffusionELBOChart,
)
from scenes import Scene

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT.parents[1] / "behavioral-fingerprinting"
CONFIG = json.loads(
    (PACKAGE / "configs/multimodal_rosetta_atlas_ablation.json").read_bytes()
)
BASE = Path("/vol/refinement_state/multimodal_rosetta_stone_and_relational_atlas")
LOCAL: dict[str, Any] = {"local_files_only": True, "trust_remote_code": False}


def verify_snapshots() -> None:
    expected = json.loads((ROOT / "results/snapshots.json").read_bytes())["files"]
    actual = {}
    for row in CONFIG["roster"]:
        rev = row["revision"]
        directory = BASE / "snapshots" / rev
        for path in directory.iterdir():
            if path.is_file():
                with path.open("rb") as stream:
                    actual[rev + "/" + path.name] = hashlib.file_digest(
                        stream, "sha256"
                    ).hexdigest()
    if actual != expected:
        raise ValueError("snapshot mismatch")


def load(row: dict[str, str], device: str) -> tuple[Any, Any]:
    from transformers import (
        AutoImageProcessor,
        AutoModel,
        AutoTokenizer,
        WhisperFeatureExtractor,
        WhisperModel,
    )

    path = str(BASE / "snapshots" / row["revision"])
    view = row["view"]
    processor: Any
    model: Any
    if view == "diffusion":
        from diffusers import DDPMScheduler, UNet2DModel

        processor = DDPMScheduler.from_pretrained(path, local_files_only=True)  # type: ignore[no-untyped-call]
        if processor.config.prediction_type != "epsilon":
            raise ValueError("epsilon prediction required")
        model = UNet2DModel.from_pretrained(  # type: ignore[no-untyped-call]
            path, local_files_only=True, use_safetensors=True
        )
    else:
        if view == "text":
            processor = AutoTokenizer.from_pretrained(path, **LOCAL)  # type: ignore[no-untyped-call]
            if processor.pad_token_id is None:
                processor.pad_token = processor.eos_token
            processor.padding_side = "right"
        elif view == "image":
            processor = AutoImageProcessor.from_pretrained(  # type: ignore[no-untyped-call]
                path, use_fast=False, **LOCAL
            )
        elif view == "audio":
            processor = WhisperFeatureExtractor.from_pretrained(path, **LOCAL)
        else:
            raise ValueError(view)
        cls = WhisperModel if view == "audio" else AutoModel
        model = cls.from_pretrained(path, use_safetensors=True, **LOCAL)
        if view == "audio":
            model = model.encoder
    return processor, model.eval().to(device)


@torch.inference_mode()
def encode(row: dict[str, str], scenes: list[Scene]) -> tuple[Matrix, dict[str, Any]]:
    processor, model = load(row, "cuda")
    view = row["view"]
    chart = SingleStepDiffusionELBOChart()
    batch_size = 4 if view == "diffusion" and model.config.sample_size > 32 else 16
    vectors = []
    drift = 0.0
    for i in range(0, len(scenes), batch_size):
        batch = scenes[i : i + batch_size]
        if view == "text":
            inputs = processor(
                [s.text.rstrip() for s in batch], padding=True, return_tensors="pt"
            ).to("cuda")
            hidden = model(**inputs, use_cache=False).last_hidden_state
            features = hidden[
                torch.arange(len(batch)), inputs.attention_mask.sum(1) - 1
            ]
        elif view == "image":
            inputs = processor(images=[s.image for s in batch], return_tensors="pt").to(
                "cuda"
            )
            features = model(**inputs).last_hidden_state[:, 0]
        elif view == "audio":
            mel = processor(
                [s.audio for s in batch], sampling_rate=16000, return_tensors="pt"
            ).input_features
            features = model(mel.to("cuda")).last_hidden_state[:, :50].mean(1)
        else:
            x = (
                torch.as_tensor(np.stack([s.image for s in batch]), device="cuda")
                .permute(0, 3, 1, 2)
                .float()
                / 127.5
                - 1
            )
            clean = torch.nn.functional.interpolate(
                x, size=model.config.sample_size, mode="bilinear", align_corners=False
            )
            noisy, noise = chart.corrupt(
                clean, float(processor.alphas_cumprod[chart.timestep])
            )
            prediction = model(noisy, chart.timestep).sample
            losses = chart.losses(prediction.double(), noise.double())
            rotated = chart.losses(
                prediction.double().flip(-1), noise.double().flip(-1)
            )
            drift = max(drift, float((losses - rotated).abs().max()))
            # Local contributions sum to the scalar noise MSE after averaging.
            features = torch.nn.functional.adaptive_avg_pool2d(
                (prediction - noise).square(), (8, 8)
            ).flatten(1)
        vectors.append(features.double().cpu().numpy())
    matrix = np.concatenate(vectors)
    if not np.isfinite(matrix).all():
        raise ValueError("invalid model outputs")
    info: dict[str, Any] = {
        "repo": row["repo"],
        "width": matrix.shape[1],
        "observations": len(matrix),
    }
    if view == "diffusion":
        info.update(mse_drift=drift, mean_mse=float(matrix.mean()))
    print(info, flush=True)
    return matrix, info
