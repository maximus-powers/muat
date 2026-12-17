"""Re-extract the open minimal pairs with pinned, digest-checked checkpoints."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

import requests
import torch
from scenes import CALIBRATION, Pair, pairs, render
from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoTokenizer,
    WhisperFeatureExtractor,
    WhisperModel,
)

Row = dict[str, Any]


def fresh_pairs(continuation: bool, study_seed: int = 928743) -> list[Pair]:
    # Keep the fitted active anchors. Exclude every prior open scene from new queries.
    old = pairs(192, 1747)
    seen = set(CALIBRATION).union(c for pair in old for c in pair)
    new: list[Pair] = []
    for seed in range(771345, 771365):
        for i in range(1, 193):
            pair = pairs(i, seed)[-1]
            if seen.isdisjoint(pair):
                new.append(pair)
                seen.update(pair)
                if len(new) == 64:
                    if not continuation:
                        return list(old[:128]) + new
                    future: list[Pair] = []
                    for s in range(study_seed, study_seed + 20):
                        for j in range(1, 193):
                            candidate = pairs(j, s)[-1]
                            # Both endpoints share the band and tempo. Split by
                            # their parity so the two continuations cannot overlap.
                            band, tempo = candidate[0][-2:]
                            group = {928743: 0, 928745: 1}[study_seed]
                            if (band + tempo) % 2 == group and seen.isdisjoint(
                                candidate
                            ):
                                future.append(candidate)
                                seen.update(candidate)
                                if len(future) == 96:
                                    return list(old[:128]) + future
                    raise ValueError("continuation exhausted")
    raise ValueError("scene exhaustion")


def extract(
    rows: list[Row], *, continuation: bool = False, study_seed: int = 928743
) -> Row:
    import numpy as np
    from scipy.spatial.distance import cdist  # type: ignore[import-untyped]

    bank = fresh_pairs(continuation, study_seed)
    scenes = [render(c) for pair in bank for c in pair]
    panel = json.loads(
        (
            Path(
                "/opt/repo/02_behavioral_fingerprinting/D_reproduced_medium_experiments/multimodal_rosetta_stone_and_relational_atlas/results/panel.json"
            )
            if continuation
            else Path("/opt/study/rosetta/panel.json")
        ).read_bytes()
    )
    output: Row = {"panel": panel, "views": {}, "digests": {}}
    for view, name in (
        ("text", "EleutherAI/pythia-160m"),
        ("image", "google/vit-base-patch16-384"),
        ("audio", "openai/whisper-base"),
    ):
        row = next(r for r in rows if r["repo"] == name and r["stage"] == 1)
        import re

        revision = row["revision"]
        if row["trust_remote_code"] is not False or not re.fullmatch(
            "[a-f0-9]{40}", revision
        ):
            raise ValueError("unverified checkpoint")
        api = requests.get(
            f"https://huggingface.co/api/models/{name}/revision/{revision}",
            params={"blobs": "true"},
            timeout=30,
        )
        api.raise_for_status()
        digest = next(
            s["lfs"]["sha256"]
            for s in api.json()["siblings"]
            if s["rfilename"] == "model.safetensors"
        )
        output["digests"][name] = digest
        with tempfile.TemporaryDirectory() as tmp:
            for f in ["config.json", "model.safetensors"] + (
                ["tokenizer.json", "tokenizer_config.json"]
                if view == "text"
                else ["preprocessor_config.json"]
            ):
                with (
                    requests.get(
                        f"https://huggingface.co/{name}/resolve/{revision}/{f}",
                        stream=True,
                        timeout=90,
                    ) as response,
                    (Path(tmp) / f).open("wb") as handle,
                ):
                    response.raise_for_status()
                    sha = hashlib.sha256()
                    for block in response.iter_content(2**20):
                        sha.update(block)
                        handle.write(block)
                    if f == "model.safetensors" and sha.hexdigest() != digest:
                        raise ValueError("digest")
            kw: Row = {"local_files_only": True, "trust_remote_code": False}
            model = (
                (WhisperModel if view == "audio" else AutoModel)
                .from_pretrained(tmp, use_safetensors=True, **kw)
                .eval()
                .cuda()
            )
            processor_types: dict[str, Any] = {
                "audio": WhisperFeatureExtractor,
                "text": AutoTokenizer,
                "image": AutoImageProcessor,
            }
            proc = processor_types[view].from_pretrained(tmp, **kw)
            if view == "text":
                proc.pad_token = proc.eos_token
            vectors = []
            for i in range(0, len(scenes), 16):
                group = scenes[i : i + 16]
                if view == "text":
                    inputs = proc(
                        [s.text.rstrip() for s in group],
                        padding=True,
                        return_tensors="pt",
                    ).to("cuda")
                    features = model(**inputs, use_cache=False).last_hidden_state[
                        torch.arange(len(group)), inputs.attention_mask.sum(1) - 1
                    ]
                elif view == "image":
                    features = model(
                        **proc(images=[s.image for s in group], return_tensors="pt").to(
                            "cuda"
                        )
                    ).last_hidden_state[:, 0]
                else:
                    mel = proc(
                        [s.audio for s in group],
                        sampling_rate=16000,
                        return_tensors="pt",
                    ).input_features
                    features = (
                        model.encoder(mel.cuda()).last_hidden_state[:, :50].mean(1)
                    )
                vectors.append(features.float().cpu().numpy())
            x = np.concatenate(vectors)
            # Binary cosine-softmax log odds for each bridge endpoint pair.
            scores = 1 - cdist(x, x[:256], "cosine")
            odds = scores[:, 1::2] - scores[:, ::2]
            diffs = x[1::2] - x[::2]
            output["views"][view] = {
                "contrast": (odds[1::2] - odds[::2]).tolist(),
                "relative": ((scores[1::2, 1::2] + scores[::2, ::2]) / 2).tolist(),
                "difference": (1 - cdist(diffs, diffs[:128], "cosine")).tolist(),
            }
            print(view, x.shape, flush=True)
            del model
    return output
