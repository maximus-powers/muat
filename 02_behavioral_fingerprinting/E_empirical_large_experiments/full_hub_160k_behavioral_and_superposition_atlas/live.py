"""Collect native response tensors without opening any retrieval outcomes."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import requests
import torch
import transformers as tr
from PIL import Image

from catalog import FAMILIES, ROOT, Row
from headers import digest
from panel import media, observe, panel, sound

DTYPE = torch.bfloat16


def snapshot(row: Row, target: Path) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(
        row["repo"],
        revision=row["revision"],
        local_dir=target,
        allow_patterns=["*.json", "*.txt", "*.model", "*.tiktoken", "*.jinja"],
        max_workers=4,
    )

    def transfer(item: tuple[str, str]) -> None:
        file, oid = item
        dest = target / file
        url = f"https://huggingface.co/{row['repo']}/resolve/{row['revision']}/{file}"
        for attempt in range(5):
            sha = hashlib.sha256()
            try:
                with requests.get(
                    url,
                    headers={"Authorization": "Bearer " + os.environ["HF_TOKEN"]},
                    stream=True,
                    timeout=100,
                ) as resp:
                    resp.raise_for_status()
                    with dest.open("wb") as stream:
                        for chunk in resp.iter_content(4 << 20):
                            stream.write(chunk)
                            sha.update(chunk)
                if sha.hexdigest() == oid:
                    return
            except requests.RequestException:
                pass
            time.sleep(2**attempt)
        raise RuntimeError("failed verified weight transfer " + file)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(transfer, row["shards"].items()))


def native(cls: Any, path: Path) -> Any:
    return (
        cls.from_pretrained(
            path,
            trust_remote_code=False,
            local_files_only=True,
            dtype=DTYPE,
            weights_only=True,
        )
        .eval()
        .to("cuda")
    )


def paired(attr: str) -> list[str]:
    return [s for p in panel() for s in getattr(p, attr)]


def tokenize(tokenizer: Any, strings: list[str]) -> Any:
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    return tokenizer(
        strings, return_tensors="pt", padding=True, truncation=True, max_length=128
    ).to("cuda")


def pooled(hidden: Any, mask: Any) -> Any:
    return (
        hidden[torch.arange(len(mask), device=mask.device), mask.sum(1) - 1]
        .float()
        .cpu()
    )


def diagnostics() -> tuple[list[str], list[str]]:
    obj = json.loads((ROOT / "prompts.json").read_text())
    suites = sorted(obj)
    return suites, [t for s in suites for t in obj[s]["texts"]]


def likelihoods(hidden: Any, head: Any, b: Any) -> list[list[float]]:
    # Gather token log probabilities in bounded blocks. Avoid a full panel by vocabulary tensor.
    mask = b.attention_mask[:, 1:].bool()
    features = hidden[:, :-1][mask]
    labels = b.input_ids[:, 1:][mask]
    parts = []
    for x, y in zip(features.split(64), labels.split(64), strict=True):
        logits = head(x.to(head.weight.dtype)).float()
        parts.append(
            (logits.gather(1, y[:, None]).flatten() - logits.logsumexp(1)).cpu()
        )
    values = torch.cat(parts)
    if not values.isfinite().all() or not (mask.sum(1) > 0).all():
        raise ValueError("invalid likelihood")
    return [v.tolist() for v in torch.split(values, mask.sum(1).tolist())]


def language(
    model: Any, tokenizer: Any, group: int, backbone: Any = None
) -> tuple[Row, Row]:
    body = model.base_model if backbone is None else backbone

    def run(batch: Any) -> Any:
        return body(**batch, use_cache=False, return_dict=True).last_hidden_state

    views = {}
    for c, attr in [(0, "deductive_reasoning_prompt"), (4, "ocr_latex_or_code_text")]:
        if c == 4 and group != 4:
            continue
        strings = paired(attr)
        vectors = []
        for i in range(0, len(strings), 32):
            b = tokenize(tokenizer, strings[i : i + 32])
            vectors.append(pooled(run(b), b.attention_mask))
        views[FAMILIES[c]] = torch.cat(vectors).double().numpy()
    suites, prompts = diagnostics()
    logp = []
    for i in range(0, len(prompts), 8):
        b = tokenize(tokenizer, prompts[i : i + 8])
        logp.extend(likelihoods(run(b), model.get_output_embeddings(), b))
    return views, {s: logp[i * 4 : i * 4 + 4] for i, s in enumerate(suites)}


def encoder(path: Path) -> tuple[Row, Row]:
    model = native(tr.AutoModel, path)
    tok = tr.AutoTokenizer.from_pretrained(path, trust_remote_code=False)
    views = {}
    for chart, attr in [
        (5, "ocr_latex_or_code_text"),
        (0, "deductive_reasoning_prompt"),
    ]:
        strings = paired(attr)
        result = []
        for i in range(0, len(strings), 48):
            b = tokenize(tok, strings[i : i + 48])
            x = model(**b).last_hidden_state.float()
            result.append(
                (
                    (x * b.attention_mask[:, :, None]).sum(1)
                    / b.attention_mask.sum(1, keepdim=True)
                ).cpu()
            )
        views[FAMILIES[chart]] = torch.cat(result).double().numpy()
    return views, {}


def visual(path: Path) -> tuple[Row, Row]:
    model = native(tr.AutoModel, path)
    dual = hasattr(model, "text_model") and hasattr(model, "vision_model")
    proc = tr.AutoImageProcessor.from_pretrained(
        path, trust_remote_code=False, use_fast=True
    )
    imgs = paired("rendered_image_or_chart")
    result = []
    for i in range(0, len(imgs), 32):
        pixels = proc(
            images=[Image.open(media(p)).convert("RGB") for p in imgs[i : i + 32]],
            return_tensors="pt",
        ).pixel_values.to("cuda", DTYPE)
        out = (model.vision_model if dual else model)(pixel_values=pixels)
        result.append(
            (
                out.pooler_output
                if getattr(out, "pooler_output", None) is not None
                else out.last_hidden_state.mean(1)
            )
            .flatten(1)
            .float()
            .cpu()
        )
    views = {FAMILIES[2]: torch.cat(result).double().numpy()}
    if dual:
        tok = tr.AutoTokenizer.from_pretrained(path, trust_remote_code=False)
        result = []
        strings = paired("ocr_latex_or_code_text")
        for i in range(0, len(strings), 64):
            b = tok(
                strings[i : i + 64],
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=min(32, model.config.text_config.max_position_embeddings),
            ).to("cuda")
            result.append(
                model.text_model(
                    input_ids=b.input_ids, attention_mask=b.get("attention_mask")
                )
                .pooler_output.float()
                .cpu()
            )
        views[FAMILIES[5]] = torch.cat(result).double().numpy()
    return views, {}


def whisper(path: Path) -> tuple[Row, Row]:
    model = native(tr.WhisperForConditionalGeneration, path)
    proc = tr.WhisperProcessor.from_pretrained(path, trust_remote_code=False)
    strings = paired("spoken_audio")
    result = []
    for i in range(0, len(strings), 12):
        waves = [sound(p).astype("float32") for p in strings[i : i + 12]]
        features = proc.feature_extractor(
            waves, sampling_rate=16000, return_tensors="pt"
        ).input_features
        x = model.model.encoder(
            input_features=features.to("cuda", DTYPE)
        ).last_hidden_state
        result.append(x[:, :120].float().mean(1).cpu())
    views, logp = language(model, proc.tokenizer, 3, model.model.decoder)
    views[FAMILIES[3]] = torch.cat(result).double().numpy()
    return views, logp


def multimodal(path: Path, audio: bool) -> tuple[Row, Row]:
    cls = (
        tr.Qwen2AudioForConditionalGeneration
        if audio
        else tr.AutoModelForImageTextToText
    )
    model = native(cls, path)
    proc = tr.AutoProcessor.from_pretrained(path, trust_remote_code=False)
    proc.tokenizer.padding_side = "right"
    strings = paired("spoken_audio" if audio else "rendered_image_or_chart")
    visual_rows = []
    joint = []
    batch_size = 4 if audio else 8
    for i in range(0, len(strings), batch_size):
        part = strings[i : i + batch_size]
        prompts = [
            proc.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "audio" if audio else "image"},
                            {
                                "type": "text",
                                "text": "Which has more units, left or right?",
                            },
                        ],
                    }
                ],
                add_generation_prompt=True,
                tokenize=False,
            )
            for _ in part
        ]
        if (
            not audio
            and model.config.model_type == "qwen2_vl"
            and not all(isinstance(p, str) and "<|image_pad|>" in p for p in prompts)
        ):
            prompts = [
                "<|vision_start|><|image_pad|><|vision_end|>Which has more units, left or right?"
            ] * len(part)
        if audio:
            inputs = proc(
                text=prompts,
                audio=[sound(p).astype("float32") for p in part],
                sampling_rate=16000,
                return_tensors="pt",
                padding=True,
            )
        else:
            inputs = proc(
                text=prompts,
                images=[Image.open(media(p)).convert("RGB") for p in part],
                return_tensors="pt",
                padding=True,
            )
        if inputs.input_ids.numel() == 0:
            raise ValueError("empty multimodal sequence")
        for k, value in inputs.items():
            inputs[k] = value.to(
                device="cuda", dtype=DTYPE if value.is_floating_point() else value.dtype
            )
        if inputs.input_ids.dtype not in (torch.long, torch.int):
            raise ValueError("non-integral token ids")
        out = model(
            **inputs,
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
            **({} if audio else {"logits_to_keep": 1}),
        )
        joint.append(pooled(out.hidden_states[-1], inputs.attention_mask))
        if not audio:
            it = model.config.image_token_id
            for ids, h in zip(inputs.input_ids, out.hidden_states[0], strict=True):
                visual_rows.append(h[ids == it].float().mean(0).cpu())
    views, logp = language(
        model.language_model if audio else model,
        proc.tokenizer,
        3 if audio else 1,
        model.language_model.model
        if audio
        else (
            model.model.text_model
            if hasattr(model.model, "text_model")
            else model.model.language_model
        ),
    )
    views[FAMILIES[3 if audio else 1]] = torch.cat(joint).double().numpy()
    if not audio:
        views[FAMILIES[2]] = torch.stack(visual_rows).double().numpy()
    return views, logp


@torch.inference_mode()
def collect(row: Row, path: Path) -> tuple[Row, Row]:
    group = row["group"]
    if group == 2:
        return visual(path)
    if group == 5:
        return encoder(path)
    if group == 3 and row["repo"].startswith("openai/"):
        return whisper(path)
    if group in (1, 3):
        return multimodal(path, group == 3)
    if (row["parameters"] or 0) > 30_000_000_000:
        from streaming import streamed

        return streamed(path, row)
    model = native(tr.AutoModelForCausalLM, path)
    tokenizer = tr.AutoTokenizer.from_pretrained(path, trust_remote_code=False)
    return language(model, tokenizer, group)


def main(name: str) -> None:
    key = name.replace("/", "__")
    row = json.loads((ROOT / "pins" / (key + ".json")).read_text())
    if row["repo"] != name or row["group"] >= 6:
        raise ValueError("unregistered")
    dest = ROOT / ("paired" if row["group"] == 5 else "live")
    dest.mkdir(exist_ok=True)
    output = dest / (key + ".npz")
    if output.exists():
        raise FileExistsError("immutable response")
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        snapshot(row, path)
        loaded = time.monotonic()
        views, diagnostic = collect(row, path)
        for raw in views.values():
            observe(raw)
    meta = dict(
        repo=name,
        revision=row["revision"],
        pin=digest(row),
        charts=sorted(views),
        register=digest(json.loads((ROOT / "prompts.json").read_text())),
        gpu=torch.cuda.get_device_name(),
        download_s=loaded - start,
        total_s=time.monotonic() - start,
        peak_bytes=torch.cuda.max_memory_allocated(),
        weights_retained=0,
        trust_remote_code=False,
        shards=len(row["shards"]),
    )
    tmp_out = output.with_suffix(".part")
    with tmp_out.open("xb") as f:
        np.savez_compressed(
            f,
            meta=json.dumps(meta, sort_keys=True),
            diagnostic=json.dumps(diagnostic, allow_nan=False),
            **{k: v.astype(np.float32) for k, v in views.items()},
        )
    tmp_out.replace(output)
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
