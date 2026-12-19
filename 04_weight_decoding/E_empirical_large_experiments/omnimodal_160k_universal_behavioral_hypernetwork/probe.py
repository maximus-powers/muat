"""Evaluate the first native residual block, without loading later blocks."""

from __future__ import annotations
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any
import requests
import torch
import transformers as tr
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from weight_decoding.omnimodal_hypernetwork import (
    STRATA,
    StreamingProbeSketchAccumulator,
)
from prepare import BASE, ROOT, digest, require, write

DT = torch.bfloat16


def get_file(pin: dict[str, Any], name: str, folder: Path) -> Path:
    file = folder / name
    for attempt in range(4):
        try:
            url = (
                f"https://huggingface.co/{pin['repo']}/resolve/{pin['revision']}/{name}"
            )
            with requests.get(
                url,
                headers={"Authorization": "Bearer " + os.environ["HF_TOKEN"]},
                stream=True,
                timeout=100,
            ) as reply:
                if reply.status_code != 200:
                    raise ValueError((pin["repo"], name, reply.status_code))
                sha = hashlib.sha256()
                with file.open("wb") as handle:
                    for chunk in reply.iter_content(4 << 20):
                        handle.write(chunk)
                        sha.update(chunk)
                if name in pin["shards"]:
                    require(sha.hexdigest() == pin["shards"][name])
                return file
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise RuntimeError(f"Failed transfer {name}") from None
            time.sleep(2**attempt)
    raise RuntimeError("Unreachable")


def canonical(key: str) -> str:
    for prefix in (
        "model.language_model.",
        "language_model.model.",
        "model.",
        "gpt_neox.",
        "rwkv.",
        "backbone.",
    ):
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def wanted(key: str) -> bool:
    return canonical(key).startswith(
        ("embed_tokens.", "embeddings.", "embed_in.", "layers.0.", "blocks.0.")
    )


def load(pin: dict[str, Any], tmp: Path) -> tuple[Any, Any, Any, list[str]]:
    config = get_file(pin, "config.json", tmp)
    cfg = tr.AutoConfig.from_pretrained(tmp, trust_remote_code=False)
    vision = None
    if "Qwen2.5-VL" in pin["repo"]:
        from PIL import Image

        path = get_file(pin, "preprocessor_config.json", tmp)
        processor = tr.AutoImageProcessor.from_pretrained(path.parent, use_fast=False)
        pixels = processor(
            images=[Image.open(BASE.parent / "charts/0-0.png").convert("RGB")],
            return_tensors="pt",
        )
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
            Qwen2_5_VisionTransformerPretrainedModel,
        )

        tower = Qwen2_5_VisionTransformerPretrainedModel._from_config(
            cfg.vision_config, torch_dtype=DT
        ).eval()
        weights = {}
        for name in pin["files"]:
            path = get_file(pin, name, tmp)
            with safe_open(str(path), framework="pt") as f:
                for key in f.keys():
                    if key.startswith(("visual.", "model.visual.")):
                        weights[key.split("visual.")[1]] = f.get_tensor(key).clone()
            path.unlink()
        tower.load_state_dict(weights, strict=True)
        vision = tower.cuda()(
            pixels.pixel_values.to("cuda", DT), grid_thw=pixels.image_grid_thw.cuda()
        ).mean(0)
        del tower, weights
    if pin["group"] in (1, 3):
        raw = json.loads(config.read_text())
        text = raw.get("text_config", raw)
        cfg = tr.Qwen2Config(
            **{
                k: v
                for k, v in text.items()
                if k not in ("model_type", "rope_scaling", "vision_config")
            }
        )
    cfg.num_hidden_layers = 1
    if hasattr(cfg, "layer_types") and cfg.layer_types:
        cfg.layer_types = cfg.layer_types[:1]
    if hasattr(cfg, "num_layers"):
        cfg.num_layers = 1
    with tr.modeling_utils.no_init_weights():
        model = tr.AutoModel.from_config(
            cfg, torch_dtype=DT, trust_remote_code=False
        ).eval()
    required = {k for k in model.state_dict() if wanted(k)}
    weights = {}
    files = []
    for name in pin["files"][:3]:
        path = get_file(pin, name, tmp)
        files.append(name)
        if name.endswith(".bin"):
            raw_weights = torch.load(path, map_location="cpu", weights_only=True)
            weights.update(
                {canonical(k): v for k, v in raw_weights.items() if wanted(k)}
            )
            del raw_weights
        else:
            with safe_open(str(path), framework="pt") as f:
                for key in f.keys():
                    if wanted(key):
                        weights[canonical(key)] = f.get_tensor(key).clone()
        path.unlink()
        if required and required <= weights.keys():
            break
    if not required or not required <= weights.keys():
        raise ValueError(
            (
                "incomplete first layer",
                sorted(required - weights.keys())[:10],
                sorted(weights)[:10],
                list(model.state_dict())[:8],
            )
        )
    model.load_state_dict(weights, strict=False)
    block = model.blocks[0] if hasattr(model, "blocks") else model.layers[0]
    return model.cuda(), block, vision, files


def coords(width: int, n: int) -> Any:
    return torch.arange(n, device="cuda") * width // n


def projected(x: Any, n: int) -> Any:
    p = x.float()
    return p.index_select(-1, coords(p.size(-1), n)) / p.square().mean(
        -1, keepdim=True
    ).sqrt().clamp_min(1e-6)


def kv(
    block: Any, model: Any, context: Any, last: Any, positions: Any, induction: bool
) -> Any:
    """Single-query grouped attention. Keep prefix keys and values across batches."""
    key, value = context
    att = block.self_attn
    w = att.head_dim
    t = block.input_layernorm(last)
    q = att.q_proj(t).view(len(t), -1, w)
    k = att.k_proj(t).view(len(t), -1, w)
    v = att.v_proj(t).view(len(t), -1, w)
    inv = model.rotary_emb.inv_freq

    def rotate(a: Any, pos: Any) -> Any:
        angles = (pos.float()[:, None] * inv[None]).repeat(1, 2)[:, None, :]
        u, b = a.chunk(2, -1)
        return (a * angles.cos() + torch.cat([-b, u], -1) * angles.sin()).to(DT)

    q = rotate(q, positions)
    keys = [key.expand(len(q), -1, -1, -1)]
    vals = [value.expand(len(q), -1, -1, -1)]
    if induction:
        keys.append(rotate(k, torch.full_like(positions, key.size(2)))[:, :, None])
        vals.append(v[:, :, None])
    keys.append(rotate(k, positions)[:, :, None])
    vals.append(v[:, :, None])
    key = torch.cat(keys, 2)
    value = torch.cat(vals, 2)
    groups = q.size(1) // key.size(1)
    scores = (
        q.reshape(len(t), -1, groups, w) @ key.transpose(-2, -1)
    ).float() * att.scaling
    out = (scores.softmax(-1).to(DT) @ value).reshape(len(t), -1)
    h = last + att.o_proj(out)
    return h + block.mlp(block.post_attention_layernorm(h))


def cache(block: Any, model: Any, first: Any) -> Any:
    a = block.self_attn
    u = block.input_layernorm(first)
    k = a.k_proj(u).view(len(u), -1, a.head_dim)
    v = a.v_proj(u).view_as(k)
    angles = (
        torch.arange(len(u), device="cuda")[:, None] * model.rotary_emb.inv_freq[None]
    ).repeat(1, 2)[:, None, :]
    x, y = k.chunk(2, -1)
    k = (k * angles.cos() + torch.cat([-y, x], -1) * angles.sin()).to(DT)
    return k.transpose(0, 1)[None], v.transpose(0, 1)[None]


def main(i: int) -> None:
    start = time.time()
    job = json.loads((ROOT / "jobs.json").read_text())[i]
    pin = json.loads(
        (BASE.parent / "pins" / (job["repo"].replace("/", "__") + ".json")).read_text()
    )
    require(
        pin["revision"] == job["revision"]
        and pin["repo"] == job["repo"]
        and job["split"] in ("fit", "val")
    )
    screen = json.loads((ROOT / "screen.json").read_text())
    require(
        not any(screen["hits"].values())
        and digest(ROOT / "bank.safetensors") == screen["sha256"]
    )
    states = load_file(str(ROOT / "bank.safetensors"))["states"].long()
    print(i, job["repo"], flush=True)
    with tempfile.TemporaryDirectory() as d:
        model, block, vision, files = load(pin, Path(d))
    emb = model.get_input_embeddings()
    width = emb.weight.size(1)
    limit = emb.weight.size(0)
    fast = model.config.model_type in ("qwen2", "llama", "mistral") and not getattr(
        model.config, "rope_scaling", None
    )
    print(model.config.model_type, width, limit, fast, flush=True)
    full = StreamingProbeSketchAccumulator(64, 1, 16)
    small = StreamingProbeSketchAccumulator(64, 1, 16)
    for acc in (full, small):
        acc.gram = acc.gram.cuda()
        acc.cross = acc.cross.cuda()
    captured = []

    def capture(module: Any, args: Any, value: Any) -> None:
        captured.append((value[0] if isinstance(value, tuple) else value)[:, -1])

    hook = block.register_forward_hook(capture)
    torch.cuda.reset_peak_memory_stats()
    init = torch.cuda.memory_allocated()
    for prefix, tokens in enumerate(screen["prefix_ids"]):
        ids = torch.tensor(tokens, device="cuda") % limit
        first = emb(ids)
        if vision is not None:
            first = torch.cat((vision[None].to(first), first))
        idx = torch.where(states[:, 2] == prefix)[0]
        group = int(states[idx[0], 0])
        context = cache(block, model, first) if fast else None
        for subset in idx.split(1024 if fast else (128 if width > 3072 else 256)):
            s = states[subset].cuda()
            last = emb(s[:, 1] % limit)
            if fast:
                result = kv(block, model, context, last, s[:, 3], prefix == 1)
            else:
                inputs = torch.cat(
                    (
                        first.expand(len(last), -1, -1),
                        last[:, None].expand(-1, 2 if prefix == 1 else 1, -1),
                    ),
                    1,
                )
                kwargs: dict[str, Any] = {}
                if model.config.model_type not in ("rwkv", "falcon_mamba", "mamba"):
                    pos = (
                        torch.arange(inputs.size(1), device="cuda")
                        .expand(len(last), -1)
                        .clone()
                    )
                    pos[:, -1] = s[:, 3]
                    kwargs["position_ids"] = pos
                model(inputs_embeds=inputs, use_cache=False, **kwargs)
                result = captured.pop()
            x = projected(last, 64)
            y = projected(result - last, 16)[:, None]
            full.update(STRATA[group], x, y)
            which = (subset % 4 == 0).cuda()
            if which.any():
                small.update(STRATA[group], x[which], y[which])
    hook.remove()
    require(
        sum(full.counts.values()) == 1048576 and sum(small.counts.values()) == 262144
    )
    peak = torch.cuda.max_memory_allocated() - init
    file = ROOT / "sketches" / f"{i:03d}.safetensors"
    save_file(
        dict(
            gram=full.gram.cpu(),
            cross=full.cross.cpu(),
            summary=full.summary().cpu(),
            quarter=small.summary().cpu(),
        ),
        str(file),
    )
    write(
        ROOT / "receipts" / f"{i:03d}.json",
        dict(
            **job,
            gpu=torch.cuda.get_device_name(),
            host=os.environ.get("MODAL_TASK_ID"),
            start=start,
            end=time.time(),
            fast=fast,
            vision=vision is not None,
            files={n: pin["shards"][n] for n in files},
            width=width,
            vocab=limit,
            counts=full.counts,
            quarter=small.counts,
            peak=peak,
            bank=screen["sha256"],
            sha256=digest(file),
        ),
    )
    print(i, "ok", peak, time.time() - start)


if __name__ == "__main__":
    with torch.inference_mode():
        main(int(sys.argv[1]))
