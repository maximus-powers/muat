"""Stream Qwen2 weights from verified safetensors, including oversized MLPs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from torch import Tensor
from torch.nn import functional as F

from .capture import batch, gaps
from .panel import trajectory

LIMIT = 1_100_000_000


def digest(path: Path) -> str:
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


class Projection(torch.nn.Module):
    """Only transfer a bounded number of output channels at a time."""

    def __init__(self, weight: Tensor, bias: Tensor | None):
        super().__init__()
        self.weight = weight
        self.bias = bias

    def forward(self, x: Tensor) -> Tensor:
        out = x.new_empty((*x.shape[:-1], self.weight.size(0)))
        for i in range(0, self.weight.size(0), 1024):
            bias = None if self.bias is None else self.bias[i : i + 1024].to(x.device)
            out[..., i : i + 1024] = F.linear(
                x, self.weight[i : i + 1024].to(x.device), bias
            )
        return out


@torch.inference_mode()
def streamed(
    folder: Path,
    hashes: dict[str, str],
    cfg: Any,
    ids: Tensor,
    mask: Tensor,
    device: str = "cuda",
    *,
    token_traces: list[list[float]] | None = None,
) -> Tensor:
    from transformers.models.qwen2.modeling_qwen2 import (
        Qwen2DecoderLayer,
        Qwen2RMSNorm,
        Qwen2RotaryEmbedding,
    )

    if cfg.model_type != "qwen2" or getattr(cfg, "use_sliding_window", False):
        raise ValueError("Full attention Qwen2 required")
    cfg._attn_implementation = "sdpa"
    index = folder / "model.safetensors.index.json"
    if index.exists():
        mapping = json.loads(index.read_text())["weight_map"]
    else:
        with safe_open(folder / "model.safetensors", framework="pt") as handle:  # type: ignore[no-untyped-call]
            mapping = dict.fromkeys(handle.keys(), "model.safetensors")
    if set(mapping.values()) != set(hashes):
        raise ValueError("Unbound weights")
    seen = set()

    def tensor(key: str) -> Tensor:
        name = mapping[key]
        if name not in seen:
            if Path(name).name != name or digest(folder / name) != hashes[name]:
                raise ValueError("Weight file digest mismatch")
            seen.add(name)
        with safe_open(folder / name, framework="pt") as f:  # type: ignore[no-untyped-call]
            result: Tensor = f.get_tensor(key)
            return result

    x = F.embedding(ids, tensor("model.embed_tokens.weight"))
    positions = torch.arange(ids.size(1), device=device)[None]
    rotary = Qwen2RotaryEmbedding(cfg).to(device)
    angles = rotary(x[:1].to(device), positions)
    for i in range(cfg.num_hidden_layers):
        with torch.device("meta"):
            block = Qwen2DecoderLayer(cfg, i)
        prefix = f"model.layers.{i}."
        for key, module in list(block.named_modules()):
            if isinstance(module, torch.nn.Linear):
                bias = (
                    tensor(prefix + key + ".bias") if module.bias is not None else None
                )
                block.set_submodule(
                    key, Projection(tensor(prefix + key + ".weight"), bias)
                )
            elif isinstance(module, Qwen2RMSNorm):
                module.load_state_dict(
                    {"weight": tensor(prefix + key + ".weight").to(device)}, assign=True
                )
        block.eval()
        for part in torch.split(x, 12):
            part.copy_(
                block(
                    part.to(device), position_embeddings=angles, use_cache=False
                ).cpu()
            )
        del block
    norm = Qwen2RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
    norm.load_state_dict({"weight": tensor("model.norm.weight")}, assign=True)
    h = norm(x[:, :-1][mask])
    head = tensor(
        "model.embed_tokens.weight" if cfg.tie_word_embeddings else "lm_head.weight"
    )
    truth = ids[:, 1:][mask]
    z = torch.full((len(h),), -torch.inf, device=device)
    for j in range(0, len(head), 2048):
        w = head[j : j + 2048].to(device).float()
        for start in range(0, len(h), 256):
            section = z[start : start + 256]
            logits = F.linear(h[start : start + 256].to(device).float(), w)
            section.copy_(torch.logaddexp(section, logits.logsumexp(-1)))
        del w
    lp = (h.float() * head[truth].float()).sum(1) - z.cpu()
    if not torch.isfinite(lp).all() or float(lp.max()) > 0.001:
        raise ValueError("Invalid streamed log probability")
    parts = lp.clamp_max(0).split(mask.sum(1).tolist())
    if token_traces is not None:
        token_traces.extend(v[:-1].tolist() for v in parts)
    return torch.stack([v.mean() for v in parts])


def giant(
    folder: Path, name: str, twins: dict[str, tuple[str, str]]
) -> tuple[Tensor, int, dict[str, float]]:
    from transformers import AutoConfig, AutoTokenizer

    if name not in ("32B", "72B", "r1-32B"):
        raise ValueError(name)
    spec = json.loads(Path(__file__).with_name("models.json").read_text())[name]
    cfg = AutoConfig.from_pretrained(
        folder, trust_remote_code=False, local_files_only=True
    )
    tok = AutoTokenizer.from_pretrained(
        folder, trust_remote_code=False, local_files_only=True
    )
    pairs = [
        ("Repeat the supplied passage.", text)
        for task in sorted(twins)
        for text in twins[task]
    ]
    ids, mask = batch(tok, pairs)
    traces: list[list[float]] = []
    streamed(folder, spec["weights"], cfg, ids, mask, token_traces=traces)
    mink = gaps(
        name,
        {
            task: (traces[2 * i], traces[2 * i + 1])
            for i, task in enumerate(sorted(twins))
        },
    )
    ids, mask = batch(tok, [trajectory(i) for i in range(320)])
    torch.cuda.reset_peak_memory_stats()
    values = streamed(folder, spec["weights"], cfg, ids, mask)
    peak = torch.cuda.memory_stats()["active_bytes.all.peak"]
    if peak >= LIMIT:
        raise MemoryError(peak)
    return values, peak, mink
