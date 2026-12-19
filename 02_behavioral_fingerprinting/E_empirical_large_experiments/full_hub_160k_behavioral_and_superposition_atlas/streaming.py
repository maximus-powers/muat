"""Read Qwen2 tensor groups from verified shards, retiring them after last use."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2DecoderLayer,
    Qwen2RMSNorm,
    Qwen2RotaryEmbedding,
)

from catalog import FAMILIES, Row


class Blocks:
    def __init__(self, path: Path, row: Row) -> None:
        self.path = path
        if len(row["files"]) == 1:
            with safe_open(path / row["files"][0], framework="pt") as handle:
                self.remaining = {k: row["files"][0] for k in handle.keys()}
        else:
            self.remaining = json.loads(
                (path / "model.safetensors.index.json").read_text()
            )["weight_map"]
        if set(self.remaining.values()) != set(row["shards"]):
            raise ValueError("shard map")

    def pop(self, prefix: str) -> Row:
        records = {}
        for key in sorted(self.remaining):
            if not key.startswith(prefix):
                continue
            file = self.remaining.pop(key)
            with safe_open(self.path / file, framework="pt", device="cpu") as handle:
                value = handle.get_tensor(key)
                if value.dtype != torch.bfloat16:
                    raise ValueError("expected native BF16")
                records[key[len(prefix) :]] = value.cuda()
            if file not in self.remaining.values():
                (self.path / file).unlink()
        if not records:
            raise ValueError("missing decoder block")
        return records


def streamed(path: Path, row: Row) -> tuple[Row, Row]:
    from live import diagnostics, likelihoods, paired, pooled, tokenize

    config = AutoConfig.from_pretrained(path, trust_remote_code=False)
    if (
        config.model_type != "qwen2"
        or config.use_sliding_window
        or getattr(config, "auto_map", None)
    ):
        raise ValueError("unsupported stream")
    config._attn_implementation = "sdpa"
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
    suites, prompts = diagnostics()
    from transformers.masking_utils import create_causal_mask

    probes = paired("deductive_reasoning_prompt")
    batches = [tokenize(tok, probes[i : i + 32]) for i in range(0, len(probes), 32)]
    n = len(batches)
    batches.extend(tokenize(tok, prompts[i : i + 8]) for i in range(0, len(prompts), 8))
    blocks = Blocks(path, row)
    emb = blocks.pop("model.embed_tokens.")["weight"]
    xs = [torch.nn.functional.embedding(b.input_ids, emb) for b in batches]
    tied = emb if config.tie_word_embeddings else None
    del emb
    rotary = Qwen2RotaryEmbedding(config, device="cuda")
    for i in range(config.num_hidden_layers):
        with torch.device("meta"):
            layer = Qwen2DecoderLayer(config, i)
        layer.load_state_dict(
            blocks.pop(f"model.layers.{i}."), strict=True, assign=True
        )
        layer.eval()
        for x, b in zip(xs, batches, strict=True):
            pos = torch.arange(x.size(1), device="cuda")
            ids = pos.unsqueeze(0)
            mask = create_causal_mask(
                config=config,
                input_embeds=x,
                attention_mask=b.attention_mask,
                cache_position=pos,
                past_key_values=None,
                position_ids=ids,
            )
            x.copy_(
                layer(
                    x,
                    position_ids=ids,
                    position_embeddings=rotary(x, ids),
                    use_cache=False,
                    cache_position=pos,
                    attention_mask=mask,
                )
            )
        del layer
    norm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
    norm.load_state_dict(blocks.pop("model.norm."), strict=True, assign=True)
    hidden = torch.cat(
        [pooled(norm(xs[i]), batches[i].attention_mask) for i in range(n)]
    )
    with torch.device("meta"):
        head = torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False)
    head.load_state_dict(
        {"weight": tied} if tied is not None else blocks.pop("lm_head."),
        strict=True,
        assign=True,
    )
    if blocks.remaining:
        raise ValueError("unread parameters")
    scores = [
        value
        for i in range(n, len(xs))
        for value in likelihoods(norm(xs[i]), head, batches[i])
    ]
    return {FAMILIES[0]: hidden.double().numpy()}, {
        s: scores[i * 4 : i * 4 + 4] for i, s in enumerate(suites)
    }
