"""Qwen2 causal inference, with verified ephemeral shards and tiled projections."""

from __future__ import annotations

import hashlib
import itertools
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import requests
import torch
from behavioral_algebra.wild_hub_ingestor import micro_gate
from panel import panel, vault
from probes import answer_paths, canaries, paired
from safetensors import safe_open
from torch import Tensor
from torch.nn import functional as F
from transformers import PreTrainedTokenizerFast

Row = dict[str, Any]


class Shards:
    def __init__(self, row: Row, root: Path):
        self.row = row
        self.root = root
        self.url = f"https://huggingface.co/{row['repo']}/resolve/{row['revision']}/"
        self.mapping = self.meta("model.safetensors.index.json")["weight_map"]
        if set(self.mapping.values()) != set(row["shards"]):
            raise ValueError("shard map")
        self.seen: set[str] = set()

    def meta(self, name: str) -> Row:
        response = requests.get(self.url + name, timeout=45)
        response.raise_for_status()
        return dict(response.json())

    def download(self, name: str) -> None:
        sha = hashlib.sha256()
        path = self.root / name
        with path.open("wb") as out:
            for attempt in range(6):
                start = out.tell()
                headers = {"Accept-Encoding": "identity"}
                if start:
                    headers["Range"] = f"bytes={start}-"
                try:
                    with requests.get(
                        self.url + name, stream=True, headers=headers, timeout=100
                    ) as response:
                        response.raise_for_status()
                        if start:
                            if response.status_code != 206 or not response.headers.get(
                                "Content-Range", ""
                            ).startswith(f"bytes {start}-"):
                                raise ValueError("invalid continuation")
                        elif response.status_code != 200:
                            raise ValueError("expected whole shard")
                        for block in response.iter_content(4 << 20):
                            sha.update(block)
                            out.write(block)
                    if sha.hexdigest() == self.row["shards"][name]:
                        break
                    raise ValueError("whole shard digest")
                except (requests.RequestException, ValueError) as error:
                    if attempt == 5:
                        raise
                    if isinstance(error, ValueError):
                        out.seek(0)
                        out.truncate()
                        sha = hashlib.sha256()
                    time.sleep(2**attempt)
        print(name, flush=True)

    def get(self, key: str) -> Tensor:
        name = self.mapping[key]
        path = self.root / name
        if name not in self.seen:
            upcoming = sorted(set(self.mapping.values()) - self.seen - {name})
            group = [name, *upcoming[:5]] if "72B" in self.row["repo"] else [name]
            with ThreadPoolExecutor(len(group)) as pool:
                list(pool.map(self.download, group))
            self.seen.update(group)
        with safe_open(path, framework="pt", device="cpu") as handle:
            x: Tensor = handle.get_tensor(key)
        if x.dtype != torch.bfloat16:
            raise ValueError("expected bfloat16")
        return x

    def retire(self, prefix: str) -> None:
        remaining = {v for k, v in self.mapping.items() if not k.startswith(prefix)}
        self.mapping = {
            k: v for k, v in self.mapping.items() if not k.startswith(prefix)
        }
        for name in self.seen - remaining:
            (self.root / name).unlink(missing_ok=True)


def layer(x: Tensor, s: Shards, i: int, cfg: Row) -> Tensor:
    prefix = f"model.layers.{i}."

    def weight(key: str) -> Tensor:
        return s.get(prefix + key)

    def norm(y: Tensor, key: str) -> Tensor:
        return F.rms_norm(
            y.float(),
            (y.shape[-1],),
            weight(key + ".weight").float().cuda(),
            cfg["rms_norm_eps"],
        ).to(y.dtype)

    def projection(y: Tensor, key: str) -> Tensor:
        k = "self_attn." + key + "_proj."
        return F.linear(
            y,
            weight(k + "weight").cuda(),
            weight(k + "bias").cuda() if key != "o" else None,
        )

    w = x.shape[-1] // cfg["num_attention_heads"]
    freq = cfg["rope_theta"] ** (-torch.arange(0, w, 2, device="cuda").float() / w)
    theta = torch.outer(torch.arange(x.shape[1], device="cuda"), freq).repeat(1, 2)

    def rotate(y: Tensor) -> Tensor:
        a, b = y.chunk(2, -1)
        return y * theta.cos().to(y.dtype) + torch.cat((-b, a), -1) * theta.sin().to(
            y.dtype
        )

    output = []
    # Store between-layer activations on CPU. Transfer one attention or MLP tile at a time.
    for chunk in torch.split(x, 32):
        h = chunk.cuda()
        z = norm(h, "input_layernorm")
        q, k, v = [
            projection(z, key).view(len(z), z.size(1), -1, w).transpose(1, 2)
            for key in "qkv"
        ]
        attn = F.scaled_dot_product_attention(
            rotate(q), rotate(k), v, is_causal=True, enable_gqa=True
        )
        h = h + projection(attn.transpose(1, 2).reshape_as(z), "o")
        z = norm(h, "post_attention_layernorm")
        gate = F.silu(F.linear(z, weight("mlp.gate_proj.weight").cuda()))
        gate.mul_(F.linear(z, weight("mlp.up_proj.weight").cuda()))
        output.append((h + F.linear(gate, weight("mlp.down_proj.weight").cuda())).cpu())
        del gate, h, z, attn, q, k, v
    s.retire(prefix)
    return torch.cat(output)


def giant(row: Row) -> Row:
    import re

    if (
        row["stage"] != 1
        or row["trust_remote_code"] is not False
        or not re.fullmatch("[0-9a-f]{40}", row["revision"])
    ):
        raise ValueError("unverified giant")
    with tempfile.TemporaryDirectory() as tmp:
        s = Shards(row, Path(tmp))
        c = s.meta("config.json")
        if (
            c["model_type"] != "qwen2"
            or c.get("use_sliding_window")
            or c.get("auto_map")
        ):
            raise ValueError("architecture")
        tokenizer = PreTrainedTokenizerFast(  # type: ignore[no-untyped-call]
            chat_template=s.meta("tokenizer_config.json").get("chat_template"),
            tokenizer_object=__import__("tokenizers").Tokenizer.from_str(
                __import__("json").dumps(s.meta("tokenizer.json"))
            ),
        )
        prompts = panel(771343)[0][:256]
        paths = answer_paths(tokenizer, prompts)
        choices = torch.tensor([v[-1] for v in paths]).reshape(-1, 4)
        canonical, twin = vault(771343)
        audit = tokenizer(
            ["\n".join(p) for p in [*itertools.permutations(canonical), twin]],
            add_special_tokens=False,
        )["input_ids"]
        audit.extend(tokenizer(canaries(), add_special_tokens=False)["input_ids"])
        inputs = [v[:-1] for v in paths[::4]] + audit
        ids = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(x) for x in inputs], batch_first=True
        )
        x = F.embedding(ids, s.get("model.embed_tokens.weight"))
        s.retire("model.embed_tokens.")
        torch.cuda.reset_peak_memory_stats()
        for i in range(c["num_hidden_layers"]):
            x = layer(x, s, i, c)
            if torch.cuda.max_memory_allocated() >= 1_500_000_000:
                raise ValueError("active layer budget")
        peak = torch.cuda.max_memory_allocated()
        x = F.rms_norm(
            x.float(),
            (x.size(-1),),
            s.get("model.norm.weight").float(),
            c["rms_norm_eps"],
        ).to(x.dtype)
        head = s.get("lm_head.weight")
        hidden = x[torch.arange(256), [len(v) - 1 for v in inputs[:256]]]
        logits = (hidden[:, None, :].float() * head[choices].float()).sum(-1)
        clr = logits - logits.mean(1, keepdim=True)
        if micro_gate(clr[:16]) != "pass" or not clr.isfinite().all():
            raise ValueError("gate")
        h = torch.cat([v[: len(seq) - 1] for v, seq in zip(x[256:], audit)]).cuda()
        targets = torch.tensor([t for seq in audit for t in seq[1:]], device="cuda")
        denom = torch.full((len(h),), -torch.inf, device="cuda")
        observed = torch.empty_like(denom)
        for start in range(0, len(head), 4096):
            scores = F.linear(h, head[start : start + 4096].cuda()).float()
            denom = torch.logaddexp(denom, scores.logsumexp(1))
            mask = (targets >= start) & (targets < start + scores.size(1))
            observed[mask] = scores[mask, targets[mask] - start]
        tokens = [
            p.tolist()
            for p in torch.split(observed - denom, [len(seq) - 1 for seq in audit])
        ]
        if s.seen != set(row["shards"]):
            raise ValueError("incomplete")
        return {
            "repo": row["repo"],
            "gate": "pass",
            "fingerprint": clr.tolist(),
            "clean": {
                "verbatim": tokens[0],
                "twin": tokens[120],
                "oren": sum(sum(v) >= sum(tokens[0]) for v in tokens[:120]) / 120,
            },
            "canaries": paired(tokens[121:]),
            "chat_template": bool(tokenizer.chat_template),
            "peak_layer_bytes": peak,
            "verified_shards": sorted(s.seen),
            "retained_blobs": 0,
        }
