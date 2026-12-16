"""Text-only self-reconstruction and frozen soft-prefix decoding."""

import random
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from torch import Tensor, nn
from torch.nn import functional as F

from .anchors import SEED, digest
from .extractors import LAYER, atomic_tensors, matches, text_vectors

PROMPT = "Summary of input concept:"
CORPUS = "Salesforce/wikitext"
PREFIX = 8
WIDTH = 2048
STEPS = 1200


class TextOnlySelfPrefixInverter(nn.Module):
    def __init__(self, token_rms: float, width: int = WIDTH) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(),
            nn.Linear(width, PREFIX * width),
        )
        self.register_buffer("token_rms", torch.tensor(token_rms))

    def forward(self, h: Tensor) -> Tensor:
        out = self.network(h.float()).reshape(len(h), PREFIX, -1)
        return out * self.token_rms * torch.rsqrt(out.square().mean(-1, True) + 1e-8)


def corpus(revision: str) -> list[str]:
    from datasets import load_dataset

    rows = load_dataset(
        CORPUS, "wikitext-2-raw-v1", split="train", revision=revision,
        token=False, trust_remote_code=False,
    )
    sentences = dict.fromkeys(
        t.strip() for line in rows["text"]
        for t in re.split(r"(?<=[.!?])\s+", line.strip())
        if 6 <= len(t.split()) <= 25 and t.endswith((".", "!", "?"))
        and t[0].isupper() and "@" not in t and "=" not in t
    )
    return random.Random(SEED).sample(list(sentences), 4000)


def prompt_ids(model: Any, proc: Any, prompt: str, count: int) -> Tensor:
    ids = proc(prompt, add_special_tokens=False, return_tensors="pt").input_ids
    return ids.to(model.device).expand(count, -1)


def likelihood(
    model: Any, proc: Any, prefix: Tensor, strings: list[str],
    prompt: str = PROMPT, align: bool = False,
) -> tuple[Tensor, Tensor | None]:
    """Score the answer tokens only, using causal positions before each token."""
    q = prompt_ids(model, proc, prompt, len(prefix))
    targets = proc(
        [" " + s for s in strings], padding=True, add_special_tokens=False,
        return_tensors="pt",
    ).to(model.device)
    ids, mask = targets.input_ids, targets.attention_mask.bool()
    tokens = model.get_input_embeddings()(torch.cat((q, ids), dim=1))
    x = torch.cat((prefix.to(tokens.dtype), tokens), dim=1)
    prefix_len = prefix.size(1)
    output = model.base_model(
        inputs_embeds=x, output_hidden_states=align, use_cache=False,
        attention_mask=F.pad(mask, (prefix_len + q.size(1), 0), value=True),
    )
    start = prefix_len + q.size(1) - 1
    states = output.last_hidden_state[:, start:-1][mask]
    logits = model.get_output_embeddings()(states).float()
    nll = F.cross_entropy(logits, ids[mask], reduction="none")
    scores = -logits.new_zeros(ids.shape).masked_scatter(mask, nll).sum(1)
    # Measure alignment before any of the reconstruction is visible.
    semantic = output.hidden_states[LAYER][:, start].float() if align else None
    return scores, semantic


def fit(
    model: Any, proc: Any, texts: list[str], root: Path, stamp: str,
    commit: Callable[[], None],
) -> TextOnlySelfPrefixInverter:
    if len(texts) != 4000 or len(set(texts)) != 4000:
        raise ValueError("Expected 4,000 unique training sentences")
    torch.manual_seed(SEED)
    path = root / "inverter.safetensors"
    tag = stamp + digest("\n".join(texts).encode())
    embedding = model.get_input_embeddings().weight
    rms = embedding.float().square().mean().sqrt()
    net = TextOnlySelfPrefixInverter(float(rms)).to(model.device)
    if matches(path, tag):
        net.load_state_dict(load_file(path))
    else:
        h = text_vectors(model, proc, texts, True)
        optimizer = torch.optim.AdamW(net.parameters(), lr=2e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS)
        rng = torch.Generator().manual_seed(SEED)
        for step in range(STEPS):
            if step % 250 == 0:
                order = torch.randperm(4000, generator=rng).view(-1, 16)
            idx = order[step % 250]
            target = h[idx]
            batch = [texts[i] for i in idx.tolist()]
            scores, state = likelihood(model, proc, net(target), batch, align=True)
            loss = -scores.mean() + (1 - F.cosine_similarity(state, target)).mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite inversion loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
        atomic_tensors(path, net.state_dict(), tag)
        commit()
    return net.eval().requires_grad_(False)


@torch.no_grad()
def classify(
    model: Any, proc: Any, prefix: Tensor, labels: list[str], prompt: str,
) -> Tensor:
    if prefix.size(1) == 0:
        # Identical text-only inputs give the same scores on every recording.
        empty = prefix[:1].expand(len(labels), -1, -1)
        scores, _ = likelihood(model, proc, empty, labels, prompt)
        return scores.expand(len(prefix), -1)
    batch = max(1, 128 // len(labels))
    rows = []
    for chunk in prefix.split(batch):
        repeated = chunk.repeat_interleave(len(labels), dim=0)
        scores, _ = likelihood(model, proc, repeated, labels * len(chunk), prompt)
        rows.append(scores.view(len(chunk), len(labels)))
    return torch.cat(rows)


@torch.no_grad()
def generate(model: Any, proc: Any, prefix: Tensor, prompt: str) -> list[str]:
    ids = prompt_ids(model, proc, prompt, len(prefix))
    options = {
        "max_new_tokens": 24, "do_sample": False, "pad_token_id": proc.pad_token_id,
        "temperature": None, "top_p": None, "top_k": None,
    }
    if prefix.size(1) == 0:
        result = model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), **options
        )[:, ids.size(1):]
    else:
        tokens = model.get_input_embeddings()(ids)
        inputs = torch.cat((prefix.to(tokens.dtype), tokens), dim=1)
        result = model.generate(
            inputs_embeds=inputs,
            attention_mask=torch.ones_like(inputs[:, :, 0]).long(),
            **options,
        )
    return proc.batch_decode(result, skip_special_tokens=True)
