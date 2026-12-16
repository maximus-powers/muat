"""Frozen Pythia with task-specific updates at the last attention and MLP block."""

from __future__ import annotations

import hashlib
import json
import shutil
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from weight_decoding.lora_synthesis import effective, qv_delta

HERE = Path(__file__).resolve().parent
CONFIG = HERE.parents[1] / "weight-decoding/configs/lora_synthesis.json"
PLAN = json.loads(CONFIG.read_text())


def reserve():
    # Reserve 1 GiB for this study plus 3 GiB per concurrent CPU study.
    if shutil.disk_usage("/Users/max").free < (25 + 1 + 3 * 3) * 1024**3:
        raise OSError("Not enough aggregate scratch space")


def download(folder: Path):
    reserve()
    folder.mkdir(parents=True, exist_ok=False)
    base = f"https://huggingface.co/{PLAN['model']}/resolve/{PLAN['revision']}/"
    hashes = {}
    for name in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "model.safetensors",
    ):
        reserve()
        target = folder / name
        hasher = hashlib.sha256()
        with (
            urllib.request.urlopen(base + name, timeout=90) as response,
            target.open("xb") as out,
        ):
            while chunk := response.read(1024**2):
                if out.tell() + len(chunk) > 180 * 1024**2:
                    raise ValueError("File exceeded expected bound")
                out.write(chunk)
                hasher.update(chunk)
        hashes[name] = hasher.hexdigest()
    if hashes["model.safetensors"] != PLAN["weights_sha256"]:
        raise ValueError("Pythia weights do not match pinned revision")
    return hashes


@dataclass
class Batch:
    ids: Tensor
    row: Tensor
    pos: Tensor
    target: Tensor
    byte_count: int


class Pythia:
    def __init__(self, folder: Path):
        self.tokenizer = AutoTokenizer.from_pretrained(
            folder, trust_remote_code=False, local_files_only=True
        )
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                folder,
                trust_remote_code=False,
                use_safetensors=True,
                weights_only=True,
                local_files_only=True,
                dtype=torch.float32,
                attn_implementation="eager",
            )
            .eval()
            .requires_grad_(False)
            .to("mps")
        )
        self.block = self.model.gpt_neox.layers[-1]
        self.width = self.model.config.hidden_size
        self.heads = self.model.config.num_attention_heads
        self.inputs = {
            "q": self.width,
            "v": self.width,
            "mlp": self.model.config.intermediate_size,
        }

    def encode(self, examples: list[tuple[str, str]]) -> Batch:
        sequences, rows, positions, targets = [], [], [], []
        total = 0
        for i, (prompt, text) in enumerate(examples):
            prefix = self.tokenizer.encode(prompt, add_special_tokens=False)
            answer = self.tokenizer.encode(text, add_special_tokens=False)
            total += len(text.encode("utf-8"))
            sequences.append(prefix + answer[:-1])
            positions.extend(
                range(len(prefix) - 1, len(prefix) - 1 + max(1, len(answer)))
            )
            rows.extend([i] * max(1, len(answer)))
            targets.extend(answer)
        length = max(map(len, sequences))

        def as_ids(values):
            return torch.tensor(values, dtype=torch.long, device="mps")

        return Batch(
            as_ids([s + [0] * (length - len(s)) for s in sequences]),
            as_ids(rows),
            as_ids(positions),
            as_ids(targets),
            total,
        )

    @contextmanager
    def applied(self, delta):
        if delta is None:
            yield
            return

        def attention(module, inputs, output):
            q, v = (F.linear(inputs[0], delta[k]) for k in ("q", "v"))
            return output + qv_delta(q, v, self.heads)

        def mlp(module, inputs, output):
            return output + F.linear(inputs[0], delta["mlp"])

        handles = [
            self.block.attention.query_key_value.register_forward_hook(attention),
            self.block.mlp.dense_4h_to_h.register_forward_hook(mlp),
        ]
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()

    def logits(self, batch: Batch, delta=None, prefix=None):
        # Causal right padding follows every scored position and cannot affect it.
        x = self.model.get_input_embeddings()(batch.ids)
        offset = 0
        if prefix is not None:
            offset = len(prefix)
            x = torch.cat([prefix.expand(len(x), -1, -1), x], dim=1)
        with self.applied(delta):
            states = self.model.gpt_neox(
                inputs_embeds=x, use_cache=False
            ).last_hidden_state
        return self.model.get_output_embeddings()(states[batch.row, batch.pos + offset])

    def fit(self, examples, seed):
        torch.manual_seed(seed)
        rank = PLAN["rank"]
        pairs = {
            k: (
                nn.Parameter(torch.randn(rank, n, device="mps") / n**0.5),
                nn.Parameter(torch.zeros(self.width, rank, device="mps")),
            )
            for k, n in self.inputs.items()
        }
        optimizer = torch.optim.AdamW(
            [p for pair in pairs.values() for p in pair],
            lr=PLAN["adapter_lr"],
            foreach=False,
        )
        batches = [
            self.encode(examples[i : i + PLAN["batch"]])
            for i in range(0, len(examples), PLAN["batch"])
        ]
        for i in range(PLAN["adapter_steps"]):
            batch = batches[i % len(batches)]
            optimizer.zero_grad(set_to_none=True)
            logits = self.logits(batch, delta=operators(pairs))
            loss = F.cross_entropy(logits, batch.target)
            loss.backward()
            optimizer.step()
        return {k: (a.detach(), b.detach()) for k, (a, b) in pairs.items()}


def operators(pairs):
    return {name: effective(pair, PLAN["alpha"]) for name, pair in pairs.items()}


@torch.no_grad()
def evaluate(model, batches, delta=None, prefix=None):
    nll, correct, token_count, byte_count = 0.0, 0, 0, 0
    for batch in batches:
        logits = model.logits(batch, delta, prefix)
        nll += float(F.cross_entropy(logits, batch.target, reduction="sum"))
        correct += int((logits.argmax(-1) == batch.target).sum())
        token_count += len(batch.target)
        byte_count += batch.byte_count
    return {
        "byte_nll": nll / byte_count,
        "token_accuracy": correct / token_count,
        "tokens": token_count,
        "bytes": byte_count,
    }
