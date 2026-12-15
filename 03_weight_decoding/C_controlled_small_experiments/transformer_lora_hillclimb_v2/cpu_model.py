"""Frozen CPU backbone with cached final-block inputs for non-prefix calls."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from transformer import Batch, Pythia, operators
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class Encoded(Batch):
    block_input: tuple
    block_kwargs: dict


class CPUModel:
    applied = Pythia.applied

    def __init__(self, folder: Path, plan: dict):
        self.plan = plan
        self.tokenizer = AutoTokenizer.from_pretrained(
            folder, trust_remote_code=False, local_files_only=True
        )
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                folder,
                trust_remote_code=False,
                local_files_only=True,
                use_safetensors=True,
                weights_only=True,
                dtype=torch.float32,
                attn_implementation="eager",
            )
            .to(device="cpu")
            .eval()
            .requires_grad_(False)
        )
        assert all(p.device.type == "cpu" for p in self.model.parameters())
        self.net = self.model.gpt_neox
        self.block = self.net.layers[-1]
        self.width = self.model.config.hidden_size
        self.heads = self.model.config.num_attention_heads

    @torch.no_grad()
    def encode(self, rows: list[tuple[str, str]]) -> Encoded:
        ids, index, pos, targets = [], [], [], []
        for i, (prompt, answer) in enumerate(rows):
            x, y = (
                self.tokenizer.encode(t, add_special_tokens=False)
                for t in (prompt, answer)
            )
            ids.append(x + y[:-1])
            count = max(1, len(y))
            index.extend([i] * count)
            pos.extend(range(len(x) - 1, len(x) - 1 + count))
            targets.extend(y)
        length = max(map(len, ids))
        values = [[s + [0] * (length - len(s)) for s in ids], index, pos, targets]
        tensors = [torch.tensor(v, dtype=torch.long, device="cpu") for v in values]
        captured = []

        def capture(module, args, kwargs):
            captured.append((args, kwargs))

        handle = self.block.register_forward_pre_hook(capture, with_kwargs=True)
        try:
            self.net(input_ids=tensors[0], use_cache=False)
        finally:
            handle.remove()
        return Encoded(*tensors, sum(len(y.encode()) for _, y in rows), *captured[0])

    def logits(self, batch: Encoded, delta=None, prefix=None) -> Tensor:
        if prefix is None:
            with self.applied(delta):
                h = self.block(*batch.block_input, **batch.block_kwargs)
            z = self.net.final_layer_norm(h)[batch.row, batch.pos]
        else:
            x = self.model.get_input_embeddings()(batch.ids)
            x = torch.cat([prefix.expand(len(x), -1, -1), x], dim=1)
            h = self.net(inputs_embeds=x, use_cache=False).last_hidden_state
            z = h[batch.row, batch.pos + len(prefix)]
        return self.model.get_output_embeddings()(z)

    def fit(self, rows, seed):
        torch.random.default_generator.manual_seed(seed)
        rank = self.plan["rank"]
        widths = {
            "q": self.width,
            "v": self.width,
            "mlp": self.model.config.intermediate_size,
        }
        pairs = {
            k: (
                nn.Parameter(torch.randn(rank, n) / n**0.5),
                nn.Parameter(torch.zeros(self.width, rank)),
            )
            for k, n in widths.items()
        }
        opt = torch.optim.AdamW(
            [p for pair in pairs.values() for p in pair],
            lr=self.plan["adapter_lr"],
            foreach=False,
        )
        batches = self.batches(rows)
        for i in range(self.plan["adapter_steps"]):
            b = batches[i % len(batches)]
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(self.logits(b, delta=operators(pairs)), b.target).backward()
            opt.step()
        return {k: (a.detach(), b.detach()) for k, (a, b) in pairs.items()}

    def batches(self, rows):
        n = self.plan["batch"]
        return [self.encode(rows[i : i + n]) for i in range(0, len(rows), n)]

    @torch.no_grad()
    def evaluate(self, batches, args):
        nll = correct = tokens = size = exact = rows = 0
        for b in batches:
            logits = self.logits(b, **args)
            nll += float(F.cross_entropy(logits, b.target, reduction="sum"))
            hit = logits.argmax(-1) == b.target
            correct += int(hit.sum())
            exact += len(b.ids) - len(b.row[~hit].unique())
            rows += len(b.ids)
            tokens += len(hit)
            size += b.byte_count
        return {
            "byte_nll": nll / size,
            "token_accuracy": correct / tokens,
            "exact_accuracy": exact / rows,
            "bytes": size,
            "tokens": tokens,
            "examples": rows,
        }
