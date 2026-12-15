"""Frozen GPT-NeoX with a differentiable final block and cached inputs."""

import torch
from cpu_model import CPUModel, Encoded
from torch import nn
from torch.nn import functional as F
from transformer import operators
from transformers import AutoModelForCausalLM, AutoTokenizer

from design import DESIGN
from hardware import guard


class Model(CPUModel):
    def __init__(self, folder):
        self.plan = DESIGN
        self.tokenizer = AutoTokenizer.from_pretrained(
            folder, local_files_only=True, trust_remote_code=False
        )
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                folder,
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                weights_only=True,
                dtype=torch.float32,
                attn_implementation="eager",
            )
            .eval()
            .requires_grad_(False)
            .to("mps:0")
        )
        self.net = self.model.gpt_neox
        assert len(self.net.layers) == 24
        self.block = self.net.layers[23]
        self.width = self.model.config.hidden_size
        self.heads = self.model.config.num_attention_heads
        self.inputs = {
            "q": self.width,
            "v": self.width,
            "mlp": self.model.config.intermediate_size,
        }
        assert all(
            p.device.type == "mps" and p.dtype == torch.float32
            for p in self.model.parameters()
        )

    @property
    def device(self):
        return next(self.model.parameters()).device

    @torch.no_grad()
    def capture(self, sequences, rows, positions, targets=(), size=0):
        guard(32.5)
        width = max(map(len, sequences))
        ids = [s + [0] * (width - len(s)) for s in sequences]
        tensors = [
            torch.as_tensor(x, dtype=torch.long, device=self.device)
            for x in (ids, rows, positions, targets)
        ]
        saved = []

        def remember(module, args, kwargs):
            saved.append((args, kwargs))

        hook = self.block.register_forward_pre_hook(remember, with_kwargs=True)
        try:
            self.net(input_ids=tensors[0], use_cache=False)
        finally:
            hook.remove()
        return Encoded(*tensors, size, *saved[0])

    def encode(self, rows):
        sequences, index, pos, targets = [], [], [], []
        for i, (prompt, answer) in enumerate(rows):
            x, y = (
                self.tokenizer.encode(t, add_special_tokens=False)
                for t in (prompt, answer)
            )
            sequences.append(x + y[:-1])
            index.extend([i] * max(1, len(y)))
            pos.extend(range(len(x) - 1, len(x) - 1 + max(1, len(y))))
            targets.extend(y)
        return self.capture(
            sequences, index, pos, targets, sum(len(y.encode()) for _, y in rows)
        )

    def fit(self, rows, seed):
        g = torch.Generator().manual_seed(seed)
        rank = self.plan["rank"]
        pairs = {
            k: (
                nn.Parameter(
                    (torch.randn(rank, n, generator=g) / n**0.5).to(self.device)
                ),
                nn.Parameter(torch.zeros(self.width, rank, device=self.device)),
            )
            for k, n in self.inputs.items()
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
        return {k: tuple(t.detach().cpu() for t in pair) for k, pair in pairs.items()}

    @torch.no_grad()
    def evaluate(self, batches, args):
        total = correct = tokens = size = exact = count = 0
        for b in batches:
            logits = self.logits(b, **args).cpu()
            target = b.target.cpu()
            total += float(F.cross_entropy(logits, target, reduction="sum"))
            hit = logits.argmax(-1) == target
            correct += int(hit.sum())
            tokens += len(hit)
            size += b.byte_count
            count += len(b.ids)
            exact += len(b.ids) - len(b.row.cpu()[~hit].unique())
        return {
            "byte_nll": total / size,
            "token_accuracy": correct / tokens,
            "exact_accuracy": exact / count,
            "exact_count": exact,
            "examples": count,
            "tokens": tokens,
            "bytes": size,
        }
