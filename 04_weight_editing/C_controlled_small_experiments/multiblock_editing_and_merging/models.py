"""CPU-only full-model forwards with temporary, functional weight updates."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch import Tensor
from torch.nn import functional as F
from transformers import AutoModelForCausalLM


class LM:
    def __init__(self, path: Path):
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                path,
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                weights_only=True,
                dtype=torch.float32,
            )
            .to("cpu")
            .eval()
            .requires_grad_(False)
        )
        self.tok = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.trunk = self.model.base_model
        neox = hasattr(self.trunk, "final_layer_norm")
        self.norm = self.trunk.final_layer_norm if neox else self.trunk.norm
        self.head = self.model.get_output_embeddings()
        self.layers = [
            layer.mlp.dense_4h_to_h if neox else layer.mlp.down_proj
            for layer in self.trunk.layers
        ]

    def ids(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    def batch(self, texts: list[str]) -> tuple[Tensor, Tensor, Tensor]:
        rows = [torch.tensor(self.ids(s), device="cpu") for s in texts]
        ids = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)
        last = torch.tensor([len(row) - 1 for row in rows])
        mask = torch.arange(ids.size(1))[None, :] <= last[:, None]
        return ids, mask.long(), last

    @contextmanager
    def hooks(self, hooks: dict[int, Callable]) -> Iterator[None]:
        handles = []
        try:
            for i, hook in hooks.items():
                handles.append(self.layers[i].register_forward_hook(hook))
            yield
        finally:
            for handle in handles:
                handle.remove()

    @contextmanager
    def edited(self, updates: dict[int, Tensor]) -> Iterator[None]:
        def apply(delta: Tensor) -> Callable:
            return lambda module, args, output: output + F.linear(args[0], delta)

        with self.hooks({i: apply(dw) for i, dw in updates.items()}):
            yield

    def hidden(self, ids: Tensor, mask: Tensor) -> Tensor:
        return self.trunk(ids, attention_mask=mask, use_cache=False).last_hidden_state

    def observe(self, texts: list[str]) -> tuple[dict[int, Tensor], Tensor, Tensor]:
        ids, mask, last = self.batch(texts)
        select = (torch.arange(len(texts)), last)
        keys, pre = {}, []

        def capture(i: int) -> Callable:
            def record(module, args, output):
                keys[i] = args[0][select].T.contiguous()

            return record

        def final(module, args):
            pre.append(args[0][select])

        handle = self.norm.register_forward_pre_hook(final)
        try:
            with self.hooks({i: capture(i) for i in range(len(self.layers))}):
                logits = self.head(self.hidden(ids, mask)[select])
        finally:
            handle.remove()
        return keys, pre[0], logits

    def logits(self, texts: list[str]) -> Tensor:
        ids, mask, last = self.batch(texts)
        return self.head(self.hidden(ids, mask)[torch.arange(len(texts)), last])

    def losses(self, texts: list[str]) -> dict:
        nll, tokens = [], []
        for start in range(0, len(texts), 8):
            ids, mask, last = self.batch(texts[start : start + 8])
            valid = mask[:, 1:].bool()
            logits = self.head(self.hidden(ids, mask)[:, :-1][valid])
            losses = F.cross_entropy(logits, ids[:, 1:][valid], reduction="none")
            nll.extend(x.sum().item() for x in losses.split(last.tolist()))
            tokens.extend(last.tolist())
        return {"nll": nll, "tokens": tokens}
