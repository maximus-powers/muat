from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor

from common import Record, check
from panel import task


class Panel:
    def __init__(
        self, tok: Any, texts: tuple[str, ...], general: tuple[str, ...]
    ) -> None:
        prompts, labels = task(texts)
        self.prompts = prompts
        self.batch = tok(prompts, padding=True, return_tensors="pt").to("cuda")
        self.prose = tok(list(general), padding=True, return_tensors="pt").to("cuda")
        self.y = torch.tensor(labels, device="cuda")
        ids = [tok.encode(str(i), add_special_tokens=False) for i in range(4)]
        check(all(len(i) == 1 for i in ids), "Expected single-token choices")
        self.ids = torch.tensor([i[0] for i in ids], device="cuda")

    def scores(self, model: Any) -> tuple[Tensor, float]:
        h = model.model(**self.batch, use_cache=False).last_hidden_state[:, -1]
        scores = h.float() @ model.lm_head.weight[self.ids].float().T
        batch = self.prose
        labels = batch.input_ids[:, 1:].masked_fill(
            batch.attention_mask[:, :-1] == 0, -100
        )
        logits = model(**batch, use_cache=False).logits[:, :-1]
        loss = torch.nn.functional.cross_entropy(
            logits.float().flatten(0, 1), labels.flatten()
        )
        return scores, math.exp(float(loss))

    def result(self, model: Any, tok: Any) -> Record:
        scores, ppl = self.scores(model)
        correct = (scores.argmax(1) == self.y).int().tolist()
        batch = tok(self.prompts[::4], padding=True, return_tensors="pt").to("cuda")
        ids = model.generate(
            **batch,
            do_sample=False,
            min_new_tokens=256,
            max_new_tokens=256,
            use_cache=True,
            pad_token_id=tok.pad_token_id,
        )[:, -256:].tolist()
        return {
            "correct": correct,
            "ppl": ppl,
            "unique_fourgrams": [
                len({tuple(seq[j : j + 4]) for j in range(253)}) for seq in ids
            ],
            "eos": [seq.count(tok.eos_token_id) for seq in ids],
            "choice_logits": scores.tolist(),
            "labels": self.y.tolist(),
        }
