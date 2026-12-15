"""Subject positions, separable residual optimization and live sequential fits."""

from collections.abc import Callable

import torch
from editing import Batch
from hill_protocol import target_id
from torch import Tensor
from torch.nn import functional as F
from weight_editing.context_damped_multiblock import (
    capped_weight,
    context_rows,
    mean_keys,
)
from weight_editing.multiblock_allocator import solve


class Panel(Batch):
    def __init__(self, lm, rows, settings: dict, first: int):
        super().__init__(lm, rows)
        self.prompts = [r.prompts()[0] for r in rows]
        self.prefixes = settings["prefixes"]
        self.sites = {}
        for i, row in enumerate(rows):
            for prompt in row.prompts()[1:]:
                assert target_id(lm.ids, prompt, row.target) == self.labels[i]
            for prefix in self.prefixes:
                text = prefix + self.prompts[i]
                assert target_id(lm.ids, text, row.target) == self.labels[i]
                start = text.index(row.subject)
                end = start + len(row.subject)
                offsets = lm.tok.encode(text, add_special_tokens=False).offsets
                position = next(j for j, (_, b) in enumerate(offsets) if b == end)
                assert offsets[position][0] < end and position < len(offsets) - 1
                self.sites[text] = position
        self.para_base = lm.logits(self.paras).argmax(1)
        self.subject, self.optimization = self.optimize(
            first, settings["subject_optimization"]
        )

    def inputs(self, retained: tuple[int, ...], context: bool):
        prefixes = self.prefixes if context else [""]
        texts = context_rows(self.prompts, prefixes, retained)
        ids, mask, last = self.lm.batch(texts)
        sites = torch.tensor([self.sites[t] for t in texts]) if context else last
        return ids, mask, last, (torch.arange(len(texts)), sites), len(prefixes)

    @torch.enable_grad()
    def optimize(self, first: int, cfg: dict) -> tuple[Tensor, dict]:
        """All losses, gradient norms, steps and best iterates are item-local."""
        n = len(self.labels)
        ids, mask, last, site, count = self.inputs(tuple(range(n)), True)
        delta = torch.zeros_like(self.target.T, dtype=torch.float, requires_grad=True)
        best = torch.full((n,), torch.inf)
        saved = delta.detach().clone()
        scale = []

        def inject(module, args, output):
            if not scale:
                norms = output[site].detach().norm(dim=1).view(n, count).mean(1)
                scale.append(norms[:, None] * cfg["relative_step"])
            changed = output.clone()
            changed[site] = output[site] + delta.repeat_interleave(count, dim=0)
            return changed

        with self.lm.hooks({first: inject}):
            for t in range(cfg["steps"] + 1):
                hidden = self.lm.hidden(ids, mask)[site[0], last]
                logits = self.lm.head(hidden)
                loss = (
                    F.cross_entropy(
                        logits, self.labels.repeat_interleave(count), reduction="none"
                    )
                    .view(n, count)
                    .mean(1)
                )
                if t == 0:
                    initial = loss.detach().tolist()
                with torch.no_grad():
                    improved = loss < best
                    saved[improved] = delta[improved]
                    best[improved] = loss[improved]
                if t < cfg["steps"]:
                    (grad,) = torch.autograd.grad(loss.sum(), delta)
                    with torch.no_grad():
                        delta.sub_(
                            F.normalize(grad, dim=1) * scale[0] * (1 - t / cfg["steps"])
                        )
        return saved.T.double(), {"initial_nll": initial, "best_nll": best.tolist()}

    def fit_live(
        self, retained: tuple[int, ...], metrics: dict, context: bool, rho: float | None
    ) -> dict[int, Tensor]:
        ids, mask, _, site, count = self.inputs(retained, context)
        residual = (self.subject if context else self.target)[:, list(retained)]
        updates = {}

        def make_hook(layer: int) -> Callable:
            def update(module, args, output):
                nonlocal residual
                k = mean_keys(args[0][site].double(), count)
                metric, ridge = metrics[layer]
                if rho is None:
                    delta = solve(metric, k, residual, ridge)
                    residual = residual - delta @ k
                    updates[layer] = delta.to(module.weight.dtype)
                    return output + F.linear(args[0], updates[layer])
                proposal = metric.solve(k, residual, ridge)
                weight, residual = capped_weight(
                    module.weight, proposal, k, residual, rho
                )
                updates[layer] = weight
                return F.linear(args[0], weight, module.bias)

            return update

        with self.lm.hooks({i: make_hook(i) for i in metrics}):
            self.lm.hidden(ids, mask)
        assert list(updates) == sorted(metrics)
        return updates

    def apply(self, updates: dict, capped: bool):
        if not capped:
            return self.lm.edited(updates)

        def replace(weight):
            return lambda module, args, output: F.linear(args[0], weight, module.bias)

        return self.lm.hooks({i: replace(w) for i, w in updates.items()})
