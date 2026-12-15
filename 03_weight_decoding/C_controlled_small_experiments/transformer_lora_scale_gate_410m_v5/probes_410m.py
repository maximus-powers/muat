"""Base continuations, training-only supports and gated finite secants."""

from statistics import mean

import numpy as np
import torch
from bridge import digest
from observations import MULTI, POS
from refinement import gate, refine
from secants import kl, solve

from design import GRID, LOCKED, SIGNALS, VAL
from hardware import guard


def grouped(logp, ids):
    active = logp.gather(1, ids)
    rest = logp.scatter(1, ids, -torch.inf).logsumexp(1, keepdim=True)
    bins = torch.cat((active, rest), 1).cpu().double().log_softmax(1)
    if not bins.isfinite().all():
        raise ArithmeticError("Nonfinite grouped log probabilities")
    return bins


class Probe:
    def __init__(self, model, batch, base, ids):
        self.model, self.batch, self.ids = model, batch, ids
        self.base = grouped(base, ids)

    @torch.no_grad()
    def observe(self, **args):
        guard(32.5)
        return grouped(self.model.logits(self.batch, **args).log_softmax(1), self.ids)


@torch.no_grad()
def grid(model, prompts, train):
    assert len(prompts) == 64 and len(train) == 16
    seq = [model.tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    starts = torch.tensor([len(s) - 1 for s in seq])
    rows = torch.arange(64)
    tokens = []
    for step in range(6):
        batch = model.capture(seq, rows, starts + step)
        logits = model.logits(batch)
        if step == 0:
            lp = logits.log_softmax(1)
            single = Probe(
                model, batch, lp, lp.cpu().topk(32, dim=1).indices.to(model.device)
            )
        tokens.append(logits.argmax(1).cpu())
        if step < 5:
            for s, t in zip(seq, tokens[-1].tolist(), strict=True):
                s.append(t)
    positions = (starts[:, None] + torch.arange(6)).flatten()
    batch = model.capture(seq, rows.repeat_interleave(6), positions)
    base = model.logits(batch).log_softmax(1)
    best = base.clone()
    for delta in train:
        torch.maximum(best, model.logits(batch, delta=delta).log_softmax(1), out=best)
    ids = best.cpu().topk(32, dim=1).indices.to(model.device)
    multi = Probe(model, batch, base, ids)
    assert multi.base.shape == (384, 33)
    payload = {
        "continuation_ids": torch.stack(tokens, 1).tolist(),
        POS: single.ids.tolist(),
        MULTI: ids.view(64, 6, 32).tolist(),
    }
    return single, multi, payload


class Bank:
    def __init__(self, probe, train, signals):
        assert len(train) == len(signals) == 16
        self.probe = probe
        self.ops = {k: torch.stack([d[k] for d in train]) for k in train[0]}
        self.mean = torch.stack(signals).exp().mean(0).log()
        self.d = torch.stack([(x - probe.base).flatten() for x in signals], 1).numpy()
        self.gram = self.d.T @ self.d / len(self.d)

    def mix(self, weights):
        return mixture(self.ops, weights)

    def predict(self, target, params, cache):
        shift = (target - self.probe.base).flatten().numpy()
        b = self.d.T @ shift / len(shift)
        w, dual, error = solve(self.gram + params["lambda"] * np.eye(16), b, 1.0)
        base = kl(target, self.probe.base)

        def loss(weights):
            key = weights.tobytes()
            if key not in cache:
                cache[key] = kl(target, self.probe.observe(delta=self.mix(weights)))
            return cache[key]

        path = refine(w, b, 1.0, loss, params["mu_kl"], params["steps"])
        del path["seconds"]
        assert path["forwards"] <= 17
        return dict(
            **gate(base, path), params=params, kkt_residual=error, cap_dual=dual
        )

    def arms(self, own, donor, choices):
        rows = {}
        for signal, target in zip(SIGNALS, (own, self.mean, donor), strict=True):
            cache = {}
            for name, params in choices.items():
                item = self.predict(target, params, cache)
                item["signal_sha256"] = digest(target.tolist())
                rows[signal + "/" + name] = item
        return rows


def select(bank, targets):
    assert len(targets) == 4
    choices = dict(LOCKED)
    histories = {}
    for method, grid in GRID.items():
        history = [{"params": p, "by_pair": []} for p in grid]
        for i, target in enumerate(targets):
            cache = {}
            for row in history:
                result = bank.predict(target, row["params"], cache)
                row["by_pair"].append(result["probe_kl"])
            print(method, i, len(cache), "distinct candidates", flush=True)
        for row in history:
            row["mean_kl"] = mean(row["by_pair"])
        choices[VAL + method] = min(history, key=lambda r: r["mean_kl"])["params"]
        histories[method] = history
    return choices, histories


def mixture(ops, weights):
    if len(weights) != 16 or min(weights) < 0 or not sum(weights) <= 1 + 1e-12:
        raise ValueError("Infeasible mixture")
    w = torch.as_tensor(
        weights, dtype=torch.float32, device=next(iter(ops.values())).device
    )
    return {k: (w @ v.flatten(1)).view(v.shape[1:]) for k, v in ops.items()}
