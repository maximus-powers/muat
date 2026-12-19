"""Train-only token supports and fixed teacher-forced probe positions."""

import torch
from cpu_model import Encoded
from decoders import Probes

POS = "Pos0-BaseTop32"
MULTI = "MultiToken-6Step-TrainSupport"
ROWS = (POS, MULTI)


def grouped(logp, ids):
    """Combine every unselected token stably, including near-saturated rows."""
    active = logp.gather(1, ids)
    rest = logp.scatter(1, ids, -torch.inf).logsumexp(1, keepdim=True)
    bins = torch.cat((active, rest), dim=1).double().log_softmax(1)
    if not torch.isfinite(bins).all() or (bins.exp().sum(1) - 1).abs().max() > 1e-12:
        raise ArithmeticError("Invalid grouped distribution")
    return bins


class Signal:
    def __init__(self, model, batch, base_logp, ids):
        self.model = model
        self.batch = batch
        self.ids = ids
        self.base = grouped(base_logp, ids)

    def observe(self, delta):
        logits = self.model.logits(self.batch, delta=delta)
        return grouped(logits.log_softmax(1), self.ids)


def capture(model, sequences, starts, steps):
    """Cache final block inputs directly from IDs to preserve token boundaries."""
    width = max(map(len, sequences))
    ids = torch.tensor([s + [0] * (width - len(s)) for s in sequences])
    rows = torch.arange(len(ids)).repeat_interleave(steps)
    positions = (starts[:, None] + torch.arange(steps)).flatten()
    cache = []

    def remember(module, args, kwargs):
        cache.append((args, kwargs))

    hook = model.block.register_forward_pre_hook(remember, with_kwargs=True)
    try:
        model.net(input_ids=ids, use_cache=False)
    finally:
        hook.remove()
    return Encoded(ids, rows, positions, torch.empty(0, dtype=torch.long), 0, *cache[0])


@torch.no_grad()
def freeze_grid(model, prompts, train):
    if len(prompts) != 64 or len(train) != 16:
        raise ValueError("Expected 64 prompts and 16 training operators")
    original = Probes(model, prompts)
    base = model.logits(original.batch).log_softmax(1)
    single = Signal(model, original.batch, base, original.ids)
    sequences = [
        row[: p + 1].tolist()
        for row, p in zip(original.batch.ids, original.batch.pos, strict=True)
    ]
    first = base.argmax(1)
    tokens = [first]
    for step in range(1, 6):
        for row, token in zip(sequences, tokens[-1].tolist(), strict=True):
            row.append(token)
        batch = capture(model, sequences, original.batch.pos + step, 1)
        tokens.append(model.logits(batch).argmax(1))
    batch = capture(model, sequences, original.batch.pos, 6)
    base = model.logits(batch).log_softmax(1)
    best = base.clone()
    for delta in train:
        torch.maximum(best, model.logits(batch, delta=delta).log_softmax(1), out=best)
    ids = best.topk(32, dim=1).indices
    multi = Signal(model, batch, base, ids)
    grid = {
        "continuation_ids": torch.stack(tokens, 1).tolist(),
        POS: original.ids.tolist(),
        MULTI: ids.view(64, 6, 32).tolist(),
    }
    return original, {POS: single, MULTI: multi}, grid
