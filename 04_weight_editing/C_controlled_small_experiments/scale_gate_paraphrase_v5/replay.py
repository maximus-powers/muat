"""Reuse only frozen Base prefixes. Recompute every layer affected by a write."""

from contextlib import contextmanager

import torch


class PrefixReady(Exception):
    pass


@contextmanager
def cached_prefix(panel, first: int):
    """Cache exact same-batch inputs to the first intervention site on CPU."""
    lm = panel.lm
    blocks = lm.trunk.layers
    original = lm.hidden
    original_fit = panel.fit_subject
    cache = {}
    stop = len(blocks)

    def fit(retained, metrics):
        nonlocal stop
        assert min(metrics) == first
        stop = max(metrics) + 1
        try:
            return original_fit(retained, metrics)
        finally:
            stop = len(blocks)

    def hidden(ids, mask):
        key = (ids.shape, ids.numpy().tobytes(), mask.numpy().tobytes())
        if key not in cache:

            def capture(module, args, kwargs):
                cache[key] = (args[0].detach(), kwargs)
                raise PrefixReady

            handle = blocks[first].register_forward_pre_hook(capture, with_kwargs=True)
            try:
                with torch.no_grad():
                    original(ids, mask)
            except PrefixReady:
                pass
            finally:
                handle.remove()
        value, kwargs = cache[key]
        for i in range(first, stop):
            value = blocks[i](value, **kwargs)
        return lm.norm(value)

    lm.hidden = hidden
    panel.fit_subject = fit
    try:
        yield
    finally:
        del lm.hidden, panel.fit_subject
        cache.clear()


def counts(arm: dict) -> dict:
    labels = arm["labels"]
    pred, base = arm["para_top1"], arm["para_base"]
    n = len(labels)
    if len(pred) != 2 * n or len(base) != 2 * n:
        raise ValueError("Require exactly two paraphrases per subject")
    hits, flips, miss = [], [], []
    for i, y in enumerate(labels):
        pair = range(2 * i, 2 * i + 2)
        hits.append(sum(pred[j] == y for j in pair))
        flips.append(sum(pred[j] == y and base[j] != y for j in pair))
        miss.append(sum(base[j] != y for j in pair))
    return {
        "subjects": n,
        "prompts": 2 * n,
        "any_hit_subjects": sum(x > 0 for x in hits),
        "both_hit_subjects": hits.count(2),
        "both_new_flip_subjects": flips.count(2),
        "both_base_miss_subjects": miss.count(2),
        "para_count": sum(flips),
        "base_miss_prompts": sum(miss),
        "hit_prompts": sum(hits),
        "strict_loeo_count": sum(arm["causal"]),
    }


def moments(lm, layers: list[int]) -> tuple[dict, int]:
    """The same all-token second moment, with the token count fixed across widths."""
    from hill_protocol import windows

    corpus = windows()
    sums = {
        i: torch.zeros((lm.layers[i].in_features,) * 2, dtype=torch.double)
        for i in layers
    }
    count = 0

    def collect(i):
        def capture(module, args, output):
            x = args[0][valid].double()
            sums[i].addmm_(x.T, x)

        return capture

    with lm.hooks({i: collect(i) for i in layers}):
        for offset in range(0, len(corpus), 32):
            ids, mask, _ = lm.batch(corpus[offset : offset + 32])
            valid = mask.bool()
            count += int(valid.sum())
            lm.hidden(ids, mask)
    if count != 11520:
        raise ValueError("Wrong covariance token count")
    for tensor in sums.values():
        tensor.div_(count)
    return sums, count
