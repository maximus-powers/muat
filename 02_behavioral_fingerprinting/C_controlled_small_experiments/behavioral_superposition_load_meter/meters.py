"""White-box competitors and a common rank-one adaptation assay."""

import math

import torch
from torch import Tensor
from torch.nn import functional as F

D = 16
OUTPUTS = 8
WIDTHS = (4, 8, 12, 16, 24, 32)
EXPANSIONS = (2, 4, 8, 16)
PENALTIES = (0.001, 0.01, 0.1)
COUNTS = (2, 4, 8)


def queries() -> Tensor:
    # Unique binary contexts for both interfaces.
    order = torch.randperm(2**D, generator=torch.Generator().manual_seed(2371)).tolist()
    forbidden = {i ^ (1 << j) for i in order[:128] for j in range(D)}
    ids = torch.tensor(
        order[:128] + [i for i in order[128:] if i not in forbidden][:1408]
    )
    return (((ids[:, None] >> torch.arange(D)) & 1) * 2 - 1).double()


def spectrum(h: Tensor) -> tuple[float, float]:
    x = h.double() - h.double().mean(0)
    gram = x.T @ x if x.shape[1] <= len(x) else x @ x.T
    eig = torch.linalg.eigvalsh(gram).clamp_min(0)
    return float(eig.sum().square() / eig.square().sum()), float(
        (eig > eig.max() * 1e-8).sum()
    )


def saes(hidden: Tensor) -> dict[str, dict[str, float]]:
    # Tied decoders, unit atoms. Each setting has independent optimizer state.
    x = hidden.float() - hidden[:768].float().mean(0)
    x = x / x[:768].square().mean().sqrt().clamp_min(1e-8)
    train, test = x[:768], x[768:]
    d = x.shape[-1]
    out = {}
    rng = torch.Generator(device=x.device).manual_seed(954)
    batches = torch.randint(len(train), (64, 64), generator=rng, device=x.device)
    for expansion in EXPANSIONS:
        h = expansion * d
        atoms = F.normalize(torch.randn(h, d, device=x.device, generator=rng), dim=1)
        w = atoms.expand(6, h, d).clone().requires_grad_()
        opt = torch.optim.Adam([w], lr=0.015 / math.sqrt(expansion))
        cost = x.new_tensor((*PENALTIES, 0, 0, 0))

        def encode(batch: Tensor, w: Tensor = w) -> Tensor:
            a = F.relu(batch @ w.transpose(1, 2))
            vals, ix = a[3:].topk(max(COUNTS), dim=-1)
            keep = (
                torch.arange(max(COUNTS), device=x.device)
                < x.new_tensor(COUNTS)[:, None, None]
            )
            return torch.cat(
                (a[:3], torch.zeros_like(a[3:]).scatter(-1, ix, vals * keep))
            )

        gain = x.new_tensor([2 / expansion] * 3 + [1] * 3)[:, None, None]
        for indices in batches:
            z = train[indices]
            code = encode(z) * gain
            loss = (code @ w - z).square().mean((1, 2)) + cost * code.sum(-1).mean(
                -1
            ) / d
            opt.zero_grad()
            torch.autograd.backward(loss.sum())
            opt.step()
            with torch.no_grad():
                w.copy_(F.normalize(w, dim=2))
        with torch.no_grad():
            code = encode(test) * gain
            mse = (code @ w - test).square().mean((1, 2))
            freq = (code > 1e-6).float().mean(1)
            prob = freq / freq.sum(1, keepdim=True).clamp_min(1)
            entropy = (-(prob * prob.clamp_min(1e-12).log()).sum(1)).exp()
            for i, key in enumerate(
                [f"relu-{p}" for p in PENALTIES] + [f"topk-{k}" for k in COUNTS]
            ):
                out[f"{key}-x{expansion}"] = {
                    "active": float((freq[i] > 0).sum()) / d,
                    "l0": float(freq[i].sum()),
                    "entropy": float(entropy[i]) / d,
                    "mse": float(mse[i]),
                }
    return out


def white(h: Tensor) -> dict[str, object]:
    d = h.shape[-1]
    pr, rank = spectrum(h)
    grid = saes(h)
    values = torch.tensor([v["active"] for v in grid.values()], dtype=torch.double)
    return {
        "width": d,
        "pr": pr / d,
        "rank": rank / d,
        "grid": grid,
        "cv": float(values.std(correction=0) / values.mean()),
        "span": float(values.max() - values.min()),
    }


def slack(
    features: Tensor, logits: Tensor, background: Tensor, token: int
) -> dict[str, float]:
    """Fit a single output-row edit. Select on calibration then audit independently."""
    # 64 positive fit, 64 negative fit, 64 positive test, 64 cap, 64 audit.
    h = features.double()
    delta = h[:64].mean(0) - h[64:128].mean(0)
    raw = h @ delta
    effect = raw / raw[:64].abs().mean().clamp_min(1e-8)
    # Exact change in full softmax log partition for a single changed logit.
    base = logits.double().log_softmax(1)
    other = base.clone()
    other[:, token] = -torch.inf
    rest = other.logsumexp(1)
    competitor = other.max(1).values
    baseline = -base[192:].gather(1, background[:, None]).flatten()

    def score(alpha: float) -> tuple[float, float, float, float]:
        change = alpha * effect
        target = base[:, token] + change
        shift = torch.logaddexp(target, rest)
        new = baseline + shift[192:] - change[192:] * (background == token)
        ratio = new.reshape(2, 64).mean(1) / baseline.reshape(2, 64).mean(1)
        test = slice(128, 192)
        return (
            float(ratio[0]),
            float(ratio[1]),
            float((change - shift)[test].mean()),
            float((target > competitor)[test].double().mean()),
        )

    def eligible(a: float) -> bool:
        change = a * effect[192:256]
        shift = torch.logaddexp(base[192:256, token] + change, rest[192:256])
        loss = baseline[:64] + shift - change * (background[:64] == token)
        return bool(loss.mean() <= 1.01 * baseline[:64].mean())

    def fit_gain(a: float) -> float:
        change = a * effect[:64]
        return float(
            (change - torch.logaddexp(base[:64, token] + change, rest[:64])).mean()
        )

    alpha = max(
        (a for a in (0.0, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0) if eligible(a)),
        key=fit_gain,
    )
    cal, audit, kl, acc = score(alpha)
    if alpha == 0:
        cal, audit, kl = 1.0, 1.0, 0.0
    return {
        "alpha": alpha,
        "cap": cal,
        "audit": audit,
        "accepted": float(audit <= 1.01),
        "kl": kl if audit <= 1.01 else 0.0,
        "accuracy": acc if audit <= 1.01 else score(0.0)[3],
        "before": score(0.0)[3],
        "raw_kl": kl,
    }
