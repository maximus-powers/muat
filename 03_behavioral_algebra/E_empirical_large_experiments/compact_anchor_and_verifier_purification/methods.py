"""Dense common-coordinate targets, prompt-only routing, and native row decoding."""

import hashlib

import torch
from behavioral_algebra import compile_orbit_denoised_target
from torch import Tensor
from torch.nn import functional as F


def clr(x: Tensor) -> Tensor:
    return x - x.mean(-1, keepdim=True)


def purify(x: Tensor) -> Tensor:
    return compile_orbit_denoised_target(
        x.reshape(-1, 4, x.shape[-1])
    ).repeat_interleave(4, 0)


def transport(
    receiver: Tensor, donor: Tensor, compact: Tensor, base: Tensor, perm: Tensor
) -> dict[str, Tensor]:
    delta = 0.5 * (donor - compact)
    return {
        "compact_anchor_transport": receiver + delta,
        "same_scale_base_transport": receiver + 0.5 * (donor - base),
        "pure_scale_delta_transport": receiver + 0.5 * (base - compact),
        "raw_donor_copy": donor,
        "negated_transport": receiver - delta,
        "shuffled_delta": receiver + delta[perm],
    }


def clusters(prompts: list[str]) -> Tensor:
    features = torch.zeros(len(prompts), 512)
    for i, s in enumerate(prompts):
        for j in range(len(s) - 2):
            k = (
                int.from_bytes(
                    hashlib.sha256(s[j : j + 3].encode()).digest()[:2], "big"
                )
                % 512
            )
            features[i, k] += 1
    x = F.normalize(features)
    train = x[:192]
    centers = train[:1]
    for _ in range(3):
        nxt = (train @ centers.T).max(1).values.argmin()
        centers = torch.cat((centers, train[nxt, None]))
    for _ in range(12):
        assignment = (train @ centers.T).argmax(1)
        centers = F.normalize(F.one_hot(assignment, 4).float().T @ train)
    return (x @ centers.T).argmax(1)


def pool(x: Tensor, y: Tensor, prompts: list[str]) -> dict[str, Tensor]:
    if y.shape != (192,):
        raise ValueError("Calibration requires only screen and probe labels")
    group = clusters(prompts)
    probabilities = x[:, :, :4].softmax(-1)
    entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(-1)
    train = probabilities[:, :192]
    brier = (train - F.one_hot(y, 4)).square().sum(-1)
    hits = (train.argmax(-1) == y).float()
    precision = []
    lcb = []
    for c in range(4):
        mask = group[:192] == c
        n = mask.sum()
        precision.append((n + 4) / (brier[:, mask].sum(1) + 3))
        rate = (hits[:, mask].sum(1) + 1) / (n + 2)
        lcb.append(rate - 1.96 * (rate * (1 - rate) / (n + 2)).sqrt())
    weights = torch.stack(precision, 1)[:, group] / entropy.clamp_min(0.05)
    weights /= weights.sum(0)
    winner = torch.stack(lcb, 1)[:, group].argmax(0)
    return {
        "precision_weighted_log_odds_pool": (weights[:, :, None] * x).sum(0),
        "hard_lcb_winner_take_all": x[winner, torch.arange(len(group))],
        "uniform_log_opinion_pool": x.mean(0),
    }


def clamp(x: Tensor, mask: Tensor) -> Tensor:
    if mask.shape != (len(x), 4) or not torch.all(mask[:, :4].sum(1) == 1):
        raise ValueError("Invalid clamp")
    out = x.clone()
    out[:, :4] += mask[:, :4].float() * 4
    out[:, :4] = clr(out[:, :4])
    return out


def readout(h: Tensor, residual: Tensor) -> Tensor:
    gram = h @ h.T
    gram.diagonal().add_(0.01 * gram.diagonal().mean())
    dual: Tensor = torch.linalg.solve(gram, residual)
    return (dual.T @ h).contiguous()


def merged_scores(h: Tensor, head: Tensor, delta: Tensor) -> Tensor:
    merged = (head.float() + delta).to(head.dtype)
    return h.float() @ merged.float().T


def perplexity(state: dict[str, Tensor], ids: Tensor, delta: Tensor) -> float:
    z = merged_scores(state["anchor"], state["head"], delta)
    norm = torch.logaddexp(state["other"], z.logsumexp(1))
    truth = state["truth"].clone()
    row, col = torch.where(state["labels"][:, None] == ids[None, :])
    truth[row] = z[row, col]
    return float((norm - truth).mean().exp())


def guarded(
    state: dict[str, Tensor], ids: Tensor, delta: Tensor, base_ppl: float
) -> tuple[Tensor, float, float]:
    for scale in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625):
        update = scale * delta
        ppl = perplexity(state, ids, update)
        if ppl <= base_ppl * 1.01:
            return update, ppl, scale
    raise ArithmeticError("Anchor gate failed")


def statistics(z: Tensor, y: Tensor) -> dict[str, float]:
    pred = z[:, :4].argmax(1)
    correct = pred == y
    grouped = pred.view(-1, 4)
    return {
        "accuracy": float(correct.float().mean()),
        "nll": float(F.cross_entropy(z[:, :4], y)),
        "all_four": float(correct.view(-1, 4).all(1).float().mean()),
        "agreement": float((grouped == grouped[:, :1]).all(1).float().mean()),
    }


def byte_scores(logp: Tensor, lengths: Tensor, sizes: Tensor) -> Tensor:
    """Sum teacher-forced token log probabilities per completion, in nats per UTF-8 byte."""
    return (torch.segment_reduce(logp, "sum", lengths=lengths) / sizes).view(-1, 4)


def local_tokens(state: dict[str, Tensor]) -> Tensor:
    index = torch.full((int(state["ids"].max()) + 1,), -1)
    index[state["ids"]] = torch.arange(len(state["ids"]))
    y = index[state["tokens"]]
    if (y < 0).any():
        raise ValueError("Unknown candidate token")
    return y


def folded_scores(state: dict[str, Tensor], rows: Tensor) -> Tensor:
    y = local_tokens(state)
    logp = []
    for start in range(0, len(y), 1024):
        group = slice(start, start + 1024)
        z = state["hidden"][group].float() @ rows.float().T
        logp.append(
            z.gather(1, y[group, None]).flatten()
            - torch.logaddexp(state["tail"][group], z.logsumexp(1))
        )
    return byte_scores(torch.cat(logp), state["lengths"], state["sizes"])
