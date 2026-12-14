"""Final-block measurements in unpadded token coordinates."""

import hashlib

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from scipy.optimize import linear_sum_assignment

from fingerprints import OUT
from stage import sha


def relative(pred, ref):
    return float(
        (pred.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-12)
    )


def weights_hash(module):
    digest = hashlib.sha256()
    for name, p in module.state_dict().items():
        digest.update(name.encode())
        digest.update(p.contiguous().view(torch.uint8).cpu().numpy())
    return digest.hexdigest()


def routes(router, x, top, normalized):
    probs = F.linear(x, router).float().softmax(-1)
    vals, ids = probs.topk(top + 1, dim=-1)
    chosen = vals[:, :top]
    if normalized:
        chosen = chosen / chosen.sum(1, keepdim=True)
    return ids[:, :top], chosen.to(x.dtype), vals[:, top - 1] - vals[:, top]


def channel_keys(expert, x):
    return expert.act_fn(expert.gate_proj(x)) * expert.up_proj(x)


def record(block, x):
    if not hasattr(block, "experts"):
        return channel_keys(block, x).float(), None
    ids, g, gap = routes(block.gate.weight, x, block.top_k, block.norm_topk_prob)
    size = block.experts[0].down_proj.in_features
    keys = x.new_zeros((len(x), len(block.experts), size))
    shared = torch.zeros_like(x)
    if hasattr(block, "shared_expert"):
        shared = block.shared_expert(x) * block.shared_expert_gate(x).sigmoid()
    result = torch.zeros_like(x)
    for i, e in enumerate(block.experts):
        idx, rank = torch.where(ids == i)
        if idx.numel():
            raw = channel_keys(e, x[idx])
            keys[idx, i] = raw
            result.index_add_(0, idx, e.down_proj(raw) * g[idx, rank, None])
    mix = x.new_zeros((len(x), len(block.experts))).scatter_(1, ids, g)
    return (keys * mix[:, :, None]).flatten(1).float(), {
        "ids": ids,
        "g": g,
        "gap": gap,
        "keys": keys,
        "shared": shared,
        "output": result + shared,
    }


def assignment(left, right):
    cost = torch.cdist(left.float(), right.float()).cpu().numpy()
    return torch.as_tensor(linear_sum_assignment(cost)[1], device=left.device)


def permute_expert(expert, perm):
    return (
        expert.gate_proj.weight[perm],
        expert.up_proj.weight[perm],
        expert.down_proj.weight[:, perm],
    )


def output(weights, x):
    gate, up, down = weights
    return F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), down)


def aligned_merge(block, x, trace, seed):
    rng = torch.Generator(device=x.device).manual_seed(seed)
    E = len(block.experts)
    order = torch.randperm(E, generator=rng, device=x.device)
    width = trace["keys"].size(-1)
    perms = [torch.randperm(width, generator=rng, device=x.device) for _ in range(E)]
    router = block.gate.weight
    fit = x[:64]
    held = x[64:]

    def fingerprint(rows, experts):
        ids, g, _ = routes(rows, fit, block.top_k, block.norm_topk_prob)
        mix = fit.new_zeros((len(fit), E)).scatter_(1, ids, g)
        contribution = torch.stack([e(fit).float().norm(dim=-1) for e in experts])
        return torch.cat(
            (mix.T.float(), mix.T * contribution, F.normalize(rows.float()) * 0.001), 1
        )

    # Router rows resolve silent experts. Inner permutations preserve each contribution norm.
    ref = fingerprint(router, block.experts)
    candidate = fingerprint(router[order], [block.experts[i] for i in order.tolist()])
    match = assignment(ref, candidate)

    def average(aligned):
        pairing = match if aligned else torch.arange(E, device=x.device)
        mixgate = (router + router[order[pairing]]) * 0.5
        ids, g, _ = routes(mixgate, held, block.top_k, block.norm_topk_prob)
        out = torch.zeros_like(held)
        for i, j in enumerate(pairing.tolist()):
            e = block.experts[i]
            other = block.experts[int(order[j])]
            scrambled = permute_expert(other, perms[j])
            if aligned:
                a = channel_keys(e, fit).T
                b = (
                    F.silu(F.linear(fit, scrambled[0])) * F.linear(fit, scrambled[1])
                ).T
                channel = assignment(a, b)
                scrambled = (
                    scrambled[0][channel],
                    scrambled[1][channel],
                    scrambled[2][:, channel],
                )
            idx, rank = torch.where(ids == i)
            if idx.numel():
                left = (e.gate_proj.weight, e.up_proj.weight, e.down_proj.weight)
                out.index_add_(
                    0,
                    idx,
                    output([(p + q) * 0.5 for p, q in zip(left, scrambled)], held[idx])
                    * g[idx, rank, None],
                )
        return out + trace["shared"][64:]

    naive = average(False)
    aligned = average(True)
    target = trace["output"][64:]
    return {
        "aligned": relative(aligned, target),
        "naive": relative(naive, target),
        "matched": int((order[match] == torch.arange(E, device=x.device)).sum()),
        "rows": [
            {"prompt": i + 64, "naive": relative(n, t), "aligned": relative(a, t)}
            for i, (n, a, t) in enumerate(zip(naive, aligned, target))
        ],
    }


def solve(keys, residual, n, lam=1e-4):
    # One orthogonal projection per expert, followed by one joint solve.
    x = keys[:8].reshape(8, n, -1).transpose(0, 1)
    protect = keys[16:].reshape(-1, n, x.size(-1)).transpose(0, 1)
    z = x - (x @ torch.linalg.pinv(protect, rtol=1e-5)) @ protect
    z = z.transpose(0, 1).flatten(1)
    gram = z @ z.T
    left = torch.linalg.solve(gram + lam * torch.eye(8, device=z.device), residual)
    return z, left


def surgical(name, model, tok, block, keys, last, requests, baseline_hash):
    n = len(block.experts) if hasattr(block, "experts") else 1

    def logits(h):
        return model.lm_head(model.model.norm(h.to(last.dtype))).float()

    y = torch.tensor([r["target_id"] for r in requests], device=last.device)
    before = logits(last)
    with torch.enable_grad():
        variable = last[:8].detach().float().requires_grad_()
        loss = F.cross_entropy(logits(variable), y, reduction="sum")
        grad = -torch.autograd.grad(loss, variable)[0]
        residual = grad * torch.minimum(
            1000 * torch.ones_like(grad[:, :1]),
            2
            * last[:8].float().norm(dim=1, keepdim=True)
            / grad.norm(dim=1, keepdim=True).clamp_min(1e-9),
        )
    z, left = solve(keys, residual, n)
    file = OUT / (name + "-overlay.safetensors")
    save_file(
        {"projected_keys": z.contiguous(), "values": left.contiguous()},
        file,
        metadata={"base_sha256": baseline_hash, "target": "last_block_output"},
    )
    saved = load_file(file, device=str(keys.device))
    delta = (keys @ saved["projected_keys"].T) @ saved["values"]
    assert torch.equal(delta, (keys @ z.T) @ left)
    after = logits(last.float() + delta)
    kl = float(
        F.kl_div(
            after[16:].log_softmax(1), before[16:].softmax(1), reduction="batchmean"
        )
    )
    top = before.argmax(1)
    pred = after.argmax(1)
    successful = (top[:8] != y) & (top[8:16] != y) & (pred[8:16] == y)
    touched = z.reshape(8, n, -1).abs().sum((0, 2)).nonzero().flatten().tolist()
    rows = []

    def decode(t):
        return tok.decode([int(t)])

    for i, r in enumerate(requests):
        rows.append(
            dict(
                **r,
                before=decode(top[i]),
                after=decode(pred[i]),
                paraphrase_before=decode(top[i + 8]),
                paraphrase_after=decode(pred[i + 8]),
                success=bool(successful[i]),
                routed=keys[i].reshape(n, -1).norm(dim=1).nonzero().flatten().tolist(),
            )
        )
    # Replay every nonempty subset using the same projection and a fresh joint solve.
    variants = {}
    coefficients = {}
    for mask in range(1, 256):
        indexes = [i for i in range(8) if mask & (1 << i)]
        sub = z[indexes]
        lhs = sub @ sub.T + 1e-4 * torch.eye(len(indexes), device=z.device)
        values = torch.linalg.solve(lhs, residual[indexes])
        coefficients[str(mask)] = values.contiguous()
        change = (keys @ sub.T) @ values
        new = logits(last.float() + change)
        divergence = F.kl_div(
            new[16:].log_softmax(1), before[16:].softmax(1), reduction="none"
        ).sum(1)
        variants[str(mask)] = {
            "kl": divergence.tolist(),
            "drift": relative(last[16:].float() + change[16:], last[16:]),
            "outputs": [tok.decode([i]) for i in new[:16].argmax(1).tolist()],
            "touched": sub.reshape(len(indexes), n, -1)
            .abs()
            .sum((0, 2))
            .nonzero()
            .flatten()
            .tolist(),
        }
    save_file(coefficients, OUT / (name + "-coefficients.safetensors"))
    # Overlay is a residual at the last MLP output. Removing it restores the same base tensors.
    rollback = weights_hash(model)
    assert rollback == baseline_hash and torch.equal(before, logits(last))
    return {
        "base_sha256": baseline_hash,
        "rollback_sha256": rollback,
        "overlay_sha256": sha(file),
        "experts": n,
        "variants": variants,
        "touched": touched,
        "rows": rows,
        "protected_kl": kl,
        "successes": int(successful.sum()),
        "pass_gate": bool(successful.sum() >= 6 and kl <= 0.01),
        "drift": relative(last[16:].float() + delta[16:], last[16:]),
        "router_frozen": True,
    }
