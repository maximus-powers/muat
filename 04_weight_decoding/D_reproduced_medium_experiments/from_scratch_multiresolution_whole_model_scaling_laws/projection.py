"""Activation subspace projection, rotary head resizing and residual ridge solves."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from metrics import Row, check
from teacher_inputs import WIDTH, HEADS, INNER, DAMPING, SEED


def haar(d: int, seed: int, device: Any) -> Any:
    g = torch.Generator(device=device).manual_seed(seed)
    q, r = torch.linalg.qr(
        torch.randn(d, d, generator=g, dtype=torch.float64, device=device)
    )
    return q * r.diag().sign()


def basis(gram: Any) -> tuple[Any, Row]:
    # Eigenvectors of the uncentered second moment are right singular vectors.
    eig, vec = torch.linalg.eigh(gram.double())
    check(float(eig[-WIDTH]) > 0, "Insufficient activation rank")
    q = haar(WIDTH, SEED, gram.device)
    p = vec[:, -WIDTH:] @ q
    err = float((p.T @ p - torch.eye(WIDTH, device=p.device)).abs().max())
    check(err < 1e-8, "Nonisometric chart")
    return p.float(), dict(
        energy=float(eig[-WIDTH:].sum() / eig.sum()),
        orthogonality_error=err,
        rank=WIDTH,
        seed=SEED,
    )


def refit(x: Any, y: Any, prior: Any) -> tuple[Any, Row]:
    """Solve min ||X W - Y||^2 + lambda ||W - W0||^2 in the smaller space."""
    x, y, prior = x.float(), y.float(), prior.float()
    delta = y - x @ prior
    dual = x.size(1) > x.size(0)
    gram = x @ x.T if dual else x.T @ x
    penalty = gram.diagonal().sum() * (DAMPING / x.size(1))
    check(float(penalty) > 0, "Zero feature energy")
    gram.diagonal().add_(penalty)
    chol = torch.linalg.cholesky(gram)
    solve = torch.cholesky_solve(delta if dual else x.T @ delta, chol)
    updated = prior + (x.T @ solve if dual else solve)
    return updated, dict(
        before=float(delta.square().mean()),
        after=float((y - x @ updated).square().mean()),
        penalty=float(penalty),
    )


def pooling(n: int, m: int, device: Any) -> Any:
    """Overlap of uniform intervals. Orthogonal columns on exact expansion."""
    a = torch.arange(n, device=device) / n
    b = torch.arange(m, device=device)[:, None] / m
    weights = (torch.minimum(a + 1 / n, b + 1 / m) - torch.maximum(a, b)).clamp_min(0)
    return weights * (n * m) ** 0.5


def rotary_map(heads: int, d: int, device: Any) -> Any:
    # Fold heads and log-frequency bins separately, with identical real/imaginary maps.
    group = pooling(heads, HEADS, device)
    freq = pooling(d // 2, WIDTH // HEADS // 2, device)
    return torch.kron(group, torch.block_diag(freq, freq))


def transfer(src: Any, dst: Any, cfg: Any, p: Any) -> None:
    """Absorb the complete input and post-attention RMS gains before transport."""
    a, b = src.self_attn, dst.self_attn
    heads = cfg.num_attention_heads
    kv = cfg.num_key_value_heads
    d = getattr(cfg, "head_dim", None) or cfg.hidden_size // heads
    s = src.input_layernorm.weight.float()[:, None] * p
    t = rotary_map(heads, d, p.device)
    if hasattr(a, "qkv_proj"):
        weights = a.qkv_proj.weight.split([heads * d, kv * d, kv * d])
    else:
        weights = [getattr(a, f"{k}_proj").weight for k in "qkv"]
    for k, w in zip("qkv", weights, strict=True):
        count = heads if k == "q" else kv

        def expand(x: Any) -> Any:
            return (
                x.reshape(count, d, -1)
                .repeat_interleave(heads // count, dim=0)
                .reshape(heads * d, -1)
                .float()
            )

        out = getattr(b, f"{k}_proj")
        out.weight.copy_(t @ expand(w) @ s)
        bias = getattr(getattr(a, f"{k}_proj", None), "bias", None)
        out.bias.zero_()
        if bias is not None:
            out.bias.copy_((t @ expand(bias)).flatten())
    b.o_proj.weight.copy_(p.T @ a.o_proj.weight.float() @ t.T)
    b.o_proj.bias.zero_()
    s = src.post_attention_layernorm.weight.float()[:, None] * p
    if hasattr(src.mlp, "gate_up_proj"):
        gate, up = src.mlp.gate_up_proj.weight.chunk(2)
    else:
        gate, up = src.mlp.gate_proj.weight, src.mlp.up_proj.weight
    missing = INNER - gate.size(0)
    check(missing >= 0, "No neuron removal")
    dst.mlp.gate_proj.weight.copy_(F.pad(gate.float() @ s, (0, 0, 0, missing)))
    dst.mlp.up_proj.weight.copy_(F.pad(up.float() @ s, (0, 0, 0, missing)))
    dst.mlp.down_proj.weight.copy_(
        F.pad(p.T @ src.mlp.down_proj.weight.float(), (0, missing))
    )
    dst.input_layernorm.weight.fill_(1)
    dst.post_attention_layernorm.weight.fill_(1)


def attention(layer: Any, x: Any, positions: Any, rope: Any) -> Any:
    return layer.self_attn(
        hidden_states=layer.input_layernorm(x),
        attention_mask=None,
        position_ids=positions,
        position_embeddings=rope,
        use_cache=False,
    )[0]


def responses(model: Any, x: Any, pos: Any, idx: Any) -> tuple[Any, Any, list[Any]]:
    gram = torch.zeros(x.size(-1), x.size(-1), device=x.device, dtype=torch.float64)
    rope = model.rotary_emb(x, pos)
    deltas = []
    for layer in model.layers:
        # Use pre-gain residuals in the same RMS units at every depth.
        z = F.normalize(x[idx].float())
        gram.add_((z.T @ z).double())
        a = attention(layer, x, pos, rope)
        x = x + a
        m = layer.mlp(layer.post_attention_layernorm(x))
        x = x + m
        deltas.append((a[idx].cpu(), m[idx].cpu()))
    return (
        gram,
        F.rms_norm(x[idx].float(), (x.size(-1),), eps=model.config.rms_norm_eps),
        deltas,
    )


def compile_layers(
    source: Any, model: Any, p: Any, x: Any, pos: Any, idx: Any, deltas: list[Any]
) -> tuple[Any, list[Row]]:
    rope = model.rotary_emb(x, pos)
    trace = []
    for i, (src, dst, (a, m)) in enumerate(
        zip(source.layers, model.layers, deltas, strict=True)
    ):
        transfer(src, dst, source.config, p)
        # Record the live output-projection inputs at the causal query positions.
        values = []

        def capture(module: Any, args: Any) -> None:
            values.append(args[0][idx].float())

        hook = dst.self_attn.o_proj.register_forward_pre_hook(capture)
        try:
            attention(dst, x, pos, rope)
        finally:
            hook.remove()
        w = dst.self_attn.o_proj.weight
        solution, o = refit(values.pop(), a.cuda().float() @ p, w.T)
        w.copy_(solution.T)
        x = x + attention(dst, x, pos, rope)
        y = dst.post_attention_layernorm(x)
        mlp = dst.mlp
        h = F.silu(mlp.gate_proj(y[idx])) * mlp.up_proj(y[idx])
        w = mlp.down_proj.weight
        solution, down = refit(h, m.cuda().float() @ p, w.T)
        w.copy_(solution.T)
        x = x + mlp(y)
        trace.append(dict(o=o, down=down))
        if i % 8 == 0:
            print("layer", i, o["after"], down["after"], flush=True)
    return model.norm(x)[idx], trace
