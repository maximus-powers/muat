"""Graph generation for every trunk weight. No external trunk for synthesis."""

from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from weight_decoding.coupled_varpro import varpro_basis  # type: ignore[import-untyped]
from weight_decoding.generation import GraphTokenHypernet  # type: ignore[import-untyped]

from benchmark import prose, tasks, tokens
from teachers import CHOICES, forward, restore

WIDTHS = (32, 128, 512)
BUDGETS = (8, 24, 48)
STEPS = 55


def trunk(m: Any) -> dict[str, Tensor]:
    return {k: p.detach() for k, p in m.named_parameters() if p.requires_grad}


def create(m: Any, index: int, editor: bool) -> GraphTokenHypernet:
    cfg = m.config
    w = cfg.hidden_size
    n = cfg.num_hidden_layers
    # Seven projection matrices and two norm vectors per layer plus final norm.
    size = sum(p.numel() for p in trunk(m).values())
    rows = (size + n * w - 1) // (n * w)
    torch.manual_seed(233 + index)
    g = GraphTokenHypernet(
        2,
        layers=n,
        chunks=1,
        rows=rows,
        columns=w,
        width=WIDTHS[index],
        rank=(2, 8, 16)[index],
    ).cuda()
    with torch.no_grad():
        if editor:
            g.prior.zero_()
        else:
            pos = 0
            for p in trunk(m).values():
                if p.ndim == 1:
                    g.prior.view(-1)[pos : pos + p.numel()].fill_(1.0)
                pos += p.numel()
    return g


def generate(
    g: GraphTokenHypernet, z: Tensor, base: dict[str, Tensor]
) -> dict[str, Tensor]:
    buf: Tensor = g(z[None].cuda()).flatten()
    pos = 0
    out = {}
    for k, p in base.items():
        out[k] = p + buf[pos : pos + p.numel()].view_as(p)
        pos += p.numel()
    return out


def train(
    m: Any,
    tk: Any,
    scale: int,
    index: int,
    ids: Tensor,
    data: dict[str, Tensor],
    editor: bool,
) -> tuple[GraphTokenHypernet, list[float]]:
    g = create(m, index, editor)
    zero = {k: torch.zeros_like(v) for k, v in trunk(m).items()}
    bases = []
    if editor:
        for d in range(5):
            for key in "AB":
                restore(m, scale, key, d)
                bases.append({k: v.clone() for k, v in trunk(m).items()})
    x = tokens(tk, [q.prompt for q in tasks("supervision")]).cuda()
    streams = torch.stack([data[f"stream_{d}{key}"] for d in range(5) for key in "AB"])
    mean = streams.float().mean(0)
    mean[:, -1, CHOICES] = data["supervision_star"]
    opt = torch.optim.AdamW(g.parameters(), lr=0.00015, fused=True)
    history = []
    for step in range(STEPS):
        donor = step % 11
        samples = torch.randint(len(x), (12,))
        if donor == 10:
            panel = data["probe_star"]
            target = mean[samples]
        else:
            panel = data["probe_raw"][:, donor]
            target = streams[donor, samples].float()
        w = generate(
            g, panel[ids], bases[(step + step // 11 + 1) % 10] if editor else zero
        )
        batch = x[samples]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = torch.func.functional_call(
                m, w, (batch,), {"attention_mask": batch.ne(0), "logits_to_keep": 2}
            ).logits.float()
        y = target.cuda()
        loss = F.kl_div(
            logits.log_softmax(-1), y.softmax(-1), reduction="batchmean"
        ) / 2 + F.kl_div(
            logits[:, -1, CHOICES].log_softmax(-1),
            y[:, -1, CHOICES].softmax(-1),
            reduction="batchmean",
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()  # type: ignore[no-untyped-call]
        nn.utils.clip_grad_norm_(g.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        history.append(float(loss.detach()))
    return g, history


@torch.no_grad()
def compile_model(
    m: Any, g: GraphTokenHypernet, z: Tensor, editor: bool = False
) -> None:
    base = trunk(m)
    if not editor:
        base = {k: torch.zeros_like(v) for k, v in base.items()}
    result = m.load_state_dict(generate(g, z, base), strict=False)
    assert (
        set(result.missing_keys) == {"model.embed_tokens.weight", "lm_head.weight"}
        and not result.unexpected_keys
    )


@torch.no_grad()
def hidden(m: Any, x: Tensor) -> Tensor:
    h: Tensor = m.model(x, attention_mask=x.ne(0)).last_hidden_state
    return h


@torch.no_grad()
def polish(
    m: Any, tk: Any, target: Tensor, linear: bool = False, *, penalty: float = 10.0
) -> None:
    # The tied head is fixed. Solve the diagonal readout in the last RMSNorm.
    x = tokens(tk, [q.prompt for q in tasks("polish_fit")]).cuda()
    h = hidden(m, x)[:, -1].double()
    e = m.lm_head.weight.double()
    residual = target.cuda().double() - h @ e[CHOICES].T
    if linear:
        b = varpro_basis(h, residual, 2, 0.001)
        delta = b @ (b.T @ (h.T @ residual))
        m.lm_head.weight = nn.Parameter(
            m.lm_head.weight.detach().clone(), requires_grad=False
        )
        m.lm_head.weight[CHOICES] += delta.T.float()
        return
    norm = m.model.norm.weight
    design = ((h / norm)[:, None, :] * e[CHOICES]).flatten(0, 1)
    gram = design.T @ design
    covariance = torch.zeros_like(gram)
    count = 0
    for chunk in tokens(tk, prose("general_fluency")).split(8):  # type: ignore[no-untyped-call]
        t = chunk.cuda()
        fresh = hidden(m, t)[t.ne(0)].double() / norm
        covariance.add_(fresh.T @ fresh)
        count += len(fresh)
    gram += penalty * (covariance / count) * (e.T @ e / len(e))
    gram.diagonal().add_(0.01)
    norm.add_(torch.linalg.solve(gram, design.T @ residual.flatten()).float())


@torch.no_grad()
def nll(m: Any, tk: Any, split: str) -> float:
    total, count = 0.0, 0
    for b in tokens(tk, prose(split)).split(8):  # type: ignore[no-untyped-call]
        x = b.cuda()
        z = forward(m, x[:, :-1], 0)
        valid = x[:, :-1].ne(0)
        total += float(F.cross_entropy(z[valid], x[:, 1:][valid], reduction="sum"))
        count += int(valid.sum())
    return total / count
