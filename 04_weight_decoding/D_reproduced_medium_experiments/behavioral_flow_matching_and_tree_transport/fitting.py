"""Train subject maps, a recurrent latent diffusion baseline and paired flows."""

from __future__ import annotations

import math

import torch
from panels import settings
from torch import Tensor, nn
from weight_decoding.behavioral_flow_transport import (
    GRAPHS,
    Graph,
    Receiver,
    Velocity,
    states,
)


def subjects(count: int, seed: int, graph: Graph, device: str) -> Tensor:
    """Independent, planted low-rank specialists refined on synthetic contexts."""
    generator = torch.Generator(device=device).manual_seed(seed)

    def rand(*shape: int) -> Tensor:
        return torch.randn(*shape, device=device, generator=generator)

    # Reuse a common family basis but draw fresh coefficients per subject.
    basis = torch.randn(6, 3, 8, 8, generator=torch.Generator().manual_seed(91)).to(
        device
    )
    base = torch.eye(8, device=device).repeat(1, 3, 1, 1)
    base[:, -1] *= 0.22
    teacher = base + 0.045 * torch.einsum("nf,fijk->nijk", rand(count, 6), basis)
    x = torch.nn.functional.one_hot(rand(128, 8, 8).argmax(-1), 8).float()
    target = states(teacher, x, graph)[0]
    w = nn.Parameter(base.repeat(count, 1, 1, 1))
    optimizer = torch.optim.Adam([w], lr=0.012)
    for _ in range(settings()["teacher_updates"]):
        loss = (states(w, x, graph)[0] - target).square().mean()
        optimizer.zero_grad()
        torch.autograd.backward(loss)
        optimizer.step()
    return w.detach()


class Diffusion(nn.Module):
    """Denoising autoencoder and conditional recurrent denoiser across blocks."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 16))
        self.decoder = nn.Sequential(nn.Linear(16, 64), nn.SiLU(), nn.Linear(64, 64))
        self.context = nn.Linear(258, 64)
        self.recurrence = nn.GRU(17, 64, batch_first=True)
        self.out = nn.Linear(64, 16)

    def noise(self, x: Tensor, t: Tensor, z: Tensor, graph: Graph) -> Tensor:
        cond = torch.cat((z.flatten(1), x.new_tensor(graph).expand(len(z), 2)), 1)
        h = self.context(cond).unsqueeze(0)
        seq = torch.cat((x, t.expand(-1, 3, 1)), 2)
        v: Tensor = self.out(self.recurrence(seq, h)[0])
        return v

    def sample(self, prior: Tensor, z: Tensor, graph: Graph, steps: int = 8) -> Tensor:
        x = torch.randn(len(z), 3, 16, device=z.device)
        for i in range(steps, 0, -1):
            angle = 1.48 * i / steps
            t = x.new_full((len(z), 1, 1), i / steps)
            eps = self.noise(x, t, z, graph)
            clean = (x - math.sin(angle) * eps) / math.cos(angle)
            prev = 1.48 * (i - 1) / steps
            x = math.cos(prev) * clean + math.sin(prev) * eps
        result: Tensor = prior + self.decoder(x).reshape_as(prior) * 0.1
        return result


def train(fit: Tensor) -> tuple[Velocity, Diffusion, Tensor, dict[str, list[float]]]:
    cfg = settings()
    graphs = list(GRAPHS.values())[:2]
    n = cfg["fit_per_shape"]
    models = []
    for i, g in enumerate(graphs):
        maps = subjects(n, cfg["seed"] + i, g, str(fit.device))
        native = Receiver(torch.eye(8, device=fit.device).expand(n, -1, -1), maps)
        models.append(native.chart(fit)[0])
    weights = torch.stack(models)
    priors = weights.mean(1)
    diff = Diffusion().to(fit.device)
    opt = torch.optim.AdamW(diff.parameters(), lr=0.003)
    residual = (weights - priors[:, None]).flatten(-2) / 0.1
    history: dict[str, list[float]] = {"autoencoder": [], "noise": [], "flow": []}
    for i in range(cfg["autoencoder_updates"]):
        code = diff.encoder(residual + torch.randn_like(residual) * 0.02)
        reconstruction = diff.decoder(code + torch.randn_like(code) * 0.02)
        loss = (reconstruction - residual).square().mean()
        opt.zero_grad()
        torch.autograd.backward(loss)
        opt.step()
        if i % 50 == 0:
            history["autoencoder"].append(loss.item())
    encoded = diff.encoder(residual).detach()
    # Train the recurrent latent baseline first.
    goals = [states(w, fit, g)[0] for w, g in zip(models, graphs)]
    for i in range(cfg["generator_updates"]):
        j = i % 2
        t = torch.rand(n, 1, 1, device=fit.device)
        eps = torch.randn_like(encoded[j])
        x = (1.48 * t).cos() * encoded[j] + (1.48 * t).sin() * eps
        noise = (diff.noise(x, t, goals[j], graphs[j]) - eps).square().mean()
        opt.zero_grad()
        torch.autograd.backward(noise)
        opt.step()
        if i % 50 == 0:
            history["noise"].append(noise.item())
    field = Velocity().to(fit.device)
    optimizer = torch.optim.AdamW(field.parameters(), lr=0.002)
    for i in range(cfg["generator_updates"]):
        j = i % 2
        end = weights[j]
        start = priors[j].expand_as(end).clone()
        start[::2] = end.roll(1, 0)[::2]
        t = torch.rand(n, 1, 1, 1, device=fit.device)
        x = start + t * (end - start)
        y, h = states(x, fit, graphs[j])
        goal = goals[j]
        # Identical paths and labels for masked and live feedback.
        losses = []
        for err, hidden in ((y - goal, h), (torch.zeros_like(y), torch.zeros_like(h))):
            v = field(x, t, goal, err, hidden, graphs[j], slice(None))
            losses.append((v - (end - start)).square().mean())
        flow = torch.stack(losses).mean()
        optimizer.zero_grad()
        torch.autograd.backward(flow)
        optimizer.step()
        if i % 50 == 0:
            history["flow"].append(flow.item())
    return field.eval(), diff.eval(), priors, history
