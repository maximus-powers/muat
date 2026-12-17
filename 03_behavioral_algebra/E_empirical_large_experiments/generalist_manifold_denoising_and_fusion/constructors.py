"""Fitted targets and label-free decision rules."""

from dataclasses import dataclass

import torch
from bank import BANK, SEEDS
from behavioral_algebra import PromptClusters, fit_prompt_clusters
from capture import Panel
from panel import Query
from torch import Tensor, nn

CONSENSUS = "ClusterLCB-CrossSeed-OrbitConsensus"
MANIFOLD = "BehavioralManifoldAutoencoder"
HANDOFF = "MidRollout-MultiSpecialist-Handoff"
SHUFFLE = "Shuffled-Handoff-Control"
UNIFORM = "Uniform-LogPool"
SECANT = "Linear-Logit-Secant"
MID = "Unchanged-Mid-Checkpoint"
SINGLE = "Best-Single-Specialist"


def seed_mean(x: Tensor) -> Tensor:
    return (
        x.reshape(len(x), -1, len(SEEDS), *x.shape[2:])
        .mean(2)
        .repeat_interleave(len(SEEDS), 1)
    )


class BehavioralManifoldAutoencoder(nn.Module):
    """A full-panel code and a local code allow evaluation on new prompts."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(width, 48), nn.Tanh(), nn.Linear(48, 12), nn.Tanh()
        )
        self.decoder = nn.Sequential(nn.Linear(12, 48), nn.GELU(), nn.Linear(48, width))
        self.local = nn.Sequential(nn.Linear(16, 16), nn.Tanh(), nn.Linear(16, 8))
        self.readout = nn.Sequential(nn.Linear(8, 24), nn.GELU(), nn.Linear(24, 4))
        self.dynamics = nn.Sequential(nn.Linear(16, 24), nn.Tanh(), nn.Linear(24, 8))

    def codes(self, probe: Tensor, x: Tensor) -> Tensor:
        z = self.encoder(probe)
        result: Tensor = self.local(torch.cat([x, z.expand(len(x), -1, -1, -1)], -1))
        return result

    def step(self, z: Tensor) -> Tensor:
        a, b = z.unbind(-2)
        result: Tensor = b + self.dynamics(torch.cat((a, b), -1))
        return result

    def forecast(self, probe: Tensor, early_mid: Tensor) -> Tensor:
        if early_mid.size(2) != 2 or probe.size(1) != 2:
            raise ValueError("future input")
        result: Tensor = self.readout(self.step(self.codes(probe, early_mid)))
        return result


def train_manifold(probe: Tensor, fit: Tensor) -> BehavioralManifoldAutoencoder:
    torch.manual_seed(43)
    model = BehavioralManifoldAutoencoder(probe.size(-1))
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    target = seed_mean(fit)
    global_target = seed_mean(probe.unsqueeze(0))[0]
    for _ in range(400):
        idx = torch.randint(len(fit), (48,))
        panel = probe + 0.1 * torch.randn_like(probe)
        noisy = fit[idx] + 0.1 * torch.randn_like(fit[idx])
        z = model.codes(panel, noisy)
        reconstruction = model.readout(z)
        forecast = model.step(z[:, :, :2])
        loss = (model.decoder(model.encoder(panel)) - global_target).square().mean()
        loss = loss + (reconstruction - target[idx]).square().mean()
        loss = loss + (model.readout(forecast) - fit[idx, :, 2]).square().mean()
        loss = loss + 0.2 * (forecast - z[:, :, 2].detach()).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


@dataclass
class Router:
    clusters: PromptClusters
    bounds: Tensor
    precision: Tensor

    def logits(self, texts: list[str]) -> Tensor:
        c = self.clusters.assign(texts)
        return 12 * self.bounds[c] + self.precision[c].log()


def calibrate(texts: list[str], correct: Tensor) -> Router:
    clusters = fit_prompt_clusters(texts, 12)
    groups = clusters.assign(texts)
    bounds = []
    precision = []
    for c in range(12):
        scores = correct[groups == c].float()
        p = (scores.sum(0) + 1) / (len(scores) + 2)
        variance = p * (1 - p) / (len(scores) + 3)
        bounds.append(p - 1.645 * variance.sqrt())
        precision.append(1 / variance)
    return Router(clusters, torch.stack(bounds), torch.stack(precision))


def consensus(logits: Tensor, raw: Tensor, alt: Tensor) -> tuple[Tensor, Tensor]:
    p, q = raw.softmax(-1), alt.softmax(-1)
    votes = seed_mean(torch.nn.functional.one_hot(p.argmax(-1), 4).float())
    agreement = votes.gather(-1, p.argmax(-1, keepdim=True)).squeeze(-1)
    spread = (p - q).abs().sum(-1)
    w = (logits + 2 * agreement - 3 * spread).softmax(-1).unsqueeze(-1)
    return (((raw + alt) * 0.5 * w).sum(1), w)


def rollout(
    q: list[Query], first: Tensor, second: Tensor, router: Router, shuffle: bool = False
) -> tuple[Tensor, Tensor, Tensor]:
    rows = torch.arange(len(q))
    rng = torch.Generator().manual_seed(5811)

    def choose(texts: list[str]) -> Tensor:
        choices = router.logits(texts).argmax(1)
        if shuffle:
            return choices[torch.randperm(len(q), generator=rng)]
        return choices

    left = choose([r.first for r in q])
    x = first[rows, left].argmax(-1)
    right = choose([r.follow(int(v)) for r, v in zip(q, x, strict=True)])
    return x, second[rows, x, right].argmax(-1), torch.stack([left, right], 1)


@dataclass
class Predictions:
    scores: dict[str, Tensor]
    kl: dict[str, Tensor]
    donors: Tensor
    same: Tensor
    trace: dict[str, Tensor]


def forward(target: Tensor, estimate: Tensor) -> Tensor:
    a = target.double().log_softmax(-1)
    b = estimate.double().log_softmax(-1)
    return (a.exp() * (a - b)).sum(-1).mean(-1).clamp_min(0)


@torch.no_grad()
def predict(
    q: list[Query],
    p: Panel,
    router: Router,
    model: BehavioralManifoldAutoencoder,
    probe: Tensor,
) -> Predictions:
    early, mid, late, final = p.steps.unbind(2)
    route = router.logits([r.text for r in q])
    fused, w = consensus(route, final, p.orbit)
    cleaned = model.readout(model.codes(probe[:, 3:], final.unsqueeze(2))).squeeze(2)
    future = model.forecast(probe[:, :2], p.steps[:, :, :2])
    secant = 2 * mid - early
    kl = {
        name: forward(late, value)
        for name, value in [(MANIFOLD, future), (MID, mid), (SECANT, secant)]
    }
    # Equal stage spacing. Three-point least-squares line evaluated at stage four.
    values = {
        CONSENSUS: fused,
        MANIFOLD: (cleaned * w).sum(1),
        UNIFORM: final.mean(1),
        SECANT: ((-2 * early + mid + 4 * late) / 3).mean(1),
        "Two-point secant": (2 * late - mid).mean(1),
        "Cluster only": (route.softmax(1).unsqueeze(-1) * final).sum(1),
    }
    scores = {name: a.argmax(-1) for name, a in values.items()}
    mask = torch.tensor([bool(r.first) for r in q])
    composites = [r for r in q if r.first]
    trace = {}
    for name in (HANDOFF, SHUFFLE):
        x, y, pair = rollout(composites, p.first, p.second, router, name == SHUFFLE)
        scores[name] = scores[CONSENSUS].clone()
        scores[name][mask] = y
        trace[name] = torch.cat((x[:, None], pair), 1)
    same = final.argmax(-1)
    same[mask] = p.second[
        torch.arange(len(p.first))[:, None], p.first.argmax(-1), torch.arange(len(BANK))
    ].argmax(-1)
    trace["first"] = p.first.argmax(-1)
    return Predictions(scores, kl, final.argmax(-1), same, trace)
