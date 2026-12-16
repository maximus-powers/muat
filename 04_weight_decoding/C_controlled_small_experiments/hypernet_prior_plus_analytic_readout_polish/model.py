"""Small two-block receivers and fit-only functional supervision."""

import hashlib
import os
from math import sqrt
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

D, T, BLOCKS, ENCODE = 8, 4, 2, 32
WIDTH = 64
SIZE = BLOCKS * 7 * D * D
STATE = Path(
    "/Users/max/muat/.local_agent_state/refinement_state/hypernet_prior_plus_analytic_readout_polish"
)
CHECKPOINT = STATE / "generator.pt"
SEEN = [(i, j) for i in range(4) for j in range(4) if i != j]
ENC = 172
POL = 173
GATE = 174


def configure() -> None:
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        if os.environ.get(key) != "3":
            raise RuntimeError(key)
    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") != ""
        or os.environ.get("PYTHONDONTWRITEBYTECODE") != "1"
    ):
        raise RuntimeError("Require CPU environment")
    torch.set_num_threads(3)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def rng(seed: int) -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed(seed)


def inputs(seed: int, n: int) -> Tensor:
    return torch.randn(n, T, D, generator=rng(seed))


def random_weights(seed: int) -> Tensor:
    return torch.randn(BLOCKS, 7, D, D, generator=rng(seed)) / sqrt(D)


def task(attention: int, gate: int, seed: int) -> Tensor:
    common = random_weights(201)
    skills = torch.cat(
        (random_weights(210 + attention)[:, :4], random_weights(220 + gate)[:, 4:]), 1
    )
    return 0.68 * common + 0.52 * skills + 0.08 * random_weights(seed)


def forward(x: Tensor, w: Tensor) -> tuple[Tensor, list[Tensor]]:
    """Each weight batch acts on its own panel of sequences."""
    features = []
    for layer in w.unbind(-4):
        q, k, v, o, g, u, d = layer.unsqueeze(-4).unbind(-3)
        h = F.normalize(x, dim=-1) * sqrt(D)
        attention = ((h @ q) @ (h @ k).transpose(-1, -2) / sqrt(D)).softmax(-1) @ (
            h @ v
        )
        x = x + attention @ o
        h = F.normalize(x, dim=-1) * sqrt(D)
        gated = F.silu(h @ g) * (h @ u)
        x = x + gated @ d
        features.extend([attention, gated])
    return x, features


def predict(x: Tensor, w: Tensor) -> Tensor:
    return forward(x, w)[0]


class Generator(nn.Module):
    mean: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.prior = nn.Parameter(random_weights(310) * 0.65)
        self.net = nn.Sequential(
            nn.Linear(ENCODE * T * D, WIDTH),
            nn.SiLU(),
            nn.Linear(WIDTH, WIDTH),
            nn.Tanh(),
            nn.Linear(WIDTH, SIZE, bias=False),
        )
        self.register_buffer("mean", torch.zeros(ENCODE, T, D))

    def forward(self, y: Tensor) -> Tensor:
        delta: Tensor = self.net((y - self.mean).flatten(1))
        return self.prior + 0.20 * delta.reshape(-1, BLOCKS, 7, D, D)


def fingerprint(net: Generator) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(net.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.contiguous().numpy().tobytes())
    return digest.hexdigest()


def train() -> tuple[Generator, list[float]]:
    configure()
    torch.default_generator.manual_seed(412)
    net = Generator()
    teachers = torch.stack([task(*SEEN[i % 12], 1000 + i) for i in range(64)])
    y = predict(inputs(ENC, ENCODE), teachers)
    net.mean.copy_(y.mean(0))
    optim = torch.optim.AdamW(net.parameters(), lr=0.003, foreach=False)
    sampler = rng(413)
    losses = []
    for step in range(1800):
        if step in (1200, 1600):
            optim.param_groups[0]["lr"] *= 0.3
        idx = torch.randperm(64, generator=sampler)[:12]
        x = inputs(10000 + step, 12)
        target = predict(x, teachers[idx])
        generated = net(y[idx])
        pos = (predict(x, generated) - target).square().mean((1, 2, 3))
        neg = (predict(x, generated.roll(1, 0)) - target).square().mean((1, 2, 3))
        loss = (pos + 0.15 * F.relu(0.12 + pos - neg)).mean()
        optim.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]
        optim.step()
        if step % 100 == 99:
            losses.append(float(loss.detach()))
    return net.eval(), losses


if __name__ == "__main__":
    if CHECKPOINT.exists():
        raise FileExistsError("Preserve the existing generator checkpoint")
    model, trace = train()
    STATE.mkdir(exist_ok=True, parents=True)
    torch.save({"model": model.state_dict(), "trace": trace}, CHECKPOINT)
    print(fingerprint(model), trace)
