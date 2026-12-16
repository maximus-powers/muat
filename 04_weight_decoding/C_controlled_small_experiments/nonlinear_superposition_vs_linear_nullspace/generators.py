"""Matched conditional generators and test-time distillation."""

from typing import Any
import torch
from torch import Tensor, nn
from blocks import BASES, D, GRID, PROBES, SIZE, Cohort, block, initial, rng

UPDATES = 400
BATCH = 16
TOKENS = 64
CHECKPOINTS = (200, 400)
BUDGETS = (0, 4, 16, 64)


class Generator(nn.Module):
    def __init__(self, delta: bool) -> None:
        super().__init__()
        self.delta = delta
        self.encoder = nn.Sequential(
            nn.Linear(2 * PROBES * D, 64), nn.SiLU(), nn.Linear(64, 32), nn.Tanh()
        )
        self.decoder = nn.Linear(32, SIZE, bias=False)
        nn.init.normal_(self.decoder.weight, std=0.004)
        self.prior = nn.Parameter(torch.zeros(SIZE) if delta else initial(900))

    def forward(self, y: Tensor, observed: Tensor, base: Tensor) -> Tensor:
        pair = torch.cat([y, observed if self.delta else y], -1).flatten(1)
        z = self.encoder(pair)
        change: Tensor = self.decoder(z)
        return base + self.prior + change


def parameter_count(model: Generator) -> int:
    return sum(p.numel() for p in model.parameters())


def compute(model: Generator) -> dict[str, Any]:
    # One MAC counts as two FLOPs, including the two attention products.
    generate = 2 * (2 * PROBES * D * 64 + 64 * 32 + 32 * SIZE)
    per_token = 2 * (SIZE - D + 2 * 2 * D)
    # First encoder input has no gradient. All other GEMMs have two adjoints.
    update = BATCH * (
        3 * generate - 2 * 2 * PROBES * D * 64 + 2 * 3 * TOKENS * per_token
    )
    return dict(
        parameters=parameter_count(model),
        generator_gemm_flops=generate,
        meta_gemm_flops_per_update=update,
        block_gemm_flops_per_token=per_token,
        scratch_step_gemm_flops=3 * PROBES * per_token,
        forward_in_scratch_steps=generate / (3 * PROBES * per_token),
    )


def train(data: Cohort, delta: bool) -> dict[int, dict[str, Tensor]]:
    torch.manual_seed(725)
    model = Generator(delta)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    g = rng(902)
    batch = torch.arange(BATCH)[:, None]
    states = {}
    for step in range(1, UPDATES + 1):
        # Two distinct teachers per cell. Reverse pairs for the identity margin.
        idx = torch.stack(
            [torch.randperm(8, generator=g)[:2] + 8 * i for i in range(len(GRID))]
        ).flatten()
        b = torch.randint(len(BASES), (BATCH // 2,), generator=g).repeat_interleave(2)
        target = data.target[idx] - data.probes[idx]
        observed = data.observed[idx, b] - data.probes[idx]
        base = data.retained[idx, b]
        w = model(target, observed, base if delta else torch.zeros_like(base))
        first = torch.randint(64, (BATCH, TOKENS // 4), generator=g)
        ids = (
            2 * torch.cat([first, first + 64], 1)[:, :, None] + torch.arange(2)
        ).flatten(1)
        x = data.fresh[idx][batch, ids]
        y = data.truth[idx][batch, ids]
        pred = block(w, x)
        negative = block(w[torch.arange(BATCH) ^ 1], x)
        errors = (pred - y).square().mean(-1)
        correct = errors[:, TOKENS // 2 :].mean(-1)
        wrong = (negative[:, TOKENS // 2 :] - y[:, TOKENS // 2 :]).square().mean((1, 2))
        loss = errors.mean() + 0.25 * (0.005 + correct - wrong).relu().mean()
        optimizer.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]
        optimizer.step()
        if step in CHECKPOINTS:
            states[step] = {
                key: value.detach().clone() for key, value in model.state_dict().items()
            }
    return states


def load_model(state: dict[str, Tensor], delta: bool) -> Generator:
    model = Generator(delta)
    model.load_state_dict(state)
    return model.eval()


@torch.no_grad()
def generate(
    model: Generator, data: Cohort, index: int = 0, override: Tensor | None = None
) -> Tensor:
    target = data.target - data.probes if override is None else override
    base = data.retained[:, index]
    result: Tensor = model(
        target,
        data.observed[:, index] - data.probes,
        base if model.delta else torch.zeros_like(base),
    )
    return result


def distill(data: Cohort) -> dict[int, Tensor]:
    w = nn.Parameter(initial(900).repeat(len(data.ids), 1))
    optimizer = torch.optim.AdamW([w], lr=0.01, weight_decay=0.001)
    trajectory = {}
    for step in range(max(BUDGETS) + 1):
        if step in BUDGETS:
            trajectory[step] = w.detach().clone()
        if step < max(BUDGETS):
            loss = (block(w, data.probes) - data.target).square().mean((1, 2)).sum()
            optimizer.zero_grad()
            loss.backward()  # type: ignore[no-untyped-call]
            optimizer.step()
    return trajectory
