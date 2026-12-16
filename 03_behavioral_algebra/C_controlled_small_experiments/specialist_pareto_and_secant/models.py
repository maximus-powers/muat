"""Small causal teachers, trained separately from the unlabeled fit panel."""

from copy import deepcopy

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .artifacts import START
from .tasks import CFG, MASK

CONSTRUCTED: list[tuple[int, int]] = []

WIDTH: int = CFG["width"]
HEADS: int = CFG["heads"]


class Attention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.qkv = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 3 * WIDTH))
        self.proj = nn.Linear(WIDTH, WIDTH)
        self.ff = nn.Sequential(
            nn.LayerNorm(WIDTH),
            nn.Linear(WIDTH, 2 * WIDTH),
            nn.GELU(),
            nn.Linear(2 * WIDTH, WIDTH),
        )

    def forward(self, x: Tensor) -> Tensor:
        n, t, d = x.shape
        q, k, v = (
            self.qkv(x)
            .reshape(n, t, 3, HEADS, d // HEADS)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        h = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(h.transpose(1, 2).reshape(n, t, d))
        out: Tensor = x + self.ff(x)
        return out


class CausalConv(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(WIDTH, WIDTH, 9)
        self.norm = nn.LayerNorm(WIDTH)

    def forward(self, x: Tensor) -> Tensor:
        h = self.norm(x).transpose(1, 2)
        return x + F.gelu(self.conv(F.pad(h, (8, 0)))).transpose(1, 2)


class Teacher(nn.Module):
    def __init__(self, depth: int, seed: int, conv: bool = False) -> None:
        super().__init__()
        if not START.exists() and (
            depth not in (1, 2, 4) or seed in CFG["A"]["S_test"]
        ):
            raise PermissionError("Held-out teacher is sealed")
        CONSTRUCTED.append((depth, seed))
        torch.manual_seed(seed)
        self.embed = nn.Embedding(64, WIDTH)
        self.position = nn.Parameter(torch.randn(28, WIDTH) * 0.5)
        self.blocks = nn.Sequential(
            *[(CausalConv() if conv else Attention()) for _ in range(depth)]
        )
        self.output = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 64))
        self.register_buffer("slots", MASK.nonzero().flatten())

    def forward(self, x: Tensor) -> Tensor:
        h = self.blocks(self.embed(x) + self.position)
        out: Tensor = self.output(h.index_select(1, self.slots)).float()
        return out


def train(base: Teacher, x: Tensor, y: Tensor, seed: int) -> Teacher:
    net = deepcopy(base).to(x.device).train()
    opt = torch.optim.AdamW(net.parameters(), lr=CFG["learning_rate"], fused=x.is_cuda)
    gen = torch.Generator(device=x.device).manual_seed(seed)
    draws = torch.randint(
        len(x) * 4,
        (CFG["teacher_steps"], CFG["batch_size"]),
        generator=gen,
        device=x.device,
    )
    for idx in draws.unbind():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            logits = net(x[idx // 4, idx % 4])
            loss = F.cross_entropy(logits.flatten(0, 1), y[idx // 4].flatten())
        loss.backward()  # type: ignore[no-untyped-call]
        opt.step()
    return net.eval()


@torch.no_grad()
def predict(model: Teacher, x: Tensor) -> Tensor:
    return torch.cat([model.forward(batch) for batch in torch.split(x, 512)])


def average(models: list[Teacher]) -> Teacher:
    net = deepcopy(models[0])
    with torch.no_grad():
        for dst, *src in zip(
            net.parameters(), *(m.parameters() for m in models), strict=True
        ):
            dst.copy_(torch.stack(src).mean(0))
    return net
