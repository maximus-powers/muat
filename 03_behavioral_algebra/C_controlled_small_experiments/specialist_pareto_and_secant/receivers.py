"""Generate standalone blocks on probes and supervise on fresh responses."""

from copy import deepcopy

import torch
from behavioral_refinement import (
    AnytimeResidualStream,
    DualStateWeightRefiner,
    OneShotParallelStreamDecoder,
    RefinementBlock,
    RefinerConfig,
    active_parameter_count,
    match_parameter_count,
    rematerialized_refiner_anytime_loss,
    rollout_refiner_blocks,
)
from torch import Tensor, nn
from torch.nn import functional as F

from .tasks import CFG, Data


class Prefix(nn.Module):
    table: Tensor
    """A frozen positional random projection and explicit slot and domain codes."""

    def __init__(self) -> None:
        super().__init__()
        rng = torch.Generator().manual_seed(CFG["prefix_seed"])
        self.register_buffer("table", torch.randn(24, 64, 64, generator=rng) / 5)

    def forward(self, x: Tensor) -> Tensor:
        h = self.table[torch.arange(24, device=x.device), x[:, :24]].sum(1)
        domain = F.one_hot(x[:, 3], 4).float() * 4
        code = torch.cat((h, domain), -1)
        slots = torch.eye(4, device=x.device) * 4
        return torch.cat(
            (code[:, None].expand(-1, 4, -1), slots.expand(len(x), -1, -1)), -1
        ).flatten(0, 1)


def chart(p: Tensor) -> Tensor:
    z = p.log()
    return z - z.mean(-1, keepdim=True)


def soft_loss(logits: Tensor, target: Tensor) -> Tensor:
    return -(target * logits.log_softmax(-1)).sum(-1).mean()


class Generators(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(CFG["meta_seed"])
        self.prefix = Prefix()
        width = CFG["stream_width"]
        self.stream = AnytimeResidualStream(72, width, 64)
        self.control = deepcopy(self.stream)
        config = RefinerConfig(
            256 * 4 * 64,
            width,
            CFG["rank"],
            hidden_dim=CFG["hidden_dim"],
            depth=CFG["blocks"],
            use_anchor_context=True,
        )
        self.dual = DualStateWeightRefiner(config)
        self.parallel: OneShotParallelStreamDecoder = match_parameter_count(self.dual)
        if active_parameter_count(self.dual) != active_parameter_count(self.parallel):
            raise ValueError("Unequal active capacity")

    def meta_train(
        self, data: Data, bank: list[tuple[Tensor, Tensor]]
    ) -> dict[str, object]:
        """One bank of singles and global convex mixtures, never domain routing."""
        probes = self.prefix.forward(data.probes[0])
        fit = self.prefix.forward(data.fit)
        rng = torch.Generator().manual_seed(CFG["meta_seed"])
        weights = torch.cat(
            (
                torch.eye(4),
                -torch.rand(CFG["A"]["mixtures"] - 4, 4, generator=rng).log(),
            )
        )
        weights /= weights.sum(-1, keepdim=True)
        wide = [p for p in self.parameters() if p.numel() > 100000]
        narrow = [p for p in self.parameters() if p.numel() <= 100000]
        opt = torch.optim.AdamW(
            [{"params": wide, "lr": 0.000003}, {"params": narrow, "lr": 0.002}],
            fused=fit.is_cuda,
        )
        history = []
        for epoch in range(CFG["meta_epochs"]):
            losses = []
            for i in torch.randperm(len(weights), generator=rng).tolist():
                panel, queries = bank[i % len(bank)]
                w = weights[i].to(fit.device)
                idx = torch.randint(len(fit), (CFG["fit_batch"],), generator=rng).to(
                    fit.device
                )
                z = chart(torch.einsum("s,snc->nc", w, panel))
                target = torch.einsum("s,snc->nc", w, queries[:, idx])
                opt.zero_grad(set_to_none=True)
                dual_loss = rematerialized_refiner_anytime_loss(
                    self.stream,
                    self.dual,
                    probes,
                    z,
                    fit[idx],
                    target,
                    checkpointed=False,
                    loss_fn=soft_loss,
                )
                outputs = self.control.forward_prefixes(
                    fit[idx], self.parallel.forward(z)
                )
                parallel_loss = torch.stack(
                    [soft_loss(out, target) for out in outputs.values()]
                ).mean()
                (dual_loss + parallel_loss).backward()  # type: ignore[no-untyped-call]
                opt.step()
                losses.append(torch.stack((dual_loss, parallel_loss)).detach())
            history.append(torch.stack(losses).mean(0).tolist())
        self.eval().requires_grad_(False)
        return {
            "weights": weights.tolist(),
            "active_per_generator": active_parameter_count(self.dual),
            "mean_prefix_ce_dual_parallel": history,
        }

    @torch.no_grad()
    def standalone(self, x: Tensor, p: Tensor, panel: Tensor) -> dict[str, Tensor]:
        z = chart(panel.reshape(-1, 64))
        blocks = rollout_refiner_blocks(
            self.stream, self.dual, self.prefix.forward(p), z
        )
        parallel = self.parallel.forward(z)
        inputs = self.prefix.forward(x)
        outputs = self.stream.forward_prefixes(inputs, blocks, CFG["A"]["depths"])
        rows = {
            f"dual_k{k}": v.reshape(-1, 4, 64).softmax(-1) for k, v in outputs.items()
        }
        rows["parallel_k8"] = (
            self.control.forward(inputs, parallel).reshape(-1, 4, 64).softmax(-1)
        )
        return rows


class Student(nn.Module):
    """Pointwise distillation after a single probe rollout."""

    def __init__(self, gen: Generators) -> None:
        super().__init__()
        self.stream = deepcopy(gen.stream).requires_grad_(True)
        d, rank, k = CFG["stream_width"], CFG["rank"], CFG["blocks"]
        self.write = nn.Parameter(torch.zeros(k, d, rank))
        self.read = nn.Parameter(torch.zeros(k, rank, d))
        self.gate = nn.Parameter(torch.zeros(k))

    def forward(self, features: Tensor) -> Tensor:
        blocks = [
            RefinementBlock(a, b, c)
            for a, b, c in zip(
                self.write.unbind(), self.read.unbind(), self.gate.unbind(), strict=True
            )
        ]
        return self.stream.forward(features, blocks)

    def fit(
        self,
        gen: Generators,
        probes: Tensor,
        panel: Tensor,
        inputs: Tensor,
        target: Tensor,
    ) -> None:
        with torch.no_grad():
            blocks = rollout_refiner_blocks(
                gen.stream,
                gen.dual,
                gen.prefix.forward(probes),
                chart(panel.reshape(-1, 64)),
            )
            self.write.copy_(torch.stack([b.write for b in blocks]))
            self.read.copy_(torch.stack([b.read for b in blocks]))
            self.gate.copy_(torch.stack([b.alpha for b in blocks]))
        feats = gen.prefix.forward(inputs)
        opt = torch.optim.AdamW(self.parameters(), lr=0.006, fused=feats.is_cuda)
        rng = torch.Generator(device=feats.device).manual_seed(CFG["meta_seed"])
        count = CFG["distill_steps"] * CFG["fit_batch"]
        order = torch.cat(
            [
                torch.randperm(len(feats), generator=rng, device=feats.device)
                for _ in range((count + len(feats) - 1) // len(feats))
            ]
        )
        batches = order[:count].reshape(CFG["distill_steps"], CFG["fit_batch"])
        for idx in batches.unbind():
            opt.zero_grad(set_to_none=True)
            loss = soft_loss(self.forward(feats[idx]), target.reshape(-1, 64)[idx])
            loss.backward()  # type: ignore[no-untyped-call]
            opt.step()
        self.eval().requires_grad_(False)

    @torch.no_grad()
    def predict(self, gen: Generators, x: Tensor) -> Tensor:
        return self.forward(gen.prefix.forward(x)).reshape(-1, 4, 64).softmax(-1)
