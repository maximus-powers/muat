"""Tesla T4 (SM75) FP16-safe Muon + AdamW hybrid optimizer for BasisBank hypernetworks.

Master parameters remain strictly in torch.float32; Newton-Schulz spectral
orthogonalization uses torch.float16 Tensor Cores (never bfloat16 on SM75).
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch
from torch.optim import Optimizer


@torch.no_grad()
def zeropower_via_newtonschulz5_fp16(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step quintic Newton-Schulz orthogonalization in float16 (T4 SM75 safe)."""
    assert g.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    transposed = g.size(0) > g.size(1)
    x = g.T if transposed else g
    # Normalize in float32 first to prevent FP16 underflow/overflow
    norm = torch.linalg.norm(x.to(torch.float32)) + 1e-7
    x = (x.to(torch.float32) / norm).to(torch.float16)
    for _ in range(steps):
        aat = x @ x.T
        b_mat = b * aat + c * (aat @ aat)
        x = a * x + b_mat @ x
    out = x.T if transposed else x
    return out.to(torch.float32)


class HybridMuonAdamW(Optimizer):
    """Applies Muon to 2D spectral basis templates and decoupled AdamW to lexical/controller params."""

    def __init__(
        self,
        muon_params: Iterable[torch.nn.Parameter],
        lexical_params: Iterable[torch.nn.Parameter],
        ctrl_params: Iterable[torch.nn.Parameter],
        muon_lr: float = 0.015,
        lexical_lr: float = 4e-3,
        ctrl_lr: float = 1.5e-3,
        weight_decay: float = 0.01,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
    ) -> None:
        param_groups = [
            {
                "params": list(muon_params),
                "kind": "muon",
                "lr": muon_lr,
                "initial_lr": muon_lr,
                "momentum": 0.92,
                "weight_decay": weight_decay,
            },
            {
                "params": list(lexical_params),
                "kind": "adamw",
                "lr": lexical_lr,
                "initial_lr": lexical_lr,
                "betas": betas,
                "eps": eps,
                "weight_decay": weight_decay * 0.1,
            },
            {
                "params": list(ctrl_params),
                "kind": "adamw",
                "lr": ctrl_lr,
                "initial_lr": ctrl_lr,
                "betas": betas,
                "eps": eps,
                "weight_decay": 0.0,
            },
        ]
        super().__init__(param_groups, {})

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            if group["kind"] == "muon":
                mom = float(group["momentum"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.to(torch.float32)
                    if not torch.isfinite(g).all():
                        continue
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
                    buf: torch.Tensor = state["momentum_buffer"]
                    buf.mul_(mom).add_(g)
                    nesterov_g = g.add(buf, alpha=mom)
                    ortho = zeropower_via_newtonschulz5_fp16(nesterov_g, steps=5)
                    aspect = math.sqrt(max(1.0, float(p.size(0)) / float(p.size(1))))
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(ortho, alpha=-lr * aspect * 0.2)
            else:
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.to(torch.float32)
                    if not torch.isfinite(g).all():
                        continue
                    state = self.state[p]
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                    state["step"] += 1
                    t = state["step"]
                    exp_avg: torch.Tensor = state["exp_avg"]
                    exp_avg_sq: torch.Tensor = state["exp_avg_sq"]
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    bc1 = 1.0 - beta1**t
                    bc2 = 1.0 - beta2**t
                    step_size = lr / bc1
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                    p.addcdiv_(exp_avg, denom, value=-step_size)
        return loss


def set_cosine_lr_multiplier(
    optimizer: Optimizer,
    step: int,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.12,
) -> float:
    if step < warmup_steps:
        mult = float(step + 1) / float(max(1, warmup_steps))
    else:
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        prog = min(1.0, max(0.0, prog))
        mult = min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog))
    for group in optimizer.param_groups:
        base_lr = float(group.setdefault("initial_lr", group["lr"]))
        group["lr"] = base_lr * mult
    return mult


def build_basisbank_optimizer(
    hypernet: torch.nn.Module,
    use_muon: bool = True,
    muon_lr: float = 0.02,
    lexical_lr: float = 4.5e-3,
    ctrl_lr: float = 1.8e-3,
    weight_decay: float = 0.01,
) -> Optimizer:
    muon_params: list[torch.nn.Parameter] = []
    lexical_params: list[torch.nn.Parameter] = []
    ctrl_params: list[torch.nn.Parameter] = []

    for name, param in hypernet.named_parameters():
        if not param.requires_grad:
            continue
        if "u_vocab" in name:
            lexical_params.append(param)
        elif (
            use_muon
            and param.ndim == 2
            and any(k in name for k in ("u_bank", "v_bank", "v_in", "v_out"))
        ):
            muon_params.append(param)
        else:
            ctrl_params.append(param)

    return HybridMuonAdamW(
        muon_params=muon_params,
        lexical_params=lexical_params,
        ctrl_params=ctrl_params,
        muon_lr=muon_lr,
        lexical_lr=lexical_lr,
        ctrl_lr=ctrl_lr,
        weight_decay=weight_decay,
    )
