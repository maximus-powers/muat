"""Controls. Each solver takes panel observations and returns a standalone receiver."""

import time
from collections.abc import Callable
from dataclasses import dataclass

import torch
from behavioral_refinement import (
    AnytimeResidualStream,
    ClosedLoopRidgeResidualRefiner,
    DualStateWeightRefiner,
    RefinementBlock,
    RefinerConfig,
    RidgeRefinerConfig,
    active_parameter_count,
    allocated_parameter_count,
)
from query_pool_decoupling.models import Pair, prefix_loss
from torch import Tensor, nn

from .data import CFG, Record, moment
from .rpg_arms import kl
from .teachers import Bank, logits, receiver


@dataclass
class Result:
    prediction: Tensor
    ms: float
    flops: int
    size: int
    budget: int = 1
    zeros: int = 0
    gradient_flops: int = 0


def now() -> float:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def evaluate(
    stream: AnytimeResidualStream, x: Tensor, blocks: tuple[RefinementBlock, ...]
) -> Tensor:
    h = stream.initial_state(x)
    for block in blocks:
        h = stream.forward_step_from_state(h, block)
    return stream.predict(h)


def optimize(
    module: nn.Module, steps: int, lr: float, loss_fn: Callable[[int, Tensor], Tensor]
) -> Record:
    opt = torch.optim.AdamW(module.parameters(), lr=lr)
    torch.manual_seed(CFG["generator"])
    start = now()
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(step % 128, torch.randint(4096, (128,)))
        torch.autograd.backward(loss)
        torch.nn.utils.clip_grad_norm_(
            module.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
    module.eval().requires_grad_(False)
    return {
        "seconds": now() - start,
        "steps": steps,
        "examples": steps,
        "fit_draws": steps * 128,
        "final_loss": float(loss.detach()),
        "allocated": allocated_parameter_count(module),
    }


class Controls:
    def __init__(self) -> None:
        self.fixed = Pair().eval().requires_grad_(False)
        self.trained = Pair()
        self.stream = AnytimeResidualStream(64, 64, 10)
        with torch.no_grad():
            self.stream.encoder.weight.copy_(torch.eye(64))
            self.stream.encoder.bias.zero_()
            self.stream.head.weight.zero_()
            self.stream.head.weight[:, -10:] = torch.eye(10)
            self.stream.head.bias.zero_()
        self.stream.requires_grad_(False)
        config = RidgeRefinerConfig(64, 10, depth=16, monotone_gate=True)
        self.ridge = ClosedLoopRidgeResidualRefiner(config)
        self.dual = DualStateWeightRefiner(
            RefinerConfig(2560, 64, 10, depth=16, use_anchor_context=True)
        )
        self.corrected = ClosedLoopRidgeResidualRefiner(config, self.dual)

    def fit(self, p: Tensor, y: Tensor, x: Tensor, t: Tensor) -> Record:
        z = moment(p, y)
        decoder = self.trained.parallel

        def parallel(i: int, idx: Tensor) -> Tensor:
            return prefix_loss(
                self.trained.control, x[idx], t[i, idx], decoder.forward(z[i])
            )

        def correction(i: int, idx: Tensor) -> Tensor:
            blocks = self.corrected.rollout(
                self.stream, p, y[i].softmax(-1), depth=4, logit_space=True
            )
            return prefix_loss(self.stream, x[idx], t[i, idx], blocks)

        # Keep the C2 input and output maps fixed in both summary controls.
        self.trained.control.requires_grad_(False)
        a = optimize(decoder, CFG["parallel_steps"], 0.0001, parallel)
        a.update(active=active_parameter_count(decoder), depth=8)
        b = optimize(self.dual, CFG["dual_steps"], 0.0001, correction)
        b.update(
            active=active_parameter_count(self.dual) - self.dual.config.hidden_dim - 1,
            depth=4,
        )
        return {"one_shot_parallel_z": a, "closed_loop_ridge_plus_dual": b}

    @torch.no_grad()
    def summary(self, z: Tensor, x: Tensor) -> dict[str, Result]:
        result = {}
        for name, pair in (
            ("one_shot_parallel_z", self.trained),
            ("untrained_covariance_z", self.fixed),
        ):
            start = now()
            blocks = [pair.parallel.forward(row) for row in z]
            ms = 1000 * (now() - start) / len(z)
            pred = torch.stack([evaluate(pair.control, x, b) for b in blocks])
            result[name] = Result(
                pred[None],
                ms,
                2
                * (2 * 640 * 128 + 8 * (129 * 128 + 64 * 128 + 512 * 128 + 128 * 1281)),
                4810 + 1281 * 8,
                8,
            )
        return result

    @torch.no_grad()
    def loops(self, p: Tensor, y: Tensor, x: Tensor) -> dict[str, Result]:
        result = {}
        for name, solver in (
            ("closed_loop_ridge_refiner", self.ridge),
            ("closed_loop_ridge_plus_dual", self.corrected),
        ):
            predictions: dict[int, list[Tensor]] = {k: [] for k in CFG["depths"]}
            elapsed = {k: 0.0 for k in predictions}
            zeros = {k: 0 for k in predictions}
            for target in y:
                start = time.perf_counter()
                h = self.stream.initial_state(p)
                prob = target.softmax(-1)
                state = None
                blocks = []
                count = 0
                seconds = 0.0
                for j in range(16):
                    block = solver.emit_block(
                        self.stream, h, prob, state, j, logit_space=True
                    )
                    blocks.append(block)
                    after = self.stream.forward_step_from_state(h, block)
                    if (
                        kl(self.stream.predict(after), target)
                        > kl(self.stream.predict(h), target) + 2e-6
                    ):
                        raise ValueError("Probe gate regression")
                    h = after
                    if solver.learned_correction is not None:
                        if state is None:
                            state = self.dual.initial_weight_state(h)
                        state = self.dual.advance_weight_state(state, block)
                    count += int(block.alpha == 0)
                    k = j + 1
                    if k in predictions:
                        seconds += time.perf_counter() - start
                        elapsed[k] += seconds
                        zeros[k] += count
                        predictions[k].append(evaluate(self.stream, x, tuple(blocks)))
                        start = time.perf_counter()
            for k, rows in predictions.items():
                # Dense products, two factorizations and SVD estimate per step.
                cost = 2 * 256 * 64 * 64 + k * (
                    2 * 256 * (40 * 64 * 10 + 2 * 64 * 64 + 4 * 64 * 10) + 20 * 64**3
                )
                if solver.learned_correction is not None:
                    cost += k * 2 * (active_parameter_count(self.dual) + 255 * 64 * 64)
                result[f"{name}/{k}"] = Result(
                    torch.stack(rows)[None],
                    elapsed[k] * 1000 / len(y),
                    cost,
                    4810 + k * 1281,
                    k,
                    zeros[k],
                )
        return result


def panel_solvers(p: Tensor, y: Tensor, x: Tensor) -> dict[str, Result]:
    start = now()
    w = torch.linalg.solve(p.T @ p + 2.56 * torch.eye(64, device=p.device), p.T @ y)
    ms = 1000 * (now() - start) / len(y)
    result = {
        "one_step_ridge_panel": Result(
            (x @ w)[None], ms, 2 * 256 * 64 * 74 + 2 * 64**3 // 3 + 2 * 64**2 * 10, 640
        )
    }
    start = now()
    torch.manual_seed(CFG["generator"])
    bank: Bank = {
        k: nn.Parameter(v.to(p).repeat(len(y), *([1] * v.ndim)))
        for k, v in receiver().state_dict().items()
    }
    opt = torch.optim.AdamW(list(bank.values()), lr=0.01)
    seconds = 0.0
    for step in range(1, 129):
        opt.zero_grad(set_to_none=True)
        torch.autograd.backward(kl(logits(bank, p), y))
        opt.step()
        if step in CFG["sgd_steps"]:
            seconds += now() - start
            forward = 2 * 256 * (64**2 + 64 * 10)
            backward = forward + 2 * 256 * 64 * 10
            with torch.no_grad():
                result[f"probe_sgd_steps/{step}"] = Result(
                    logits(bank, x)[None],
                    1000 * seconds / len(y),
                    step * (forward + backward),
                    4810,
                    step,
                    gradient_flops=step * backward,
                )
            start = now()
    return result
