"""Shared meta-training, functional evaluation and measurements."""

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import torch
from torch import Tensor, nn
from torch.func import functional_call

from weight_decoding import (
    CoupledOperatorDecoder,
    YonedaBehavioralProbeEncoder,
    coupled_layerwise_vjp_backward,
    uncoupled_layerwise_surrogate_backward,
)

from .protocol import SEED, assignments, scaling_table, write_json

State = dict[str, Tensor]
Batch = tuple[Tensor, ...]
Commit = Callable[[], None]


@dataclass
class Task:
    response: Tensor
    target: Tensor
    inputs: Batch
    labels: Tensor


class Translator(nn.Module):
    def __init__(
        self, template: nn.Module, probes: int, rank: int, head: str | None
    ):
        super().__init__()
        self.encoder = YonedaBehavioralProbeEncoder(probes)
        self.decoder = CoupledOperatorDecoder(template, max_rank=rank, head_name=head)
        # Language-model choices vary per prompt and do not index vocabulary rows.
        self.choice_pool = nn.Linear(4 * 64, 64) if head is None else None

    def codes(self, response: Tensor) -> tuple[Tensor, Tensor]:
        global_code, slots = self.encoder(response)
        if self.choice_pool is not None:
            global_code = global_code + self.choice_pool(slots.flatten())
        return global_code, slots

    def forward(self, response: Tensor) -> State:
        return self.decoder(*self.codes(response))


@torch.no_grad()
def window_references(
    template: nn.Module, probes: Batch, tasks: Sequence[Task], head: str
) -> list[State]:
    """Fit fixed probe readouts so the blank classifier cannot mask hidden updates."""
    features = []
    module = template.get_submodule(head)
    handle = module.register_forward_pre_hook(lambda _, args: features.append(args[0]))
    try:
        template(*probes)
    finally:
        handle.remove()
    x = features[0]
    gram = x @ x.T + torch.eye(len(x), device=x.device, dtype=x.dtype)
    projector = torch.linalg.solve(gram, x)
    return [{head + ".weight": task.target.T @ projector} for task in tasks]


def parameter_blocks(
    names: Sequence[str], head: str | None
) -> tuple[tuple[str, ...], ...]:
    """Partition parameters into <=5 disjoint architectural blocks."""
    buckets: dict[str, list[str]] = {}
    for name in names:
        if head and (name == head or name.startswith(head + ".")):
            key = "head"
        elif name.startswith(("conv1.", "bn1.", "layer1.")):
            key = "block_1"
        elif name.startswith(("layer2.", "layer3.", "layer4.")):
            key = name.split(".", 1)[0]
        elif ".embed_in." in name:
            key = "embed_in"
        elif ".embed_out." in name:
            key = "embed_out"
        elif ".final_layer_norm." in name:
            key = "layers_2"
        elif ".layers." in name:
            idx = int(name.split(".layers.", 1)[1].split(".", 1)[0])
            key = f"layers_{idx // 2}"
        else:
            key = name.split(".", 1)[0]
        buckets.setdefault(key, []).append(name)
    groups = list(buckets.values())
    if len(groups) > 5:
        step = (len(names) + 4) // 5
        groups = [list(names[i : i + step]) for i in range(0, len(names), step)]
    return tuple(tuple(group) for group in groups if group)


def translator_step_backward(
    model: Translator,
    template: nn.Module,
    probes: Batch,
    response: Tensor,
    target: Tensor,
    *,
    coupled: bool = True,
    blocks: Sequence[Sequence[str]] | None = None,
    reference: State | None = None,
    temperature: float = 2.0,
) -> Tensor:
    """Replay tensor graphs into detached code leaves, then backward encoder once."""
    code, slots = model.codes(response)
    z = code.detach().requires_grad_()
    rows = slots.detach().requires_grad_()

    def emit(name: str, z: Tensor = z, rows: Tensor = rows) -> Tensor:
        return model.decoder.emit_param(name, z, rows)

    if coupled:
        loss = coupled_layerwise_vjp_backward(
            template, emit, probes, target, temperature=temperature
        )
    else:
        loss = uncoupled_layerwise_surrogate_backward(
            template, emit, probes, target, blocks=blocks,
            normalize_blocks=True, temperature=temperature, reference=reference,
        )
    if rows.grad is None:
        code.backward(z.grad)
    else:
        torch.autograd.backward([code, slots], [z.grad, rows.grad])
    return loss


def fit(
    template: nn.Module,
    tasks: Sequence[Task],
    probes: Batch,
    rank: int,
    head: str | None,
    *,
    coupled: bool = True,
    epochs: int = 36,
) -> tuple[Translator, dict]:
    torch.manual_seed(SEED)
    model = Translator(template, len(tasks[0].response), rank, head).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0005, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(1, epochs))
    names = list(model.decoder.indices)
    blocks = parameter_blocks(names, head)
    references = (
        window_references(template, probes, tasks, head)
        if head and not coupled else [{} for _ in tasks]
    )
    history = []
    torch.cuda.reset_peak_memory_stats()
    for _ in range(epochs):
        losses = []
        for i in torch.randperm(len(tasks)).tolist():
            task = tasks[i]
            opt.zero_grad(set_to_none=True)
            loss = translator_step_backward(
                model, template, probes, task.response, task.target,
                coupled=coupled, blocks=blocks, reference=references[i],
                temperature=2.0,
            )
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            losses.append(loss)
        average = torch.stack(losses).mean().item()
        if not torch.isfinite(torch.tensor(average)):
            raise ArithmeticError("Nonfinite decoder loss")
        sched.step()
        history.append(average)
    count = sum(w.numel() for w in template.parameters())
    return model.eval(), {
        "parameters": count,
        "decoded": sum(template.get_parameter(k).numel() for k in names),
        "decoder_ratio": sum(w.numel() for w in model.parameters()) / count,
        "peak_mb": torch.cuda.max_memory_allocated() / 1e6,
        "loss_curve": history,
        "rank": rank,
    }


@torch.no_grad()
def predict(template: nn.Module, state: State, inputs: Batch) -> Tensor:
    matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        return torch.cat([
            functional_call(template, state, tuple(x[i : i + 128] for x in inputs))
            for i in range(0, len(inputs[0]), 128)
        ])
    finally:
        torch.backends.cuda.matmul.allow_tf32 = matmul_tf32
        torch.backends.cudnn.allow_tf32 = cudnn_tf32


def accuracy(template: nn.Module, state: State, task: Task) -> float:
    logits = predict(template, state, task.inputs)
    return (logits.argmax(1) == task.labels).double().mean().item()


@torch.no_grad()
def timed_decode(model: Translator, response: Tensor) -> tuple[State, float]:
    torch.cuda.synchronize()
    start = time.perf_counter()
    state = model(response)
    torch.cuda.synchronize()
    return state, (time.perf_counter() - start) * 1000


@torch.no_grad()
def evaluate(
    model: Translator,
    template: nn.Module,
    train: list[Task],
    test: list[Task],
    measurements: dict,
    target: str,
) -> dict:
    matrix = [[] for _ in test]
    times = []
    for source in test:
        state, ms = timed_decode(model, source.response)
        times.append(ms)
        for row, task in zip(matrix, test, strict=True):
            row.append(accuracy(template, state, task))
    result = assignments(matrix)
    constant = model(torch.stack([task.response for task in train]).mean(0))
    scores = [accuracy(template, constant, task) for task in test]
    return {
        "assignment": result,
        "Constant-Mean-ProbeCode": mean(scores),
        "Task-Shuffled-ProbeCode": result["cyclic"],
        "scaling": {
            **measurements,
            "target": target,
            "ms_per_forward": mean(times),
            "accuracy": result["matched"],
            "delta_over_constant": result["matched"] - mean(scores),
        },
    }


def save_state(path: Path, state: dict, commit: Commit) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)
    commit()


def record(path: Path, data: dict, commit: Commit) -> None:
    write_json(path, data)
    commit()


def summarize(root: Path, stamp: str, commit: Commit) -> None:
    """Refresh the joint table in either run order, ignoring stale studies."""
    results = {}
    for part in ("vision", "pythia"):
        path = root / f"{part}_metrics.json"
        if path.exists():
            data = json.loads(path.read_text())
            if data["stamp"] == stamp:
                results[part] = data
    summary = {
        "stamp": stamp,
        **results,
        "complete": len(results) == 2,
        "scaling": scaling_table(results.get("vision"), results.get("pythia")),
    }
    record(root / "yoneda_decode_summary.json", summary, commit)
