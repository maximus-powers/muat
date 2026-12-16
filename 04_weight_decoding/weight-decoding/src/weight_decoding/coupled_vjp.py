"""Functional distillation with one live decoder tensor graph at a time."""

from collections.abc import Callable, Iterable, Sequence

import torch
from torch import Tensor, nn
from torch.func import functional_call
from torch.nn import functional as F

Emitter = Callable[[str], Tensor]
Inputs = Tensor | tuple[Tensor, ...]


def functional_kl(student: Tensor, teacher: Tensor, temperature: float = 1.0) -> Tensor:
    """Mean KL per observation, allowing additional sequence dimensions."""
    if temperature <= 0 or teacher.shape != student.shape:
        raise ValueError("Expected matching logits and positive temperature")
    log_p = F.log_softmax(teacher.detach() / temperature, dim=-1)
    log_q = F.log_softmax(student / temperature, dim=-1)
    terms = F.kl_div(log_q, log_p, log_target=True, reduction="none")
    return terms.sum(-1).mean() * temperature**2


def _parameters(
    module: nn.Module, names: Iterable[str] | None
) -> tuple[dict[str, Tensor], tuple[str, ...]]:
    if any(child.training for child in module.modules()):
        raise ValueError("Use an eval-mode template for deterministic replay")
    base = {name: w.detach() for name, w in module.named_parameters()}
    keys = tuple(base if names is None else names)
    if not keys or len(set(keys)) != len(keys) or not set(keys) <= base.keys():
        raise ValueError("Expected distinct student parameter names")
    return base, keys


def coupled_layerwise_vjp_backward(
    student_template: nn.Module,
    emit_param: Emitter,
    probe_inputs: Inputs,
    teacher_logits: Tensor,
    *,
    names: Iterable[str] | None = None,
    temperature: float = 1.0,
    alpha_reg: float = 0.0,
) -> Tensor:
    """Accumulate the exact decoder gradient and return the detached objective.

    Each emit must reproduce the same value with a fresh graph. The student,
    its activations and the adjoints still require full-network storage. Only
    decoder graph storage scales with the largest emission.
    """
    base, keys = _parameters(student_template, names)
    with torch.no_grad():
        params = {k: emit_param(k).detach().requires_grad_() for k in keys}
    logits = functional_call(student_template, {**base, **params}, probe_inputs)
    loss = functional_kl(logits, teacher_logits, temperature)
    if alpha_reg:
        loss = loss + alpha_reg * sum(
            (p - base[k]).square().mean() for k, p in params.items()
        )
    grads = torch.autograd.grad(loss, list(params.values()))
    value = loss.detach()
    del params, logits, loss
    for name, grad in zip(keys, grads, strict=True):
        weight = emit_param(name)
        torch.autograd.backward(weight, grad_tensors=grad.detach())
        del weight
    return value


def uncoupled_layerwise_surrogate_backward(
    student_template: nn.Module,
    emit_param: Emitter,
    probe_inputs: Inputs,
    teacher_logits: Tensor,
    *,
    names: Iterable[str] | None = None,
    blocks: Sequence[Sequence[str]] | None = None,
    normalize_blocks: bool = False,
    temperature: float = 1.0,
    reference: dict[str, Tensor] | None = None,
) -> Tensor:
    """Sum or average independent parameter-window losses against teacher logits.

    Each window varies one tensor (or one disjoint architectural block when
    blocks is supplied) around a detached reference network. When
    normalize_blocks is True, both the backpropagated objective and returned
    detached value are the per-block mean KL.
    """
    base, keys = _parameters(student_template, names)
    groups = (
        tuple((k,) for k in keys)
        if blocks is None
        else tuple(tuple(group) for group in blocks)
    )
    flat = [k for group in groups for k in group]
    if any(not group for group in groups) or len(flat) != len(set(flat)):
        raise ValueError("Expected non-empty disjoint parameter blocks")
    if set(flat) != set(keys):
        raise ValueError("Blocks must partition the selected parameter names")
    if reference is not None:
        base.update({k: v.detach() for k, v in reference.items()})
    scale = 1.0 / len(groups) if normalize_blocks else 1.0
    total = teacher_logits.new_zeros(())
    for group in groups:
        state = {**base, **{name: emit_param(name) for name in group}}
        output = functional_call(student_template, state, probe_inputs)
        loss = functional_kl(output, teacher_logits, temperature) * scale
        loss.backward()
        total = total + loss.detach()
        del state, output, loss
    return total
