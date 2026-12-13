"""Fixed, task-independent continuation probes and closed-loop refresh decisions."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

Probe = tuple[str, tuple[str, ...]]
State = dict[str, Any]


def _probes() -> tuple[Probe, ...]:
    """Sixteen probes per family. The canonical answer comes first."""
    bank = []
    for i in range(16):
        a, b = 113 + i, 37 + 2 * i
        value = a - b if i % 2 else a + b
        op = "-" if i % 2 else "+"
        bank.append((f"{a} {op} {b} =", tuple(
            f" {value + offset}." for offset in (0, 1, -2, 5)
        )))
        bank.append((f">>> vals = [{a}, {b}]\n>>> sum(vals)\n", tuple(
            f"{x}\n" for x in (a + b, a, b, a + b + 1)
        )))
        bank.append((
            f"p{i} implies q{i}. q{i} implies r{i}. Given p{i}, deduce",
            (f" r{i}.", f" s{i}.", f" t{i}.", f" u{i}."),
        ))
        noun, verb = ("glims", "seem") if i % 2 else ("glim", "seems")
        other = "seems" if i % 2 else "seem"
        adjective = (
            "tired", "ready", "quiet", "nimble", "eager", "calm", "slow", "shy",
            "bold", "kind", "tall", "small", "happy", "sad", "brave", "wise",
        )[i]
        determiner = "Those" if i % 2 else "That"
        bank.append((
            f"{determiner} {adjective} {noun}",
            (f" {verb} sleepy.", f" {other} sleepy.",
             " seeming sleepy.", " to seem sleepy."),
        ))
    return tuple(bank)


class YonedaBehavioralSensor:
    """Measure all 256 full continuations with causal teacher forcing."""

    probes = _probes()

    def __init__(self, model: Any, tokenizer: Any):
        self.model = model
        self.tokenizer = tokenizer

    def measure(self) -> State:
        """Return CPU tensors suitable for weights-only checkpoint loading."""
        import torch

        if self.model.training:
            raise ValueError("Sensor requires evaluation mode")
        device = next(self.model.parameters()).device
        scores, hidden = [], []
        with torch.inference_mode():
            for prompt, choices in self.probes:
                prefix = self.tokenizer.encode(prompt, add_special_tokens=False)
                suffixes = []
                for choice in choices:
                    full = self.tokenizer.encode(
                        prompt + choice, add_special_tokens=False
                    )
                    if full[:len(prefix)] != prefix or len(full) <= len(prefix):
                        raise ValueError("Unstable continuation boundary")
                    suffixes.append(full[len(prefix):])
                rows = [torch.tensor(prefix + target) for target in suffixes]
                ids = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True).to(device)
                # Right padding occurs only after the final scored causal position.
                result = self.model(ids, output_hidden_states=True, use_cache=False)
                start = len(prefix) - 1
                hidden.append(result.hidden_states[-1][0, start].double().cpu())
                logits = result.logits[:, start:-1].float()
                losses = torch.nn.functional.cross_entropy(
                    logits.transpose(1, 2), ids[:, start + 1:], reduction="none"
                ).double().cpu()
                scores.append(torch.stack([
                    losses[j, :len(target)].sum() / len(choices[j].encode("utf-8"))
                    for j, target in enumerate(suffixes)
                ]))
                del result
        return health(torch.stack(hidden), torch.stack(scores))


def health(hidden: torch.Tensor, byte_nll: torch.Tensor) -> State:
    """Center features before forming HXXᵀH and normalize for linear CKA."""
    import torch

    x = hidden.double() - hidden.double().mean(dim=0)
    gram = x @ x.T
    gram = gram / gram.norm().clamp_min(1e-15)
    spectrum = torch.linalg.eigvalsh(gram).clamp_min(0)
    p = spectrum / spectrum.sum().clamp_min(1e-15)
    rank = torch.exp(-(p * p.clamp_min(1e-15).log()).sum()).item()
    margins = byte_nll[:, 1:].amin(dim=1) - byte_nll[:, 0]
    return dict(gram=gram, byte_nll=byte_nll, effective_rank=rank, margins=margins)


def behavioral_drift(reference_state: State, live_state: State) -> dict[str, float]:
    """Distance between normalized kernels and byte-level loss profiles."""
    cka = (reference_state["gram"] - live_state["gram"]).norm().item()
    diff = reference_state["byte_nll"] - live_state["byte_nll"]
    rms = diff.square().mean().sqrt().item()
    delta = live_state["effective_rank"] - reference_state["effective_rank"]
    return dict(
        cka_frobenius_drift=cka, byte_nll_rms_drift=rms,
        effective_rank_delta=float(delta), composite_drift=cka + 0.5 * rms,
    )


class AdaptiveRefreshPolicy:
    """Compare each pre-edit observation to the last projector build."""

    def __init__(self, drift_threshold: float, min_batches_between_refresh: int = 1):
        if not math.isfinite(drift_threshold) or drift_threshold < 0:
            raise ValueError("Expected a finite nonnegative threshold")
        if min_batches_between_refresh < 1:
            raise ValueError("Expected a positive refresh interval")
        self.drift_threshold = drift_threshold
        self.interval = min_batches_between_refresh
        self.reference: State | None = None
        self.last_build = 1
        self.refresh_count = 0
        self.composite_drift = 0.0

    def should_refresh(self, batch: int, live_state: State) -> bool:
        """Batch one seeds the reference for the existing clean projector."""
        if batch == 1:
            self.reference = live_state
            self.last_build = 1
            self.refresh_count = 0
            self.composite_drift = 0.0
            return False
        if self.reference is None or batch <= self.last_build:
            raise ValueError("Missing or out-of-order projector reference")
        self.composite_drift = behavioral_drift(
            self.reference, live_state
        )["composite_drift"]
        if not math.isfinite(self.composite_drift):
            raise ValueError("Nonfinite sensor drift")
        if (batch - self.last_build >= self.interval
                and self.composite_drift > self.drift_threshold):
            self.reference = live_state
            self.last_build = batch
            self.refresh_count += 1
            return True
        return False
