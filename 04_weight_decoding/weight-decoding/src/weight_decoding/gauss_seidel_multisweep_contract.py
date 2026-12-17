"""Canonical readout editing, causal block updates and replay preconditions."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Hashable, Mapping, Sequence
from pathlib import Path
from typing import Protocol, TypeVar

import torch
from torch import Tensor

from .decoder_bakeoff_contract import verify_vram_budget
from .wire_equivariant_decoder import Student, polish

State = TypeVar("State")
Prompt = TypeVar("Prompt", bound=Hashable)


def enforce_zero_edit_identity_guard(
    w_base: State,
    delta_z: Tensor,
    solver_fn: Callable[[], State],
    eps_zero: float = 1e-12,
) -> State:
    """Wrap the entire schedule, including proposal generation and selection."""
    if (
        not 0 <= eps_zero < math.inf
        or not delta_z.numel()
        or not torch.isfinite(delta_z).all()
    ):
        raise ValueError("Expected a finite edit and nonnegative tolerance")
    if float(delta_z.abs().max()) <= eps_zero:
        return w_base
    return solver_fn()


def canonical_pre_inverse_damped_polish(
    w_base: Student,
    fit: Tensor,
    delta_z: Tensor,
    covariance: Tensor,
    damping: float = 1e-3,
) -> Student:
    """Polish the readout in the positive-diagonal QR section of the embedding.

    The covariance panel contains guard inputs. Accumulate both Gram terms in
    double precision. Only the edited head needs inverse transport.
    """

    def solve() -> Student:
        if not 0 < damping < math.inf or not len(covariance):
            raise ValueError("Expected positive damping and covariance probes")
        if w_base.embed.ndim != 2 or w_base.embed.size(0) != w_base.embed.size(1):
            raise ValueError("Expected a square gauge anchor")
        model = Student(
            w_base.graph,
            w_base.embed.double(),
            tuple(w.double() for w in w_base.blocks),
            w_base.head.double(),
        )
        chart, inverse = model.section()
        baseline = chart(fit.double())
        if delta_z.shape != baseline.shape:
            raise ValueError("Edit shape differs from fit outputs")
        edited = polish(
            chart,
            fit.double(),
            baseline + delta_z.double(),
            covariance.double(),
            damping,
        )
        restored = (inverse.T @ edited.head).to(w_base.head)
        if not torch.isfinite(restored).all():
            raise ValueError("Nonfinite readout")
        return Student(w_base.graph, w_base.embed, w_base.blocks, restored)

    return enforce_zero_edit_identity_guard(w_base, delta_z, solve)


def run_gauss_seidel_s1_sweeps(
    w_base: State,
    delta_z: Tensor,
    *,
    num_blocks: int,
    predict: Callable[[State], Tensor],
    update_block: Callable[[State, int, Tensor], State],
    active_block_bytes: Callable[[State, int], int],
    num_sweeps: int = 4,
    max_block_vram_bytes: int = 2_000_000_000,
) -> State:
    """Backfit to a fixed target using fresh full-network predictions per block.

    Supply a conservative peak estimate including workspace before each step.
    Updates return the whole new state. On CUDA also check the incremental
    allocator peak relative to the resident model, on the edit's device.
    """
    if (
        type(num_sweeps) is not int
        or num_sweeps < 1
        or type(num_blocks) is not int
        or num_blocks < 1
        or type(max_block_vram_bytes) is not int
        or not 0 < max_block_vram_bytes <= 2_000_000_000
    ):
        raise ValueError("Invalid sweep count, depth or block budget")

    def check_peak(peak: int) -> None:
        verify_vram_budget(peak)
        if peak >= max_block_vram_bytes:
            raise ValueError("Active block exceeds configured budget")

    def forward(state: State) -> Tensor:
        output = predict(state)
        if output.shape != delta_z.shape or not torch.isfinite(output).all():
            raise ValueError("Invalid network output")
        return output

    def solve() -> State:
        state = w_base
        prediction = forward(state)
        target = prediction + delta_z
        for _ in range(num_sweeps):
            for index in range(num_blocks):
                check_peak(active_block_bytes(state, index))
                device = delta_z.device
                if delta_z.is_cuda:
                    torch.cuda.reset_peak_memory_stats(device)
                    resident = torch.cuda.memory_allocated(device)
                state = update_block(state, index, target - prediction)
                prediction = forward(state)
                if delta_z.is_cuda:
                    check_peak(torch.cuda.max_memory_allocated(device) - resident)
        return state

    return enforce_zero_edit_identity_guard(w_base, delta_z, solve)


def select_best_of_k_on_disjoint_p_select(
    P_fit_ids: Sequence[Prompt],
    P_select_ids: Sequence[Prompt],
    w_base: State,
    delta_z: Tensor,
    rollouts: Sequence[Callable[[], State]],
    score: Callable[[State, tuple[Prompt, ...]], float],
) -> State:
    """Maximize a fixed selection score. Ties retain the first rollout."""
    selection = tuple(P_select_ids)
    if (
        not P_fit_ids
        or not selection
        or not rollouts
        or not set(P_fit_ids).isdisjoint(selection)
    ):
        raise ValueError(
            "Require rollouts and nonempty disjoint fit and selection panels"
        )

    def solve() -> State:
        winner, best = w_base, -math.inf
        for rollout in rollouts:
            candidate = rollout()
            value = score(candidate, selection)
            if not math.isfinite(value):
                raise ValueError("Nonfinite selection score")
            if value > best:
                winner, best = candidate, value
        return winner

    return enforce_zero_edit_identity_guard(w_base, delta_z, solve)


def canonicalize_json_payload_for_replay(payload: object) -> object:
    """Normalize tuples recursively before comparisons with persisted JSON."""
    return json.loads(json.dumps(payload, allow_nan=False))


class Reloadable(Protocol):
    def reload(self) -> None: ...


def verify_persisted_volume_lock_after_reload(
    vol: Reloadable,
    lock_path: Path,
    expected_claim: Mapping[str, object],
    expected_binding: str,
    expected_owner: str,
) -> None:
    """Check the authoritative claim and canonical lock before building prompts.

    The writer uses sorted compact JSON with a single trailing newline.
    """
    vol.reload()
    actual = lock_path.read_bytes()
    claim = canonicalize_json_payload_for_replay(dict(expected_claim))
    if (
        not isinstance(claim, dict)
        or not expected_binding
        or not expected_owner
        or claim.get("binding") != expected_binding
        or claim.get("owner") != expected_owner
    ):
        raise ValueError("Claim binding or owner mismatch")
    canonical = json.dumps(
        claim, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    if actual != (canonical + "\n").encode() or json.loads(actual) != claim:
        raise ValueError("Persisted lock differs from the claim")
