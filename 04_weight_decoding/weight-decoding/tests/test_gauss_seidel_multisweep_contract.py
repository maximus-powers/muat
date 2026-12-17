import json
from pathlib import Path

import pytest
import torch
from torch import Tensor

from weight_decoding.gauss_seidel_multisweep_contract import (
    canonical_pre_inverse_damped_polish,
    canonicalize_json_payload_for_replay,
    enforce_zero_edit_identity_guard,
    run_gauss_seidel_s1_sweeps,
    select_best_of_k_on_disjoint_p_select,
    verify_persisted_volume_lock_after_reload,
)
from weight_decoding.wire_equivariant_decoder import Student


@pytest.mark.parametrize("dtype,limit", [(torch.float32, 1e-6), (torch.float64, 1e-14)])
def test_nonzero_polished_orthogonal_twins(dtype: torch.dtype, limit: float) -> None:
    rng = torch.Generator().manual_seed(57)

    def draw(n: int, d: int) -> Tensor:
        return torch.randn(n, d, dtype=dtype, generator=rng) * 0.2

    model = Student(
        "as",
        torch.eye(4, dtype=dtype) + draw(4, 4),
        (draw(4, 4), draw(4, 4)),
        draw(4, 3),
    )
    fit, delta, cov = draw(12, 4), draw(12, 3), draw(8, 4)
    u = torch.linalg.qr(draw(4, 4)).Q
    edited = canonical_pre_inverse_damped_polish(model, fit, delta, cov)
    twin = canonical_pre_inverse_damped_polish(model.rotate(u), fit, delta, cov)
    assert not torch.equal(edited.head, model.head)
    for x, y in zip(edited.rotate(u).parameters(), twin.parameters(), strict=True):
        assert float((x - y).abs().max()) < limit
    h, g = model.stream(fit), model.stream(cov)
    expected = torch.linalg.solve(
        h.T @ h + g.T @ g + 0.001 * torch.eye(4, dtype=dtype), h.T @ delta
    )
    torch.testing.assert_close(edited.head - model.head, expected)
    assert canonical_pre_inverse_damped_polish(model, fit, delta * 0, cov) is model


def test_zero_edit_bypasses_all_solvers_and_verification() -> None:
    base, delta = torch.ones(2), torch.zeros(1)

    def forbidden() -> Tensor:
        raise AssertionError("Solved a zero edit")

    assert enforce_zero_edit_identity_guard(base, delta, forbidden) is base
    assert enforce_zero_edit_identity_guard(base, delta + 1e-13, forbidden) is base
    for n in (1, 4):
        assert (
            run_gauss_seidel_s1_sweeps(
                base,
                delta,
                num_blocks=2,
                predict=lambda _: forbidden(),
                update_block=lambda *_: forbidden(),
                active_block_bytes=lambda *_: 0,
                num_sweeps=n,
            )
            is base
        )
    assert (
        select_best_of_k_on_disjoint_p_select(
            ["fit"], ["select"], base, delta, [forbidden] * 4, lambda *_: 0.0
        )
        is base
    )
    with pytest.raises(ValueError):
        enforce_zero_edit_identity_guard(base, delta + torch.nan, forbidden)


def test_causal_sweeps_recompute_the_full_residual() -> None:
    seen: list[tuple[int, float]] = []

    def update(w: Tensor, i: int, residual: Tensor) -> Tensor:
        seen.append((i, float(residual)))
        out = w.clone()
        out[i] += residual.squeeze() / 2
        return out

    result = run_gauss_seidel_s1_sweeps(
        torch.ones(2),
        torch.ones(1),
        num_blocks=2,
        predict=lambda w: w.sum().reshape(1),
        update_block=update,
        active_block_bytes=lambda *_: 1_999_999_999,
    )
    assert seen == [(i % 2, 0.5**i) for i in range(8)]
    assert float(result.sum()) == 3 - 0.5**8


@pytest.mark.parametrize(
    "peak,cap", [(2_000_000_000, 2_000_000_000), (400, 400), (-1, 400)]
)
def test_reject_peak_before_update(peak: int, cap: int) -> None:
    with pytest.raises(ValueError):
        run_gauss_seidel_s1_sweeps(
            torch.ones(1),
            torch.ones(1),
            num_blocks=1,
            predict=lambda w: w,
            update_block=lambda *_: pytest.fail("over budget"),
            active_block_bytes=lambda *_: peak,
            max_block_vram_bytes=cap,
        )


def test_selection_scores_only_disjoint_prompts() -> None:
    seen: list[tuple[str, ...]] = []

    def score(value: int, ids: tuple[str, ...]) -> float:
        seen.append(ids)
        return -abs(value - 2)

    choices = [lambda: 1, lambda: 2, lambda: 4, lambda: 3]
    delta = torch.ones(1)
    with pytest.raises(ValueError, match="disjoint"):
        select_best_of_k_on_disjoint_p_select(["p"], ["p"], 0, delta, choices, score)
    assert not seen
    assert (
        select_best_of_k_on_disjoint_p_select(["p"], ["q"], 0, delta, choices, score)
        == 2
    )
    assert seen == [("q",)] * 4


def test_reload_before_read_and_strict_owner_binding(tmp_path: Path) -> None:
    path = tmp_path / "lock"
    claim = {"owner": "task", "binding": "digest", "tokens": (1, (2, 3))}
    canonical = (
        json.dumps(claim, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()
    assert canonicalize_json_payload_for_replay(claim) == json.loads(canonical)

    class Volume:
        calls = 0
        data = canonical

        def reload(self) -> None:
            self.calls += 1
            path.write_bytes(self.data)

    vol = Volume()
    verify_persisted_volume_lock_after_reload(vol, path, claim, "digest", "task")
    for binding, owner in [("other", "task"), ("digest", "other")]:
        with pytest.raises(ValueError):
            verify_persisted_volume_lock_after_reload(vol, path, claim, binding, owner)
    for data in [canonical.rstrip(), canonical.replace(b"task", b"other"), b"{}"]:
        vol.data = data
        with pytest.raises(ValueError):
            verify_persisted_volume_lock_after_reload(
                vol, path, claim, "digest", "task"
            )
    assert vol.calls == 6


def test_later_block_changes_next_sweeps_first_residual() -> None:
    seen: list[float] = []

    def update(w: Tensor, i: int, residual: Tensor) -> Tensor:
        seen.append(float(residual))
        out = w.clone()
        out[i] += 0.5
        return out

    run_gauss_seidel_s1_sweeps(
        torch.ones(2),
        torch.ones(1),
        num_blocks=2,
        predict=lambda w: w.prod().reshape(1),
        update_block=update,
        active_block_bytes=lambda *_: 16,
        num_sweeps=2,
    )
    assert seen == [1, 0.5, -0.25, -1]
