from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from algebra import SPECIALISTS, TASKS, analogy, distribution, kl
from benchmark import (
    ANCHORS,
    DOMAINS,
    development,
    length_only_baseline,
    partition,
    strip,
)
from fit_receivers import prepare
from models import SEALED, STATE, load
from seal import check_seal, check_splits, integrity, sha, verify
from stage2_scorer.evaluate_heldout import bootstrap, claim
from subspace_decoder import PPL_LIMIT, gate, project, truncate


def test_partition_and_execution() -> None:
    parts = partition()
    assert [len(p) for p in parts.values()] == [64, 96, 192, 96, 192]
    assert len({pair for group in parts.values() for pair in group}) == 640
    assert all(
        sum(d == domain for d, _ in rows) == len(rows) // 4
        for rows in parts.values()
        for domain in DOMAINS
    )
    assert len(set(ANCHORS)) == 64
    dev = development()
    assert "heldout" not in check_splits(dev)["prompt_sha256"]
    for s, items in dev.items():
        if s == "fit":
            continue
        assert length_only_baseline(items) == 0.25
        for item in items:
            assert [j for j, c in enumerate(item.query.choices) if item.verify(c)] == [
                item.a_star
            ]
    assert all(
        not hasattr(x, "a_star") and not hasattr(x, "verify") for x in strip(dev["fit"])
    )


def test_corruption_invariance() -> None:
    torch.set_num_threads(2)
    dev = development()
    changed = {**dev, "fit": [replace(item, a_star=-1) for item in dev["fit"]]}
    assert strip(dev["fit"]) == strip(changed["fit"])
    first = prepare(dev)[2]["fit"]
    second = prepare(changed)[2]["fit"]
    generator = torch.Generator().manual_seed(80)
    jac = torch.randn(32, 4096, generator=generator)
    for name in ("super", "code", "math_only", "combined", "large"):
        assert torch.equal(first[name], second[name])
        before = project(jac, first[name][:8].float().log(), torch.eye(64))
        after = project(jac, second[name][:8].float().log(), torch.eye(64))
        torch.testing.assert_close(before, after, rtol=0, atol=0)


def test_basis_and_budget() -> None:
    for receiver in ("small", "compact", "high"):
        state = load_file(str(STATE / f"{receiver}_basis.safetensors"))
        for j in range(3):
            for side in ("source", "dest"):
                q = state[f"{side}{j}"]
                torch.testing.assert_close(q.T @ q, torch.eye(64), atol=2e-5, rtol=2e-5)
            assert float(torch.linalg.eigvalsh(state[f"penalty{j}"]).min()) > 0
        for path in STATE.glob(f"{receiver}_*_*.safetensors"):
            fitted = load_file(str(path))
            for k in (1, 2, 4, 8):
                ranks = torch.linalg.matrix_rank(fitted[f"core{k}"], rtol=1e-4)
                assert int(ranks.sum()) <= 4 * k


def test_synthetic_preflight(tmp_path: Path) -> None:
    path = tmp_path / "cross_family_llm_synthesis.lock"
    torch.manual_seed(18)
    subject = torch.nn.Linear(6, 4)
    q = subject(torch.randn(32, 6)).detach().double().softmax(-1)
    with claim(path, "synthetic"):
        with pytest.raises(FileExistsError), claim(path, "retry"):
            pytest.fail("Duplicate claim")
        result = bootstrap(kl(q, torch.full_like(q, 0.25)) - kl(q, q))
        assert result["family_adjusted"][0] > 0
        assert bootstrap(torch.zeros(32))["paired_95"] == [0.0, 0.0]
    with pytest.raises(FileExistsError), claim(path, "retry"):
        pytest.fail("Completed claim was reused")
    failed = tmp_path / "failure.lock"
    with pytest.raises(RuntimeError), claim(failed, "synthetic"):
        raise RuntimeError("Simulated interruption")
    assert failed.exists()
    pin = sha(path)
    path.write_text("corrupt")
    with pytest.raises(ValueError, match="Digest mismatch"):
        integrity({path.name: pin}, tmp_path)


def test_planted_rank_and_monotonicity() -> None:
    x = torch.randn(64, 4) @ torch.randn(4, 64)
    torch.testing.assert_close(truncate(x, 4), x, atol=2e-5, rtol=2e-5)
    assert gate(lambda step: step**2) == 0
    assert gate(lambda step: (step - 0.12) ** 2) == 0.12
    assert gate(lambda step: -step if step <= 0.25 else None) == 0.25
    assert gate(lambda step: 0.0) == 0.0
    with pytest.raises(ValueError, match="anchor budget"):
        gate(lambda step: None)


def test_backbone_and_challengers_do_not_use_validation_identity() -> None:
    dev = development()
    cfg, raw, targets = prepare(dev)
    q = {k: distribution(data["val"], 1) for k, data in raw.items()}
    changed = {
        **dev,
        "val": [
            replace(item, a_star=int(answer))
            for item, answer in zip(dev["val"], q["tiny"].argmax(1), strict=True)
        ],
    }
    other = prepare(changed)[0]
    assert cfg["best"] == other["best"] == "coder"
    assert torch.equal(targets["val"]["best_single_specialist"], q["coder"])
    for i, d in enumerate(DOMAINS):
        row = cfg["routes"][d]
        assert row["candidate"] == other["routes"][d]["candidate"]
        assert row["pooled_nll"] == other["routes"][d]["pooled_nll"]
        selected = row["selected"]
        if selected != cfg["best"]:
            assert cfg["gates"][selected][d]["passed"]
            assert row["gain"] > row["threshold"] >= 0
        assert torch.equal(targets["val"]["super"].chunk(4)[i], q[selected].chunk(4)[i])
    soft = torch.stack([q[k] for k in SPECIALISTS])
    w = torch.tensor(cfg["weights"], dtype=torch.double).repeat_interleave(24, 1)
    torch.testing.assert_close(
        targets["val"]["soft_routed_mixture"], (soft * w[:, :, None]).sum(0)
    )
    for key, anchor in (("combined", "compact"), ("combined_same_scale_base", "base")):
        expected = analogy(q, TASKS["combined"], cfg["beta"][key], anchor=anchor)
        torch.testing.assert_close(targets["val"][key], expected)


def test_all_saved_prefixes_respect_anchor_limit() -> None:
    import math

    for receiver in ("small", "compact", "high"):
        base = float(load_file(STATE / f"{receiver}.safetensors")["anchor"])
        for path in STATE.glob(f"{receiver}_*_*.safetensors"):
            data = load_file(path)
            assert all(
                math.exp(float(data[f"anchor{k}"]) - base) <= PPL_LIMIT
                for k in (1, 2, 4, 8)
            )


def test_no_sealed_checkpoint_access() -> None:
    check_seal()
    for name in SEALED:
        with pytest.raises(PermissionError):
            load(name)


def test_frozen_receipt() -> None:
    cfg = verify()
    assert cfg["stage"] == 1 and cfg["heldout_access"] is False
    assert set(cfg["contrasts"]) == {"A", "B", "C"}
    assert all(len(pin) == 40 for _, pin in cfg["models"].values())
    assert "heldout" not in cfg["splits"]["prompt_sha256"]
