from pathlib import Path

import pytest
import torch
from torch import Tensor
from torch.nn import functional as F

from gauge_pinning import heads, neurons, pin, residual
from network import HEADS, forward, initial


def twin(ref: Tensor) -> Tensor:
    w = ref.clone()
    d = w.size(-1)
    residual(w, torch.linalg.qr(torch.randn(d, d, dtype=w.dtype)).Q)
    for block in w[512 // d + 1 :].split(13):
        rot = torch.linalg.qr(
            torch.randn(HEADS, d // HEADS, d // HEADS, dtype=w.dtype)
        ).Q
        heads(block, torch.randperm(HEADS), rot)
        neurons(block, torch.randperm(3 * d), torch.rand(3 * d, dtype=w.dtype) + 0.6)
    return w


@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-12), (torch.float32, 1e-5)])
def test_recovery(dtype: torch.dtype, tol: float) -> None:
    torch.manual_seed(49)
    ref = initial([19], "cpu", 32)[0].to(dtype)
    probes = torch.randint(256, (12, 24))
    test = torch.randint(256, (1, 8, 24))

    def logits(w: Tensor) -> Tensor:
        return forward(w[None], test)

    target = logits(ref)
    clones = torch.stack([twin(ref) for _ in range(5)])
    restored = []
    errors: list[float] = []
    ratios: list[float] = []
    for w in clones:
        r = pin(w.double(), ref.double(), probes).to(dtype)
        assert (logits(w) - target).abs().max() <= tol
        err = (logits(r) - logits(w)).abs().max().item()
        assert err <= tol
        errors.append(err)
        ratios.append(((r - ref).norm() / (w - ref).norm()).item())
        assert (r - ref).norm() < 0.1 * (w - ref).norm()
        restored.append(r)
    aligned = torch.stack(restored).mean(0)
    assert (logits(aligned) - target).abs().max() <= tol
    kl = (
        F.kl_div(
            logits(clones.mean(0)).log_softmax(-1), target.softmax(-1), reduction="none"
        )
        .sum(-1)
        .mean()
    )
    print(
        dtype,
        "max_logit_error",
        max(errors),
        "max_distance_ratio",
        max(ratios),
        "unaligned_KL",
        kl.item(),
    )
    assert kl > 0.25


def test_gate_rescaling_is_not_a_symmetry() -> None:
    x = torch.tensor(1.0)
    assert not torch.allclose(F.silu(2 * x) * (2 * x) / 2, F.silu(x) * x)


def test_partitions() -> None:
    from corpus import bank, panel, question, training
    from probes import design, panels
    from study import load_open

    x, y, z = panels("cpu")
    all_rows = torch.cat([x, y, z, design(5, "cpu")])
    assert len(torch.unique(all_rows, dim=0)) == len(all_rows)
    assert len(set(map(bytes, bank(5, 32, 96, "cpu").tolist()))) == 32
    prompts, answers = panel(5, "cpu")
    for j, row in enumerate(prompts):
        p, a = question(j // 16, j % 16, 5)
        assert bytes(row.tolist()).rstrip() == p.encode()
        assert bytes(answers[j].tolist()).rstrip(b" ") == a.encode()
        assert len(a.rstrip()) >= 2
    tasks, mask, prose = training("cpu")
    assert tasks.shape == (8, 160, 97) and prose.size(1) == 97
    assert torch.allclose(mask.sum(-1), torch.ones((8, 160)))
    with pytest.raises(ValueError):
        load_open(544, 545)


def test_optimum_and_law() -> None:
    from itertools import permutations

    from inference import fixed_tail, hungarian, power

    cost = [[4, 1, 3], [2, 0, 5], [3, 2, 2]]
    assert hungarian(cost) == [1, 0, 2]
    assert (
        fixed_tail(4, 2)
        == sum(
            sum(i == v for i, v in enumerate(p)) >= 2 for p in permutations(range(4))
        )
        / 24
    )
    law = power([1.0, 0.5, 0.25], 0.2)
    assert law["alpha"] == 0.5 and float(law["crossover"]) == pytest.approx(400.0)
    assert power([1.0, 2.0, 3.0], 0.5)["crossover"] is None
    with pytest.raises(ValueError):
        power([1.0, 0.5, 0.25, 0.1], 0.2)


def test_polish_veto() -> None:
    from compiler import polish
    from probes import Oracle, kl

    torch.manual_seed(6)
    w = initial([2], "cpu")
    x = torch.randint(256, (1, 3, 16))
    v = torch.randint(256, (1, 3, 16))
    target = Oracle(initial([3], "cpu"))
    adjusted = polish(w, x, target(x), v, target(v))
    assert torch.equal(w[:, :3], adjusted[:, :3])
    assert (kl(forward(adjusted, v), target(v)) <= kl(forward(w, v), target(v))).all()
    for j in range(5, 57, 13):
        assert torch.equal(w[:, j : j + 10], adjusted[:, j : j + 10])
        base = w[:, j + 10 : j + 13]
        assert (base - adjusted[:, j + 10 : j + 13]).norm() <= 0.04001 * base.norm()


def test_refuse_unapproved() -> None:
    from stage2_scorer.evaluate_heldout import authorize, scratch
    from teachers import train

    with pytest.raises(PermissionError):
        train([544])

    with pytest.raises(PermissionError):
        authorize("", "")
    with pytest.raises(ValueError):
        scratch("../")


def test_synthetic_replay(tmp_path: "Path") -> None:
    import json
    import os
    import shutil
    import subprocess
    import sys

    from score_frozen import BINDING, MANIFEST, ROOT, SECOND, sources

    assert MANIFEST.is_file()
    for p in [
        *sources(),
        MANIFEST,
        ROOT / "SHA256SUMS",
        BINDING,
        SECOND,
        *SECOND.parent.glob("*.py"),
    ]:
        dest = tmp_path / p.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(p, dest)
    entry = {
        "nll": [0.5] * 64,
        "solve": [3] * 64,
        "repeat": [5] * 64,
        "collapse": [0] * 64,
    }
    cost = [[0.4 if i == j else 0.7 for j in range(64)] for i in range(64)]
    fake = {
        k: {**entry, "cost": cost}
        for k in json.loads(
            (tmp_path / "results/validation_paired_vectors.json").read_text()
        )
    }
    (tmp_path / "results/heldout_paired_vectors.json").write_text(json.dumps(fake))
    assert not (tmp_path / ".git").exists()
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            "from score_frozen import verify,replay; replay(verify(),write=True)",
        ],
        cwd=tmp_path,
        env=env,
        check=True,
    )
    cmd = [sys.executable, "-S", "score_frozen.py", "replay", "--verify"]
    subprocess.run(cmd, cwd=tmp_path, env=env, check=True)
    (tmp_path / "results/heldout_summary.json").write_text("{}")
    assert (
        subprocess.run(
            cmd, cwd=tmp_path, env=env, capture_output=True, check=False
        ).returncode
        != 0
    )


def test_logdet_and_fingerprint() -> None:
    from probes import Oracle, logdet, tokens

    rows = torch.randint(256, (12, 16), generator=torch.Generator().manual_seed(5))
    chosen = logdet(rows, 5)
    features = F.one_hot(rows, 256).double().flatten(1) / 4
    indices: list[int] = []
    for entry in chosen:
        j = int((rows == entry).all(1).nonzero().item())

        def gain(k: int) -> float:
            x = features[indices + [k]]
            return float(torch.linalg.slogdet(torch.eye(len(x)) + x @ x.T).logabsdet)

        assert gain(j) == pytest.approx(
            max(gain(k) for k in range(len(rows)) if k not in indices)
        )
        indices.append(j)
    w = initial([1], "cpu", 32)
    values = tokens(Oracle(w)(chosen[None]))
    other = tokens(Oracle(twin(w[0])[None])(chosen[None]))
    torch.testing.assert_close(values, other, atol=1e-5, rtol=1e-5)


def test_row_preferences_and_exact_tail() -> None:
    from math import factorial

    from inference import fixed_tail, identification

    cost = [[0 if i == j else 10 for i in range(16)] for j in range(16)]
    cost[0][1] = -1
    report = identification(cost)
    assert report["hits"] == 16 and report["row_preferences"][0] == [1]
    assert report["p"] == 1 / factorial(16)
    assert report["within_domain_p"] == 1 / 256
    assert fixed_tail(8, 0) == 1


def test_independent_seed_preservation() -> None:
    w, ref = initial([22, 41], "cpu").double()
    rng = torch.Generator().manual_seed(62)
    probes = torch.randint(256, (10, 32), generator=rng)
    x = torch.randint(256, (1, 4, 56), generator=rng)
    result = pin(w, ref, probes)
    assert not torch.equal(result, w)
    torch.testing.assert_close(
        forward(w[None], x), forward(result[None], x), atol=1e-12, rtol=0.0
    )


def test_paired_resampling() -> None:
    from inference import UNIT, bounds

    values = [(i - 13) * UNIT for i in range(32)]
    result = bounds([values, [-x for x in values], [UNIT] * 32])
    assert result[0]["upper"] == -result[1]["lower"]
    assert result[0]["mean"] == 2.5
    assert result[2] == {"mean": 1.0, "upper": 1.0, "lower": 1.0}
