from itertools import combinations
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from algebra import allocation, coordinates, perturb
from panel import SOURCES, pairs, project, prose, windows


@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-13), (torch.bfloat16, 1e-5)])
def test_split(dtype: torch.dtype, tol: float) -> None:
    torch.manual_seed(1729)
    x = torch.randn(17, 12, dtype=dtype)
    gate, up, down = [torch.randn(5, 12, dtype=dtype) / 4 for _ in range(3)]
    delta = perturb(down.double())
    torch.testing.assert_close(delta.norm(dim=1), 0.02 * down.double().norm(dim=1))
    assert (delta * down).sum(1).abs().max() < 1e-14
    g, u = [w.repeat(2, 1).requires_grad_() for w in (gate, up)]
    h1, h2 = (F.silu(x @ g.T) * (x @ u.T)).chunk(2, 1)
    ref = h1 @ down
    one = torch.ones(5, dtype=dtype)
    a, b = coordinates(h1, h2, one, one * 0)
    y = a @ down + b @ delta.to(dtype)
    assert (y - ref).abs().max() <= tol
    if dtype == torch.float64:
        direct = h1 @ (down / 2 + delta) + h2 @ (down / 2 - delta)
        assert (direct - ref).abs().max() < tol
        for actual, base in zip(
            torch.autograd.grad(y.sum(), (g, u), retain_graph=True),
            torch.autograd.grad(ref.sum(), (g, u), retain_graph=True),
            strict=True,
        ):
            first, second = actual.chunk(2)
            assert (
                min(
                    first.norm(dim=1).min(),
                    second.norm(dim=1).min(),
                    (first - second).norm(dim=1).min(),
                )
                > 0
            )
            torch.testing.assert_close(first - base[:5] / 2, -(second - base[:5] / 2))
    a, b = coordinates(h1, h2, one * 0, one)
    for grad in torch.autograd.grad(
        (a @ down + b @ torch.zeros_like(down)).sum(), (g, u)
    ):
        assert grad[5:].count_nonzero() == 0


def test_disjoint() -> None:
    for a, b in combinations([s for texts in SOURCES.values() for s in texts], 2):
        assert a != b and not windows(a) & windows(b)
    for render in (prose, pairs):
        with pytest.raises(PermissionError):
            render("heldout")
    groups = [
        {q.question for q in pairs(key)} for key in ("probe", "fit", "validation")
    ]
    assert all(not a & b for a, b in combinations(groups, 2))
    assert len(groups[-1]) == 288
    for q in pairs("validation"):
        assert len(set(q.finals)) == len(set(q.choices)) == 4
        assert all(len(str(x)) == 3 for x in q.finals + q.choices)


def test_budget() -> None:
    for name in [
        "Superposition-Net2Wider",
        "LowestLoad-Net2Wider",
        "Uniform-Net2Wider",
        "ColdZero-Widening",
    ]:
        assert sum(allocation(list(range(24)), name)) == 1536
    assert 0.349 < project(lambda x: 1 + 0.02 * x) <= 0.35


def test_reserved_lexicon() -> None:
    from panel import FRAGMENTS

    # Bound shared runs across arbitrary fragment junctions without rendering.
    sources = [
        set(text.lower().split()) for texts in SOURCES.values() for text in texts
    ]
    for i, parts in enumerate(FRAGMENTS):
        other = {
            word for fragment in FRAGMENTS[1 - i] for word in fragment.lower().split()
        }
        for vocab in [*sources, other]:
            for part in parts:
                words = part.lower().split()
                assert len(words) <= 4 and set(words) - vocab
    # At most three common words on either side of a junction.


def test_git_free_replay(tmp_path: Path) -> None:
    import shutil
    import subprocess
    import sys

    from analysis_plan import ARMS
    from score_frozen import (
        BINDING,
        KEY,
        SUMS,
        all_files,
        authorization,
        exported,
        identity,
        replay,
    )
    from storage import HERE, digest

    for p in [*all_files(), SUMS]:
        dest = tmp_path / p.relative_to(HERE)
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(p, dest)
    record = {
        "key": KEY,
        "human": "human:trust-region:synthetic",
        "task": "ta-" + "A" * 26,
        "call": "fc-" + "B" * 26,
        "input": "in-" + "C" * 26 + ":321-0",
        "binding": digest(BINDING),
    }
    with pytest.raises(ValueError):
        identity(record | {"input": "in-a:123-0"})
    with pytest.raises(ValueError):
        authorization("")
    fake = {
        arm: {
            "families": [
                {"first": [1, 0] * 5, "second": [0, 1] * 5, "solve": 0}
                for _ in range(48)
            ],
            "general": 2.0,
            "technical": 3.0,
            "repeated": [0.0] * 54,
            "distinct": [1.0] * 54,
        }
        for arm in ARMS
    }
    folder = tmp_path / "results"
    for name, body in exported(fake, record).items():
        (folder / name).write_text(body)
    result = subprocess.check_output(
        [sys.executable, "-S", "score_frozen.py", "replay", "--verify"],
        cwd=tmp_path,
        text=True,
    )
    print(result.strip())
    assert result.strip() == "Held-out replay verified."
    (folder / "heldout_summary.json").write_text("{}")
    with pytest.raises(ValueError):
        replay(folder)


def test_metric_rules() -> None:
    from measure import distinct, solve

    assert distinct([1, 2, 3, 4] * 64, 4) == 4 / 253
    assert solve("Answer: 123.", 123) == 1
    assert solve("Answer: 123.4", 123) == 0
    assert solve("Answer: 1234", 123) == 0
    assert solve("Maybe 123", 123) == 0


def test_freeze() -> None:
    from analysis_plan import ARMS
    from score_frozen import RESULTS, read, verify

    manifest = verify()
    training = read(RESULTS / "training.json")
    assert manifest["selected"] in ARMS[2:]
    for name, item in training["ledger"].items():
        assert item["widths"] == allocation(training["order"], name)
    assert not list(RESULTS.glob("heldout_*"))
