"""All fixtures use open prompts or invented numbers and temporary directories."""

import itertools
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

import score_frozen as score
from benchmark import prose, require_claim, tasks
from generator import create, generate
from observations import fusion
from teachers import SEEDS
from validation import losses


def test_open_partitions() -> None:
    seen: set[str] = set()
    for name in (
        "train",
        "probe",
        "supervision",
        "polish_fit",
        "calibration",
        "validation",
    ):
        rows = tasks(name)
        for row in rows:
            if row.first:
                assert (
                    len(row.follows) == 2
                    and row.left != row.right
                    and row.branch in (0, 1)
                )
            assert row.answer in (0, 1)
            for t in (row.prompt, row.first, *row.follows):
                if t:
                    assert t not in seen
                    seen.add(t)
    assert len(tasks("validation")) == 576
    assert not set(prose("general_fluency")) & set(prose("validation"))
    assert set(SEEDS) == set("ABC")
    with pytest.raises(PermissionError):
        require_claim()


def test_composition() -> None:
    rows = tasks("probe")
    raw = torch.ones(60, 10, 2)
    first = torch.zeros(20, 10, 2)
    first[:, :, 1] = 1
    second = torch.zeros(20, 2, 10, 2)
    second[:, 1, :, 1] = 4
    result, _ = fusion(raw, raw, first, second, torch.zeros(5, 10), rows)
    assert (result[40:, 1] == 4).all()


def test_cost() -> None:
    a = torch.tensor([[0.0, 1.0], [2.0, 0.0]])
    assert torch.equal(losses(a, a), torch.zeros(2))
    assert (losses(a, a.flip(0)) > 0).all()
    assert score.assignment([[float(i != j) for i in range(5)] for j in range(5)]) == {
        "accuracy": 1.0,
        "p": 1 / 120,
    }
    assert score.assignment([[0.0] * 5] * 5)["accuracy"] is None


def test_generator(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    m: Any = torch.nn.Linear(8, 8)
    m.config = SimpleNamespace(hidden_size=8, num_hidden_layers=1)
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self: self)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)
    net = create(m, 0, False)
    editor = create(m, 0, True)
    assert sum(p.numel() for p in net.parameters()) == sum(
        p.numel() for p in editor.parameters()
    )
    base = {k: torch.zeros_like(v) for k, v in m.named_parameters()}
    z = torch.randn(8, 2)
    w = generate(net, z, base)
    assert set(w) == {"weight", "bias"} and not torch.equal(
        w["weight"], generate(net, -z, base)["weight"]
    )
    assert torch.equal(w["weight"], generate(net, z, base)["weight"])


def synthetic() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for i, b, k in itertools.product(range(3), (8, 24, 48), ("active", "random")):
        rows.append(
            {
                "scale": 135,
                "index": i,
                "budget": b,
                "method": k,
                "theta": 134515008,
                "phi": 10000000 * (i + 1),
                "paired": [0.01 * (i + 1) + (k == "random") * 0.01] * 576,
            }
        )
    row = rows[-2]
    row.update(
        {
            "mean": [0.1] * 576,
            "shuffle": [0.09] * 576,
            "linear": [0] * 576,
            "editor": [0] * 576,
            "super": [1] * 576,
            "teachers": [[0] * 576] * 20,
            "cost": [[0.0] * 5] * 5,
            "ratios": [1.0] * 5,
            "super_ratio": 1.0,
            "curve": {},
        }
    )
    return {
        "grid": rows,
        "binding": score.digest(score.BINDING),
        "human_authorization": "human:synthetic-only",
        "controls": {
            "hashes": list(range(40)),
            "ladder": {
                k: [0.1] * 576
                for k in (
                    "full",
                    "prior_true",
                    "shuffled_true",
                    "pure",
                    "pure_mean",
                    "pure_shuffle",
                )
            },
            "foreign": {
                k: [0.1] * 576
                for k in (
                    "foreign_pure",
                    "mean_pure",
                    "foreign_polished",
                    "mean_polished",
                    "mean_true_polish",
                )
            },
            "rollouts": {
                k: {
                    "generated_tokens": [[1] * 24] * 32,
                    "prose_nll": [2.0] * 8,
                    "distinct_trigrams": [0.5] * 8,
                    "exact": [0] * 24,
                }
                for k in ["full", "prior", "pure"]
                + [s + str(i) for s in "ABCD" for i in range(5)]
            },
        },
        "adjusted": {"penalty": json.loads(score.MANIFEST.read_text())["penalty"]},
    }


def test_synthetic_replay(tmp_path: Path) -> None:
    root = tmp_path / "fixture"
    for path in [
        *score.sources(),
        score.MANIFEST,
        score.BINDING,
        score.ROOT / "SHA256SUMS",
        score.SCORER / "SHA256SUMS_STAGE2",
        *score.SCORER.glob("*.py"),
    ]:
        dest = root / path.relative_to(score.ROOT)
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(path, dest)
    cmd = [sys.executable, "-S", "score_frozen.py"]
    assert (
        subprocess.check_output(cmd, cwd=root, text=True).strip()
        == "Development freeze verified. Stage 2 remains sealed."
    )
    out = score.outputs(synthetic(), json.loads(score.MANIFEST.read_text()))
    for name, s in out.items():
        (root / "results" / name).write_text(s)
    cmd += ["replay", "--verify"]
    assert (
        subprocess.check_output(cmd, cwd=root, text=True).strip()
        == "Held-out replay verified."
    )
    (root / "results/heldout_summary.json").write_text("{}")
    assert (
        subprocess.run(cmd, cwd=root, capture_output=True, check=False).returncode != 0
    )
    (root / "README.md").write_text("tampered")
    assert (
        subprocess.run(cmd[:3], cwd=root, capture_output=True, check=False).returncode
        != 0
    )


def test_authorization() -> None:
    import hashlib

    from stage2_scorer.evaluate_heldout import authorize

    expected = hashlib.sha256(b"fixture").hexdigest()
    authorize("human:synthetic-only", expected, "fixture")
    for ref in (
        "",
        "synthetic",
        "human:ab",
        "human: bad",
        "human:/bad",
        "human:abc\n",
        "human:" + "a" * 129,
    ):
        with pytest.raises(PermissionError):
            authorize(ref, expected, "fixture")
    with pytest.raises(PermissionError):
        authorize("human:synthetic-only", expected, "changed")
