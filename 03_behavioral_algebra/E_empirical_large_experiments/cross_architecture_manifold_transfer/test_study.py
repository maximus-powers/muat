"""Open data and generated numeric fixtures only."""

import json
import re
from pathlib import Path
from typing import Any

import pytest
import torch
from behavioral_algebra.fusion import TrajectoryDenoiser

import capture
from inference import effects, quantile, summarize
from panel import Item, audit, generate
from revisions import NAMES
from score_frozen import verify
from stage2_scorer.evaluate_heldout import authorize
from study import intrinsic, predict, temperatures


def test_revisions() -> None:
    records = json.loads(Path("models.json").read_bytes())
    assert list(records) == list(NAMES)
    assert all(re.fullmatch("[a-f0-9]{40}", v["revision"]) for v in records.values())
    assert [v["type"] for v in records.values()] == [
        "llama",
        "gpt_neox",
        "qwen2",
        "mamba",
        "mamba",
    ]


def test_open_only() -> None:
    for i in (-1, 3, 4):
        with pytest.raises(ValueError, match="open transformers"):
            capture.open_job(i, 0)


class ByteTokenizer:
    def encode(self, s: str, **kw: Any) -> list[int]:
        return list(s.encode())

    def decode(self, ids: list[int], **kw: Any) -> str:
        return bytes(ids).decode()


def test_bytes() -> None:
    span = capture.span(ByteTokenizer(), "prefix:", " café")
    assert span.length == 6 and span.start == 7

    class Broken(ByteTokenizer):
        def decode(self, ids: list[int], **kw: Any) -> str:
            return "bad"

    with pytest.raises(ValueError, match="UTF-8"):
        capture.span(Broken(), "prefix:", " café")


def test_duplicate_and_unbalanced() -> None:
    rows = [Item(1, 1, str(i), (" red", " tan", " sky", " ash"), i) for i in range(4)]
    audit({"fit": rows})
    with pytest.raises(ValueError, match="duplicate"):
        audit({"fit": rows, "probe": rows})
    with pytest.raises(ValueError, match="unbalanced"):
        audit({"fit": rows[:2]})


def test_open_panel() -> None:
    from sources import STATE

    if not (STATE / "books").exists():
        pytest.skip("requires open volume texts")
    parts = {"probe": generate(range(2, 4), 8), "validation": generate(range(6, 8), 12)}
    audit(parts)
    assert list(map(len, parts.values())) == [96, 144]


def test_intrinsic_and_temperature() -> None:
    p = torch.randn(
        7, 6, 3, 4, generator=torch.Generator().manual_seed(9), dtype=torch.double
    )
    y = torch.arange(7) % 4
    a = intrinsic(p, y)
    torch.testing.assert_close(a[:, :2], intrinsic(p[:, :, :2], y), atol=1e-14, rtol=0)
    changed = p.clone()
    changed[:, :, 2] = float("nan")
    assert torch.equal(a[:, :2], intrinsic(changed, y)[:, :2])
    assert (a[:, 0, -1] == 0).all()
    expected = torch.stack(
        [p[i, :, 0, y[i]] - p[i, :, 1, y[i]] for i in range(7)]
    ).mean(0)
    torch.testing.assert_close(a[:, 1, -1], expected)
    expanded = torch.nn.functional.one_hot(y, 4).double()[:, None, :].expand(-1, 6, -1)
    assert (temperatures(expanded, y) == 0.25).all()
    assert (temperatures(-expanded, y) == 8).all()
    with pytest.raises(ValueError, match="future"):
        predict(TrajectoryDenoiser(29, 4), p, y, p)


def test_resample_reselects() -> None:
    def row(mid: float, temp: float, donors: list[int]) -> dict[str, Any]:
        return {
            "mid": mid,
            "temperature": temp,
            "secant": 5.0,
            "forecast": 1.0,
            "single": 1.0,
            "reconstruction": 0.5,
            "correct": 6,
            "specialists": donors,
        }

    a, b = row(0.0, 4.0, [12, 0]), row(4.0, 0.0, [0, 12])
    assert effects([a, b]) == [1.0, 0.5, 0.0]
    assert effects([a, a]) == effects([b, b]) == [-1.0, 0.5, -0.5]
    assert quantile([0.0, 1.0, 2.0], 0.25) == 0.5
    with pytest.raises(ValueError, match="incomplete"):
        summarize([a, b], confirm=True)


def test_authorization() -> None:
    digest = "a" * 64
    authorize(digest, "human:abc", digest)
    for value in (
        "human:a",
        "human:ab",
        "human:/abc",
        "human:abc\n",
        "human:" + "a" * 129,
        "",
    ):
        with pytest.raises(PermissionError):
            authorize(digest, value, digest)
    with pytest.raises(ValueError):
        authorize("b" * 64, "human:abc", digest)


def test_freeze() -> None:
    verify()
