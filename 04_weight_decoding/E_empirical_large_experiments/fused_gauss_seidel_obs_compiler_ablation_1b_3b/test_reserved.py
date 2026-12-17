"""Synthetic receipts exercise the full reserved metric path without claims."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from behavioral_algebra.pareto import evaluate_natural_stop_rollouts

from qwen.custody import Row
from qwen.evidence import CAP, STOP_IDS, passage_id, summarize, validate_retention
from qwen.harness import evalplus_scores, paired
from qwen.retention import passage_losses


@pytest.mark.parametrize("k", range(17))
def test_evalplus_sixteenths(k: int) -> None:
    check_fraction(k, 16)


@pytest.mark.parametrize("n", [1, 3, 7, 23, 80, 101])
def test_evalplus_other_sizes(n: int) -> None:
    for k in range(n + 1):
        check_fraction(k, n)


def check_fraction(k: int, n: int) -> None:
    tasks = {i: f"Mbpp/{i}" for i in range(n)}
    results = {
        t: [
            {
                "base_status": "pass" if i < k or i % 2 else "fail",
                "plus_status": "pass" if i < k or not i % 2 else "fail",
            }
        ]
        for i, t in tasks.items()
    }
    printed = float(f"{k / n:.3f}")
    score, items = evalplus_scores(tasks, results, printed)
    assert score == k / n
    assert sum(paired(list(tasks), items, score).values()) == k
    with pytest.raises(ValueError, match="display"):
        evalplus_scores(tasks, results, printed + 0.001)


def synthetic(ids: list[int], prose: list[str]) -> Row:
    rows = [
        {"prompt_id": i, "token_ids": [1, 2, 3, 4, 1, 2, 3, 4, STOP_IDS[j % 2]]}
        for j, i in enumerate(ids)
    ]
    rows[-1]["token_ids"] = list(range(CAP))
    passages = [
        {
            "sha256": passage_id(s),
            "token_count": j + 2,
            "nll_sum": float(j + 1),
            "ppl": math.exp((j + 1) / (j + 2)),
        }
        for j, s in enumerate(prose)
    ]
    return dict(
        stop_ids=STOP_IDS.copy(),
        rollouts=rows,
        passages=passages,
        **summarize(rows, passages),
    )


def test_reconstruction() -> None:
    ids = list(range(64))
    prose = ["one", "two"]
    row = synthetic(ids, prose)
    validate_retention(row, ids, prose)
    metrics = evaluate_natural_stop_rollouts(
        [
            [STOP_IDS[0] if t in STOP_IDS else t for t in r["token_ids"]]
            for r in row["rollouts"]
        ],
        eos_token_id=STOP_IDS[0],
    )
    assert row["eos_count"] == 63
    assert row["repetition_rate"] == metrics.repetition_rate
    assert row["eos_rate"] == metrics.eos_rate
    assert row["ppl"] == math.exp(3 / 5)


@pytest.mark.parametrize(
    "field",
    [
        "stop_ids",
        "rollouts",
        "passages",
        "eos_count",
        "eos_rate",
        "repetition_rate",
        "ppl",
        "token_ids",
        "nll_sum",
        "token_count",
        "passage_ppl",
        "prompt_id",
        "early_eos",
    ],
)
def test_reject_tampering(field: str) -> None:
    ids = list(range(64))
    prose = ["one", "two"]
    row = synthetic(ids, prose)
    if field in {"stop_ids", "rollouts", "passages"}:
        row[field].pop()
    elif field in {"nll_sum", "token_count", "passage_ppl"}:
        row["passages"][0][field.removeprefix("passage_")] += 1
    elif field == "token_ids":
        row["rollouts"][0]["token_ids"].pop()
    elif field == "early_eos":
        row["rollouts"][0]["token_ids"][2] = STOP_IDS[1]
    elif field == "prompt_id":
        row["rollouts"][0]["prompt_id"] += 1
    else:
        row[field] += 1
    with pytest.raises(ValueError):
        validate_retention(row, ids, prose)


def test_passage_shift_and_left_padding() -> None:
    class Batch(dict[str, torch.Tensor]):
        input_ids = torch.tensor([[0, 0, 2, 1], [3, 1, 2, 3]])
        attention_mask = torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]])

        def to(self, device: str) -> Batch:
            return self

    class Model:
        device = "cpu"

        def __call__(self, **kwargs: Any) -> SimpleNamespace:
            logits = torch.zeros(2, 4, 4)
            logits[0, 2, 1] = math.log(3)
            return SimpleNamespace(logits=logits)

    rows = passage_losses(Model(), lambda *a, **kw: Batch(), ["short", "long"])
    assert [r["token_count"] for r in rows] == [1, 3]
    assert rows[0]["nll_sum"] == pytest.approx(math.log(2))
    assert rows[1]["ppl"] == pytest.approx(4)


def test_worker_preserves_actual_stop_and_discards_padding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pathlib import Path

    from qwen import retention

    class Batch(dict[str, torch.Tensor]):
        input_ids = torch.zeros((8, 2), dtype=torch.long)

        def to(self, device: str) -> Batch:
            assert device == "cuda"
            return self

    class Model:
        generation_config = SimpleNamespace(eos_token_id=STOP_IDS[::-1])

        def cuda(self) -> None:
            pass

        def generate(self, **kwargs: Any) -> torch.Tensor:
            assert kwargs["max_new_tokens"] == CAP and kwargs["do_sample"] is False
            return torch.tensor([[8, 9, 4, STOP_IDS[i % 2], 0, 0] for i in range(8)])

    class Tokenizer:
        chat_template = "native"
        pad_token_id = 0

        def __call__(self, *args: Any, **kwargs: Any) -> Batch:
            return Batch()

    monkeypatch.setattr(retention, "load", lambda path: (Model(), Tokenizer()))
    monkeypatch.setattr(retention, "format_probe_for_tokenizer", lambda tok, text: text)
    ids = list(range(64))
    prose = ["sample"]
    monkeypatch.setattr(
        retention, "passage_losses", lambda *args: synthetic(ids, prose)["passages"]
    )
    result = retention.retention(
        Path("test"), list(map(str, ids)), reserved=(ids, prose)
    )
    validate_retention(result, ids, prose)
    assert result["eos_count"] == 64 and result["repetition_rate"] == 0.0
    assert all(
        r["token_ids"] == [4, STOP_IDS[i % 2]] for i, r in enumerate(result["rollouts"])
    )
