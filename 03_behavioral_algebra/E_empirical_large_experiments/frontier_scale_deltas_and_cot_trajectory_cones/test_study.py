from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
SHARED = (
    HERE.parents[2]
    / "04_weight_decoding/E_empirical_large_experiments/fused_gauss_seidel_obs_compiler_ablation_1b_3b"
)


class Tokenizer:
    chat_template = "native"

    def __init__(self) -> None:
        self.calls = 0

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
    ) -> str:
        assert not tokenize and add_generation_prompt
        self.calls += 1
        return "chat " + messages[0]["content"]

    def encode(self, text: str, **kwargs: Any) -> list[int]:
        return list(text.encode())


def test_native_and_raw(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(SHARED))
    from capture import trajectory

    tok = Tokenizer()
    row = {"question": "How many?", "answer": "one\ntwo\nthree\nanswer"}
    raw, _ = trajectory(tok, "Qwen2.5-3B", row)
    assert tok.calls == 0
    for model in ("Qwen2.5-3B-Instruct", "DeepSeek-R1-Distill-Qwen-32B"):
        ids, positions = trajectory(tok, model, row)
        assert bytes(ids) == b"chat " + bytes(raw)
        assert len(set(positions)) == 4 and positions[-1] == len(ids) - 1
    assert tok.calls == 2


def test_boundaries() -> None:
    panel = json.loads((HERE / "splits.json").read_bytes())
    assert len(panel["fit"]["indices"]["train"]) == 64
    for task, ids in panel["open"]["indices"].items():
        assert set(ids).isdisjoint(panel["reserved"]["indices"][task])
    for split in ("fit", "reserved", "selection", "covariance", "calibration"):
        check = panel[split]["screen"]
        assert check["max_sim"] < 0.5 and all(
            v == 0 for k, v in check.items() if k.endswith("_count")
        )
    for model in json.loads((HERE / "models.json").read_bytes()):
        assert len(model["revision"]) == 40 and int(model["revision"], 16)


def test_reloaded_projection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(SHARED))
    from upstream.custody import layout, read, verify_screen

    verify_screen(HERE)
    records = read(HERE / "results/reload.json")["files"]
    assert set(records) == set(layout(HERE))
    for index in (2, 4):
        original = records[f"{index}/base"]
        cone = records[f"{index}/cone"]
        assert original["tokenizer.json"] == cone["tokenizer.json"]
        assert {v for k, v in original.items() if k.endswith(".safetensors")} != {
            v for k, v in cone.items() if k.endswith(".safetensors")
        }
    projections = read(HERE / "results/projection.json")["projections"]
    assert {row["index"] for row in projections if row["norm"] > 0} == {2, 4}
