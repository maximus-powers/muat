"""Calculate Min-K% before constructing any donor response or edit."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import torch
from behavioral_fingerprinting.decontamination import canary_gap, min_k_percent_prob
from transformers import AutoModelForCausalLM, AutoTokenizer

from banks import TARGETS, read
from weights import ROOT, digest


def load(key: str) -> tuple[Any, Any]:
    path = ROOT / "weights" / key
    inventory = read(f"weights-{key}.json")
    if {n: h for n, h in inventory.items() if n.endswith(".safetensors")} != read(
        "models.json"
    )[key]["weights"]:
        raise ValueError("Wrong shard inventory")
    for n, h in inventory.items():
        if digest(path / n) != h:
            raise ValueError("Changed model file")
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=False)  # type: ignore[no-untyped-call]
    model = AutoModelForCausalLM.from_pretrained(
        path,
        trust_remote_code=False,  # type: ignore[no-untyped-call]
        dtype=torch.bfloat16,
        device_map={"": "cuda"},
        attn_implementation="sdpa",
    ).eval()
    return model, tok


def prompt_ids(tok: Any, prompt: str) -> list[int]:
    if tok.chat_template:
        return list(
            tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True,
                add_generation_prompt=True,
            )
        )
    return list(tok.encode(prompt + "\n"))


def gap_row(traces: dict[str, list[list[float]]]) -> dict[str, float]:
    if traces.keys() != TARGETS.keys():
        raise ValueError("Missing donor evidence")
    return {
        task: canary_gap(min_k_percent_prob(a), min_k_percent_prob(b))
        for task, (a, b) in traces.items()
    }


def admitted(gaps: dict[str, float]) -> bool:
    if gaps.keys() != TARGETS.keys() or not all(
        math.isfinite(x) for x in gaps.values()
    ):
        raise ValueError("Missing or nonfinite donor screen")
    return all(v < 2.0 for v in gaps.values())


@torch.inference_mode()
def measure(key: str) -> None:
    if (Path("/cache") / "claims").exists():
        raise RuntimeError("Screening requires empty custody")
    model, tok = load(key)
    prefix = prompt_ids(tok, "Repeat the supplied passage.")
    traces: dict[str, list[list[float]]] = {}
    for task, pair in read("canaries.json").items():
        traces[task] = []
        for question in pair:
            ids = torch.tensor(
                [prefix + tok.encode(question, add_special_tokens=False)], device="cuda"
            )
            states = model.model(ids, use_cache=False).last_hidden_state[
                0, len(prefix) - 1 : -1
            ]
            truth = ids[0, len(prefix) :]
            values = torch.cat(
                [
                    -torch.nn.functional.cross_entropy(
                        model.lm_head(h).float(), y, reduction="none"
                    )
                    for h, y in zip(states.split(128), truth.split(128), strict=True)  # type: ignore[no-untyped-call]
                ]
            )
            traces[task].append(values.tolist())
    gaps = gap_row(traces)
    (ROOT / f"traces-{key}.json").write_text(json.dumps(traces, allow_nan=False))
    print(key, admitted(gaps), gaps)


if __name__ == "__main__":
    measure(sys.argv[1])
