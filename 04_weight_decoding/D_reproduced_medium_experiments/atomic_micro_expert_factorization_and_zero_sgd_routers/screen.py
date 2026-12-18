"""One input-only Min-K screen per immutable donor, with no benchmark answers."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from behavioral_algebra.vertex_champion_and_mink_gate import mink_canary_quarantine_gate
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM

from loader import load_tokenizer

ROOT = Path("/cache/stage1")


def load(index: int) -> tuple[Any, Any]:
    model = json.loads((ROOT / "sources.json").read_text())["models"][index]
    path = ROOT / "sources" / model["sha"]
    if not (path / "ready").exists():
        snapshot_download(
            model["id"],
            revision=model["sha"],
            local_dir=path,
            allow_patterns=["model*.safetensors", "*.json", "*.txt", "*.jinja"],
            max_workers=4,
        )
        (path / "ready").write_text(model["sha"])
    tokenizer = load_tokenizer(path, trust_remote_code=False, padding_side="right")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    net: Any = AutoModelForCausalLM.from_pretrained(
        path,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        device_map="cuda",
        use_safetensors=True,
    )
    net.eval()
    return net, tokenizer


@torch.inference_mode()
def run(index: int) -> None:
    model = json.loads((ROOT / "sources.json").read_text())["models"][index]
    canaries = json.loads((ROOT / "data/canaries.json").read_text())
    net, tok = load(index)
    decisions = {}
    for suite, rows in canaries.items():
        tokens: list[list[float]] = [[], []]
        for start in range(0, len(rows), 2):
            texts = [t for item in rows[start : start + 2] for t in item[1:]]
            batch = tok(
                texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to("cuda")
            logits = net(**batch, use_cache=False).logits[:, :-1]
            ids = batch.input_ids[:, 1:]
            logp = -torch.nn.functional.cross_entropy(
                logits.float().transpose(1, 2), ids, reduction="none"
            )
            for i, row in enumerate(logp):
                tokens[i % 2].extend(row[batch.attention_mask[i, 1:].bool()].tolist())
            del logits
        decision = mink_canary_quarantine_gate(
            tokens[0], tokens[1], k_frac=0.2, threshold=2.0
        )
        decisions[suite] = dict(**asdict(decision), lengths=list(map(len, tokens)))
    result = dict(model=model, screen=decisions, claims=0)
    path = ROOT / "eligibility" / f"{index}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result))
    print(model["id"], max(x["gap"] for x in decisions.values()))


if __name__ == "__main__":
    run(int(sys.argv[1]))
