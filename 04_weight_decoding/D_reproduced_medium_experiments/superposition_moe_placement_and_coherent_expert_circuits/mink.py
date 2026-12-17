"""Blinded donor diagnostics. No benchmark completions or score labels."""

import json
import sys
from typing import Any

import torch
from behavioral_algebra.vertex_champion_and_mink_gate import mink_canary_quarantine_gate
from transformers import AutoModelForCausalLM, AutoTokenizer

from assets import CACHE, DONORS, SUITES, checkpoint
from pools import digest, encode, twin


@torch.inference_mode()
def logprobs(model: Any, tokenizer: Any, prompt: str) -> list[float]:
    ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to("cuda")
    values = model(ids, use_cache=False).logits[0, :-1].float()
    return list(values.log_softmax(-1).gather(1, ids[0, 1:, None]).flatten().tolist())


def run(donor: str) -> None:
    if donor not in DONORS or (CACHE / "claims").exists():
        raise PermissionError("Screen before claims only")
    pairs = json.loads((CACHE / "canaries.json").read_bytes())
    if set(pairs) != set(SUITES):
        raise ValueError("Incomplete canary register")
    path = checkpoint(donor)
    model = (
        AutoModelForCausalLM.from_pretrained(
            path, trust_remote_code=False, dtype=torch.bfloat16
        )
        .to("cuda")
        .eval()
    )
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
    audit: dict[str, Any] = {}
    for suite, (original, other) in pairs.items():
        if twin(suite, original) != (original, other):
            raise ValueError("Canary drift")
        a, b = (logprobs(model, tokenizer, x) for x in (original, other))
        decision = mink_canary_quarantine_gate(a, b)
        audit[suite] = {
            "gap": decision.gap,
            "eligible": not decision.quarantine,
            "original": a,
            "twin": b,
            "pair_sha256": digest(encode([original, other])),
        }
    print(donor, {k: round(v["gap"], 4) for k, v in audit.items()})
    result = {"donor": donor, "revision": path.name, "claims": 0, "suites": audit}
    (CACHE / f"mink-{donor}.json").write_bytes(encode(result))


if __name__ == "__main__":
    run(sys.argv[1])
