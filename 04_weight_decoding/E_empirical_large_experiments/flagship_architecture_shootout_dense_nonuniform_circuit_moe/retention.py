"""Common greedy calibration and token-weighted teacher-forced perplexity."""

from __future__ import annotations

import json
import math
import sys
from typing import Any
from uuid import uuid4

from behavioral_algebra.pareto import repetition

from banks import read, sha
from language import checkpoint
from weights import ROOT


def measurements(model: str, rows: list[list[Any]]) -> dict[str, Any]:
    from vllm import LLM, SamplingParams

    engine = LLM(
        model=model,
        trust_remote_code=False,
        dtype="bfloat16",
        max_model_len=1024,
        max_num_seqs=32,
        **(
            {"enable_chunked_prefill": True, "max_num_batched_tokens": 32}
            if model.endswith("-C1024x256")
            else {}
        ),
        enforce_eager=True,
        gpu_memory_utilization=0.94,
        enable_prefix_caching=False,
    )
    tokenizer = engine.get_tokenizer()
    questions = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": row[2]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for row in rows
    ]
    stopped = []
    repeat = []
    tokens = []
    for result in engine.generate(
        questions,
        SamplingParams(
            temperature=0,
            max_tokens=512,
            repetition_penalty=1.05,
            stop_token_ids=[151645, 151643],
        ),
        use_tqdm=False,
    ):
        response = result.outputs[0]
        text = list(response.token_ids)
        stopped.append(int(response.finish_reason == "stop"))
        if text and text[-1] in (151645, 151643):
            text.pop()
        repeat.append(repetition(text))
        tokens.append(text)
    nll = []
    params = SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=1)
    for result in engine.generate([row[3] for row in rows], params, use_tqdm=False):
        for i, probs in enumerate(result.prompt_logprobs[1:], start=1):
            nll.append(-probs[result.prompt_token_ids[i]].logprob)
    if len(stopped) != len(rows) or not nll:
        raise ValueError("Incomplete retention panel")
    return {
        "perplexity": math.exp(math.fsum(nll) / len(nll)),
        "nll_count": len(nll),
        "eos": stopped,
        "repetition": repeat,
        "continuations_sha256": sha(json.dumps(tokens)),
    }


def run(arm: str) -> None:
    rows = read("G_cal.json")
    if (
        len(rows) != 128
        or sha(json.dumps(rows)) != read("screen.json")["bank_sha256"]["G_cal"]
    ):
        raise ValueError("Wrong bank")
    result = measurements(str(checkpoint(arm)), rows)
    path = ROOT / "open" / arm / "retention" / uuid4().hex
    path.mkdir(parents=True)
    (path / "receipt.json").write_text(
        json.dumps({"arm": arm, "retention": result}, allow_nan=False)
    )
    print(
        arm,
        result["perplexity"],
        sum(result["eos"]),
        math.fsum(result["repetition"]) / len(rows),
    )


if __name__ == "__main__":
    run(sys.argv[1])
