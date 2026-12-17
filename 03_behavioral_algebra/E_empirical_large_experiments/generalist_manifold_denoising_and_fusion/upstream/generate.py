"""Native chat prompts, greedy decoding through EOS and no string stops."""

from __future__ import annotations

import json
import sys
from importlib import import_module
from pathlib import Path

LLM = import_module("vllm").LLM
SamplingParams = import_module("vllm").SamplingParams


def main(checkpoint: str, request: Path) -> None:
    engine = LLM(
        model=checkpoint,
        trust_remote_code=False,
        dtype="bfloat16",
        enforce_eager=True,
        gpu_memory_utilization=0.80,
    )
    outputs = engine.generate(
        json.loads(request.read_bytes()),
        SamplingParams(temperature=0, max_tokens=1536, ignore_eos=False),
    )
    request.with_name("tokens.json").write_text(
        json.dumps([list(row.outputs[0].token_ids) for row in outputs])
    )


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
