"""Score the four projected checkpoints with the original vLLM prose settings."""

from __future__ import annotations

import json
import math
import sys
from importlib.metadata import version
from pathlib import Path

from metrics import canonical, check, sha
from teacher_inputs import DEST, PROSE, ROOT, TEACHERS, digest


def score(name: str, out: Path) -> None:
    from vllm import LLM, SamplingParams

    check(name in TEACHERS and version("vllm") == "0.10.1.1", "Engine or teacher")
    model = DEST / "teachers" / name
    health = json.loads((model / "health.json").read_bytes())
    check(
        digest(ROOT / "prose.json") == PROSE
        and all(digest(model / key) == value for key, value in health["files"].items()),
        "Checkpoint or panel",
    )
    data = json.loads((ROOT / "prose.json").read_bytes())
    engine = LLM(
        model=str(model),
        trust_remote_code=False,
        dtype="bfloat16",
        max_model_len=1024,
        max_num_seqs=128,
        enforce_eager=True,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=False,
    )
    outputs = engine.generate(
        [row[2] for row in data],
        SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=1),
        use_tqdm=False,
    )
    logs = [
        [
            float(d[p.prompt_token_ids[i]].logprob)
            for i, d in enumerate(p.prompt_logprobs[1:], 1)
        ]
        for p in outputs
    ]
    n = sum(map(len, logs))
    check(len(logs) == 128 and n == 13854, "Passage coverage")
    receipt = dict(
        ids=[row[0] for row in data],
        logprobs=logs,
        tokens=n,
        ppl=math.exp(-math.fsum(map(math.fsum, logs)) / n),
        checkpoint=health["files"]["model.safetensors"],
        prose=PROSE,
        vllm=version("vllm"),
        script=sha(Path(__file__).read_bytes()),
    )
    with out.open("xb") as f:
        f.write(canonical(receipt))
    print(name, n, receipt["ppl"], flush=True)


if __name__ == "__main__":
    score(sys.argv[1], Path(sys.argv[2]))
