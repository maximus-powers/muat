"""Additional stock diagnostic, kept separate from the first 24 open cases."""

import json
import random
import sys
from pathlib import Path

from transformers import AutoTokenizer

from assets import CACHE, RECEIVERS, checkpoint
from pools import CANARY, digest, encode


def draw() -> None:
    from screen import norm, signatures, similarity

    report = json.loads(Path("screen.json").read_bytes())
    pools = json.loads((CACHE / "pools.json").read_bytes())
    sealed = (CACHE / "reserved.json").read_bytes()
    if digest(sealed) != report["reserved_sha256"]:
        raise ValueError("Reservation changed")
    ids = json.loads(sealed)["indices"]
    protected = [
        pools[key][i]
        for key in pools
        for i in ids[key] + report["open_indices"][key] + [CANARY[key][0]]
    ]
    candidates = pools["ifeval"]
    tokenizations = [
        AutoTokenizer.from_pretrained(checkpoint(name), trust_remote_code=False)(
            [norm(text) for text in protected + candidates],
            add_special_tokens=False,
            verbose=False,
        )["input_ids"]
        for name in ("encoder", "1.5B", "deduction")
    ]

    def signature(i: int, text: str) -> set[int]:
        return signatures(text, [t[i] for t in tokenizations])

    forbidden = set().union(*(signature(i, x) for i, x in enumerate(protected)))
    lex, sem = similarity(candidates, protected)
    order = list(range(len(candidates)))
    random.Random(4487).shuffle(order)
    chosen = [
        i
        for i in order
        if not forbidden.intersection(signature(i + len(protected), candidates[i]))
        and max(lex[i].max(), sem[i].max()) < 0.85
    ][:64]
    if len(chosen) != 64:
        raise ValueError(f"Only {len(chosen)} eligible prompts")
    result = encode(
        {
            "ifeval": chosen,
            "lexical": float(lex[chosen].max()),
            "semantic": float(sem[chosen].max()),
        }
    )
    Path("validation.json").write_bytes(result)
    print(digest(result))


def run(scale: str) -> None:
    from vllm import LLM

    from harness import instruction, records

    if scale not in RECEIVERS:
        raise ValueError("Stock only")
    indices = json.loads(Path("validation.json").read_bytes())["ifeval"]
    engine = LLM(
        model=str(checkpoint(scale)),
        dtype="bfloat16",
        trust_remote_code=False,
        enforce_eager=True,
        gpu_memory_utilization=0.84,
        max_model_len=4096,
        enable_prefix_caching=False,
        max_num_seqs=160,
        generation_config="vllm",
        seed=4401,
    )
    tok = AutoTokenizer.from_pretrained(checkpoint(scale), trust_remote_code=False)
    report = instruction(engine, tok, records("ifeval", indices))
    report.update(arm=scale, indices=indices, suite="ifeval")
    with (CACHE / "open" / scale / "validation.json").open("xb") as f:
        f.write(encode(report))
    print(scale, sum(report["scores"]), len(indices))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        draw()
    else:
        run(sys.argv[1])
