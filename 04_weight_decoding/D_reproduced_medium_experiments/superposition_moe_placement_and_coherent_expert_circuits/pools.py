"""Read public prompt fields for screening. Do not evaluate here."""

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from assets import CACHE, DATA

CANARY = {
    "math_500": (0, "r", "u"),
    "gsm8k": (0, "Janet", "Carla"),
    "arc_challenge": (371, "Anna", "Clara"),
    "ifeval": (502, "Camilla", "Daniela"),
    "humaneval": (0, "threshold", "tolerance"),
    "mbpp": (42, "n", "k"),
}
PLUS = {
    "humaneval": (
        "HumanEvalPlus-v0.1.10.jsonl",
        "42526ec0e7d5f3ee0b06d6ced98f8c8bae3d76519151bfb3d36f79010645bd7f",
    ),
    "mbpp": (
        "MbppPlus-v0.2.0.jsonl",
        "b54e762755248ca411b523c917fa9f93c07b5ff2966bf60b3917b853926a3dad",
    ),
}


def encode(obj: object) -> bytes:
    return (
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def twin(suite: str, text: str) -> tuple[str, str]:
    _, before, after = CANARY[suite]
    src, dst = (rf"\b{x}\b" for x in (before, after))
    other = re.sub(src, after, text)
    if other == text or re.search(dst, text) or re.sub(dst, before, other) != text:
        raise ValueError("Not a bijective rename")
    return text, other


def public_pools() -> dict[str, list[str]]:
    import pyarrow.parquet as pq
    from evalplus.data import get_human_eval_plus, get_mbpp_plus
    from evalplus.data.utils import CACHE_DIR
    from huggingface_hub import hf_hub_download

    raw = CACHE / "public"
    raw.mkdir(exist_ok=True)
    pools: dict[str, list[str]] = {}
    for name, (repo, rev, filename, key) in DATA.items():
        path = Path(hf_hub_download(repo, filename, revision=rev, repo_type="dataset"))
        rows: list[dict[str, Any]]
        if filename.endswith("parquet"):
            rows = pq.read_table(
                path, columns=[key] + (["choices"] if name == "arc_challenge" else [])
            ).to_pylist()
        else:
            rows = [json.loads(line) for line in path.read_text().splitlines()]
        pools[name] = [
            row[key]
            + (
                "\n" + "\n".join(row["choices"]["text"])
                if name == "arc_challenge"
                else ""
            )
            for row in rows
        ]
        (raw / path.name.replace("test-", name + "-")).write_bytes(path.read_bytes())
    for name, loader in [("humaneval", get_human_eval_plus), ("mbpp", get_mbpp_plus)]:
        rows = list(loader().values())
        filename, expected = PLUS[name]
        data = (Path(CACHE_DIR) / filename).read_bytes()
        if digest(data) != expected:
            raise ValueError("EvalPlus release drift")
        (raw / filename).write_bytes(data)
        pools[name] = [row["prompt"] for row in rows]
    return pools


if __name__ == "__main__":
    banks = public_pools()
    print({t: len(rows) for t, rows in banks.items()})
    (CACHE / "pools.json").write_bytes(encode(banks))
    pairs = {
        suite: twin(suite, bank[CANARY[suite][0]]) for suite, bank in banks.items()
    }
    (CACHE / "canaries.json").write_bytes(encode(pairs))
    print(digest(encode(pairs)))
