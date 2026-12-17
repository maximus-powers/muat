"""Check native chat formatting against the full synthesis panel, without weights."""

import hashlib
import json
from pathlib import Path
from typing import Any

from .capture import batch
from .custody import sha
from .panel import trajectory
from .replay import read

MODELS = Path(__file__).with_name("models.json")
TEMPLATES = Path(__file__).with_name("tokenizers.json")


def audit(path: Path, tok: Any, revision: str) -> dict[str, Any]:
    ids, mask = batch(tok, [trajectory(i) for i in range(448)])
    return {
        "revision": revision,
        "tokenizer_sha256": sha(path / "tokenizer.json"),
        "chat_sha256": hashlib.sha256(tok.chat_template.encode()).hexdigest(),
        "panel_sha256": hashlib.sha256(
            ids.numpy().tobytes() + mask.numpy().tobytes()
        ).hexdigest(),
        "trajectories": len(ids),
        "min_response_tokens": int(mask.sum(1).min()),
        "eos_token_id": tok.eos_token_id,
    }


def verify_templates() -> None:
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    expected = read(TEMPLATES)
    models = read(MODELS)
    if expected.keys() != models.keys():
        raise ValueError("Missing tokenizer record")
    for name, spec in models.items():
        path = Path(
            snapshot_download(
                spec["repo"],
                revision=spec["revision"],
                allow_patterns=[
                    "config.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "chat_template.jinja",
                    "vocab.json",
                    "merges.txt",
                    "special_tokens_map.json",
                    "added_tokens.json",
                ],
            )
        )
        tok = AutoTokenizer.from_pretrained(
            path, local_files_only=True, trust_remote_code=False
        )
        if audit(path, tok, spec["revision"]) != expected[name]:
            raise ValueError("Changed chat rendering for " + name)
    print(json.dumps({"verified": len(models), "trajectories": 448}))


if __name__ == "__main__":
    verify_templates()
