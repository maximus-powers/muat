"""Stage tokenizer and configuration files only."""

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import modal
from runtime import APP, IMAGE, MOUNT, ROOT, VOL

if TYPE_CHECKING:
    from runtime import TokenizerLoader


@APP.function(image=IMAGE, volumes=MOUNT, timeout=1200, serialized=True, retries=0)
def prepare(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    import hashlib
    import time
    from concurrent.futures import ThreadPoolExecutor

    import requests
    from transformers import AutoConfig, AutoTokenizer

    start = time.process_time()

    def one(row: dict[str, str]) -> dict[str, Any]:
        name, rev = row["model"], row["revision"]
        folder = ROOT / "metadata" / rev
        folder.mkdir(parents=True, exist_ok=True)
        data = requests.get(
            f"https://huggingface.co/api/models/{name}/revision/{rev}?blobs=true",
            timeout=60,
        )
        data.raise_for_status()
        assert data.json()["sha"] == rev
        hashes = {}
        for f in data.json()["siblings"]:
            p = f["rfilename"]
            if p.endswith(".safetensors") and "/" not in p:
                hashes[p] = f["lfs"]["sha256"]
            if p in (
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "vocab.json",
                "merges.txt",
                "special_tokens_map.json",
                "model.safetensors.index.json",
                "added_tokens.json",
            ):
                r = requests.get(
                    f"https://huggingface.co/{name}/resolve/{rev}/{p}", timeout=90
                )
                r.raise_for_status()
                (folder / p).write_bytes(r.content)
        load_tokenizer: TokenizerLoader = AutoTokenizer.from_pretrained
        tok = load_tokenizer(folder, local_files_only=True, trust_remote_code=False)
        cfg = AutoConfig.from_pretrained(
            folder, local_files_only=True, trust_remote_code=False
        )
        assert cfg.model_type == "qwen2" and hashes
        return {
            "revision": rev,
            "weights": hashes,
            "metadata": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(folder.iterdir())
            },
            "labels": [tok.encode(t, add_special_tokens=False) for t in (" A", " B")],
        }

    with ThreadPoolExecutor(4) as pool:
        records = list(pool.map(one, rows))
    VOL.commit()
    print("metadata CPU seconds", time.process_time() - start)
    return records


if __name__ == "__main__":
    with modal.enable_output(), APP.run():
        meta = prepare.remote(json.loads(Path("models.json").read_text()))
        Path("metadata.json").write_text(
            json.dumps(meta, indent=2, sort_keys=True) + "\n"
        )
