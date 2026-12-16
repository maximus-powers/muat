"""Cache pinned checkpoints and public tokenizer assets before development."""

from huggingface_hub import snapshot_download

from runtime import ROSTER, STATE

if __name__ == "__main__":
    STATE.mkdir(parents=True, exist_ok=True)
    for name, revision in ROSTER.items():
        snapshot_download(
            name,
            revision=revision,
            allow_patterns=["*.json", "*.txt", "tokenizer.model", "model.safetensors"],
            max_workers=3,
        )
