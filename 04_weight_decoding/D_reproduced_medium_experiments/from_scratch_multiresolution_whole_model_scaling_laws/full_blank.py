"""An independent random floor with no pretrained or retrieved parameters."""

from __future__ import annotations

import shutil

from metrics import Row, canonical, check
from teacher_inputs import HEADS, INNER, ROOT, TOKENIZER, VOCAB, WIDTH, digest

BLANK = "full1536-blank"


def create() -> None:
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    check(
        digest(ROOT / "tokenizer/tokenizer.json") == TOKENIZER, "Development vocabulary"
    )
    config = LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=WIDTH,
        num_hidden_layers=16,
        num_attention_heads=HEADS,
        num_key_value_heads=HEADS,
        head_dim=WIDTH // HEADS,
        attention_bias=True,
        intermediate_size=INNER,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        max_position_embeddings=16384,
        bos_token_id=151643,
        eos_token_id=151645,
        pad_token_id=151643,
        tie_word_embeddings=False,
    )
    torch.manual_seed(51)
    model = LlamaForCausalLM(config).eval().bfloat16()
    dest = ROOT / "models" / BLANK
    dest.mkdir(exist_ok=False)
    model.save_pretrained(dest, safe_serialization=True, max_shard_size="10GB")
    for key in ("tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json"):
        shutil.copyfile(ROOT / "tokenizer" / key, dest / key)
    record: Row = dict(
        name=BLANK,
        seed=51,
        parameters=sum(p.numel() for p in model.parameters()),
        base_checkpoint=None,
        donors=[],
        sgd_tokens=0,
        sha256={p.name: digest(p) for p in dest.iterdir()},
    )
    (dest / "print.json").write_bytes(canonical(record))
    print(record, flush=True)


if __name__ == "__main__":
    create()
