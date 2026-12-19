"""Project one pinned teacher. Score the saved checkpoint before any mixing."""

from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

from metrics import Row, canonical, check, sha
from projection import basis, compile_layers, refit, responses
from teacher_inputs import (
    ROOT,
    DEST,
    WIDTH,
    VOCAB,
    HEADS,
    INNER,
    SEED,
    PROSE,
    digest,
    queries,
    sources,
)


def lexical(src: Any, target: Any) -> tuple[Callable[[Any], Any], int]:
    """Transport identical pieces first, then use the source segmentation."""
    ids: list[int] = []
    offsets = []
    shared = 0
    vocab = src.get_vocab()
    for i in range(VOCAB):
        offsets.append(len(ids))
        piece = target.id_to_token(i)
        if piece is None:
            continue
        text = target.decode([i], skip_special_tokens=False)
        if (
            piece in vocab
            and src.decode([vocab[piece]], skip_special_tokens=False) == text
        ):
            ids.append(vocab[piece])
            shared += 1
        else:
            ids.extend(src.encode(text, add_special_tokens=False).ids)
    tokens = torch.tensor(ids, device="cuda")
    starts = torch.tensor(offsets, device="cuda")

    def apply(w: Any) -> Any:
        return F.embedding_bag(tokens, w.float(), starts, mode="mean")

    return apply, shared


def measure(model: Any, tok: Any) -> Row:
    rows = json.loads((ROOT / "prose.json").read_bytes())
    check(len(rows) == 128, "Passage count")
    seq = [
        torch.tensor(tok.encode(row[2], add_special_tokens=False).ids, device="cuda")
        for row in rows
    ]
    logs = []
    for start in range(0, len(seq), 8):
        batch = seq[start : start + 8]
        x = torch.nn.utils.rnn.pad_sequence(batch, batch_first=True)
        h = model.model(input_ids=x, use_cache=False).last_hidden_state
        for item, y in zip(batch, h, strict=True):
            logits = model.lm_head(y[: len(item) - 1]).float()
            loss = F.cross_entropy(logits, item[1:], reduction="none")
            logs.append((-loss).tolist())
    n = sum(map(len, logs))
    return dict(
        ids=[r[0] for r in rows],
        logprobs=logs,
        tokens=n,
        ppl=math.exp(-math.fsum(map(math.fsum, logs)) / n),
    )


def load(folder: Path) -> Any:
    return (
        AutoModelForCausalLM.from_pretrained(
            str(folder),
            local_files_only=True,
            trust_remote_code=False,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .eval()
        .cuda()
    )


def project(name: str, folder: Path, work: Path) -> Row:
    record = sources(name, folder)
    print("verified", record["repo"], flush=True)
    src = load(folder)
    original = Tokenizer.from_file(str(folder / "tokenizer.json"))
    target = Tokenizer.from_file(str(ROOT / "tokenizer/tokenizer.json"))
    dep = len(src.model.layers)
    record.update(layers=dep, source_width=src.config.hidden_size, prose=PROSE)
    record["native"] = measure(src, original)
    print("native", record["native"]["ppl"], flush=True)
    mapping, record["shared"] = lexical(original, target)
    emb = mapping(src.model.embed_tokens.weight)
    tokens, positions, last, record["probes"] = queries()
    idx = (torch.arange(len(last), device="cuda"), last)
    gram, terminal, deltas = responses(
        src.model, emb[tokens].bfloat16(), positions, idx
    )
    p, record["basis"] = basis(gram)
    print("retained", record["basis"], flush=True)
    config = LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=WIDTH,
        num_hidden_layers=dep,
        num_attention_heads=HEADS,
        num_key_value_heads=HEADS,
        head_dim=WIDTH // HEADS,
        attention_bias=True,
        intermediate_size=INNER,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        max_position_embeddings=8192,
        bos_token_id=151643,
        eos_token_id=151645,
        pad_token_id=151643,
        tie_word_embeddings=False,
    )
    config._attn_implementation = "sdpa"
    with torch.device("meta"):
        student = LlamaForCausalLM(config)
    student.to_empty(device="cuda").bfloat16().eval()
    # Reconstruct the non-parameter RoPE buffer after meta initialization.
    student.model.rotary_emb = type(student.model.rotary_emb)(
        config=config, device="cuda"
    )
    student.model.norm.weight.fill_(1)
    student.model.embed_tokens.weight.copy_(emb @ p)
    final, record["layers_fit"] = compile_layers(
        src.model,
        student.model,
        p,
        student.model.embed_tokens(tokens),
        positions,
        idx,
        deltas,
    )
    # Solve the logit regression in factored form. The fixed vocabulary
    # matrix multiplies both the target and the prior on the right.
    transform, record["readout"] = refit(final, terminal, p.T)
    head = mapping(src.lm_head.weight) * src.model.norm.weight.float()
    student.lm_head.weight.copy_(head @ transform.T)
    check(
        all(bool(torch.isfinite(v).all()) for v in student.parameters()),
        "Nonfinite checkpoint",
    )
    student.save_pretrained(work, safe_serialization=True, max_shard_size="10GB")
    for key in ("tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json"):
        shutil.copyfile(ROOT / "tokenizer" / key, work / key)
    record["files"] = {p.name: digest(p) for p in sorted(work.iterdir()) if p.is_file()}
    return record


@torch.inference_mode()  # type: ignore[untyped-decorator]
def main(name: str, output: Path) -> None:
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    work = output / name
    work.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory() as tmp:
        record = project(name, Path(tmp), work)
    torch.cuda.empty_cache()
    model = load(work)
    record["projected"] = measure(
        model, Tokenizer.from_file(str(work / "tokenizer.json"))
    )
    record["device"] = torch.cuda.get_device_name()
    record["peak_bytes"] = torch.cuda.max_memory_allocated()
    record["implementation"] = {
        key: sha((Path(__file__).parent / key).read_bytes())
        for key in ("projection.py", "teacher_inputs.py", "teacher_health.py")
    }
    print(
        "projected",
        name,
        record["projected"]["tokens"],
        record["projected"]["ppl"],
        flush=True,
    )
    with (work / "health.json").open("xb") as f:
        f.write(canonical(record))


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]) if len(sys.argv) > 2 else DEST / "teachers")
