"""Extract paired next-token observables and exact last-layer sufficient statistics."""

from __future__ import annotations

import gc
import json
import random
import sys
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
from safetensors.torch import save_file
from torch import Tensor
from transformers import AutoModelForCausalLM, AutoTokenizer, MambaForCausalLM

from benchmark import anchors, development
from runtime import CACHE, CLAIM, MODELS, STATE, metal, reserve, torch


def tokenizer(key: str) -> Any:
    repo, rev, _ = MODELS[key]
    reserve()
    return AutoTokenizer.from_pretrained(
        repo, revision=rev, cache_dir=CACHE / "hub", trust_remote_code=False
    )


def lexicon() -> list[str]:
    shared: dict[str, int] = {}
    for n, k in enumerate(MODELS):
        tok = tokenizer(k)
        vocab = {
            tok.decode([i]): i
            for i in range(tok.vocab_size)
            if i not in tok.all_special_ids
        }
        shared = {
            s: max(shared.get(s, 0), i)
            for s, i in vocab.items()
            if (not n or s in shared)
            and s.isprintable()
            and "\ufffd" not in s
            and tok.encode(s, add_special_tokens=False) == [i]
        }
    first = list("0123456789") + ["."]
    rest = sorted(set(shared) - set(first), key=lambda s: (shared[s], s))
    assert set(first) <= shared.keys() and len(shared) >= 4096
    return first + rest[: 4096 - len(first)]


def inputs(
    tok: Any, lex: list[int], rows: list[tuple[str, int]], dev: bool
) -> list[tuple[list[int], list[int]]]:
    batches = []
    for j, (prompt, _) in enumerate(rows):
        ids = tok.encode(prompt, add_special_tokens=False)
        count = 64 if dev and 64 <= j < 192 else 2
        suffix = [10] + random.Random(j + 200).choices(range(11, 512), k=count - 2)
        batches.append(
            (
                ids + [lex[i] for i in suffix],
                list(range(len(ids) - 1, len(ids) - 1 + count)),
            )
        )
    if dev:
        for text in anchors():
            ids = tok.encode(text, add_special_tokens=False)
            batches.append((ids, list(range(len(ids) - 1))))
    return batches


def download(key: str) -> Path:
    repo, rev, size = MODELS[key]
    reserve(size + 128 * 1024**2)
    hf_hub_download(repo, "config.json", revision=rev, cache_dir=CACHE / "hub")
    files = (
        ["model.safetensors"]
        if key != "large"
        else [
            "model.safetensors.index.json",
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        ]
    )
    for name in files:
        reserve()
        print("fetch", key, name, flush=True)
        path = hf_hub_download(repo, name, revision=rev, cache_dir=CACHE / "hub")
    return Path(path).parent


def evict(key: str) -> None:
    repo, rev, _ = MODELS[key]
    root = CACHE / "hub" / ("models--" + repo.replace("/", "--"))
    for link in (root / "snapshots" / rev).glob("*.safetensors"):
        blob = link.resolve()
        if link.is_symlink() and blob.parent == root / "blobs":
            link.unlink()
            blob.unlink(missing_ok=True)
        elif link.is_file():
            link.unlink()


def native(key: str, folder: Path) -> Any:
    cls = MambaForCausalLM if key in ("large", "mamba") else AutoModelForCausalLM
    model: Any = cls.from_pretrained(
        str(folder),
        trust_remote_code=False,
        local_files_only=True,
        use_safetensors=True,
        dtype=torch.float32,
    )
    return model.eval().to("mps:0")


def parts(model: Any) -> tuple[Any, Any, Any]:
    if hasattr(model, "backbone"):
        base = model.backbone
        return base, base.layers[-1].mixer.out_proj, base.norm_f
    base = model.model
    return base, base.layers[-1].mlp.down_proj, base.norm


@torch.inference_mode()
def collect(
    key: str, words: list[str], rows: list[tuple[str, int]], dev: bool = True
) -> dict[str, Tensor]:
    if dev == CLAIM.exists():
        raise RuntimeError("Wrong study phase")
    tok = tokenizer(key)
    lex = [tok.encode(s, add_special_tokens=False)[0] for s in words]
    seq = inputs(tok, lex, rows, dev)
    model = native(key, download(key))
    base, proj, norm = parts(model)
    student = key in ("mamba", "smol")
    hooks: dict[str, Tensor] = {}

    def record(layer: Any, args: tuple[Tensor, ...]) -> None:
        hooks["x" if layer is proj else "r"] = args[0]

    if student:
        proj.register_forward_pre_hook(record)
        norm.register_forward_pre_hook(record)
    head = model.lm_head.weight
    compact = head[torch.tensor(lex, device=head.device)]
    order = sorted(range(len(seq)), key=lambda i: len(seq[i][0]))
    outputs: dict[int, dict[str, Tensor]] = {}
    batch = 16 if key in ("large", "mamba") else 32
    for start in range(0, len(order), batch):
        ids = order[start : start + batch]
        width = max(len(seq[i][0]) for i in ids)
        data = torch.tensor(
            [seq[i][0] + [0] * (width - len(seq[i][0])) for i in ids],
            device=head.device,
        )
        hidden = base(input_ids=data, use_cache=False).last_hidden_state
        counts = [len(seq[i][1]) for i in ids]
        idx = torch.tensor(
            [j * width + p for j, i in enumerate(ids) for p in seq[i][1]],
            device=head.device,
        )

        def take(t: Tensor, idx: Tensor = idx) -> Tensor:
            return t.flatten(0, 1).index_select(0, idx)

        chunk = {"logits": take(hidden) @ compact.T}
        if student:
            chunk.update({k: take(v) for k, v in hooks.items()})
        for name, value in chunk.items():
            for i, tensor in zip(ids, value.cpu().split(counts), strict=True):
                outputs.setdefault(i, {})[name] = tensor
        if start % (batch * 4) == 0:
            print(key, start, width, flush=True)
    out = {k: torch.cat([outputs[i][k] for i in range(len(seq))]) for k in outputs[0]}
    if student:
        out.update(
            head=head.cpu().contiguous(),
            lex=torch.tensor(lex),
            norm=norm.weight.cpu(),
            eps=torch.tensor(
                norm.variance_epsilon if hasattr(norm, "variance_epsilon") else norm.eps
            ),
        )
        out["labels"] = torch.tensor(
            [t for ids, _ in seq[len(rows) :] for t in ids[1:]]
        )
    return out


def extract(
    key: str,
    words: list[str],
    rows: list[tuple[str, int]],
    file: Path,
    dev: bool = True,
) -> None:
    with metal():
        try:
            data = collect(key, words, rows, dev)
            assert all(torch.isfinite(t).all() for t in data.values())
            reserve(sum(t.numel() * t.element_size() for t in data.values()))
            save_file(data, str(file.with_suffix(".tmp")))
            file.with_suffix(".tmp").replace(file)
            print("saved", key, file, flush=True)
        finally:
            evict(key)
            gc.collect()


if __name__ == "__main__":
    if CLAIM.exists():
        raise RuntimeError("Development closed")
    STATE.mkdir(parents=True, exist_ok=True)
    lexfile = STATE / "lexicon.json"
    if lexfile.exists():
        words = json.loads(lexfile.read_text())
    else:
        with metal():
            words = lexicon()
            lexfile.write_text(json.dumps(words))
    for key in sys.argv[1:] or MODELS:
        file = STATE / (key + ".safetensors")
        if not file.exists():
            extract(key, words, development(), file)
