"""Causal content scoring with shared prefix context and disjoint answer paths."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import save_file
from tokenizers import Tokenizer  # type: ignore[import-untyped]
from torch import Tensor
from transformers import AutoModelForCausalLM

from . import observables as obs
from . import panel

HERE = Path(__file__).resolve().parent
STATE = Path("/vol/refinement_state") / HERE.name
LOCK = STATE.parent / "unseal_claims" / (HERE.name + ".lock")
BASE = "Qwen/Qwen2.5-7B"
SMOL = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
PINS: dict[str, dict[str, str]] = json.loads((HERE / "revisions.json").read_text())
NAMES = list(PINS["open"])
WORDS: list[str] = json.loads((HERE / "lexicon.json").read_text())
NULL = "Answer:"
if (
    BASE in NAMES
    or len(NAMES) != 11
    or PINS["sealed"] != {BASE: "d149729398750b98c0af14eb82c78cfe92750796"}
    or not all(re.fullmatch("[a-f0-9]{40}", p) for p in PINS["open"].values())
):
    raise ValueError("Invalid pins")


def source(name: str) -> Path:
    revision = PINS["open"][name]
    return Path(
        snapshot_download(
            name,
            revision=revision,
            cache_dir=STATE / "hf/hub",
            allow_patterns=[
                "tokenizer.json",
                "config.json",
                "model*.safetensors",
                "model.safetensors.index.json",
            ],
            max_workers=3,
        )
    )


def load(path: Path) -> Any:
    model: Any = AutoModelForCausalLM.from_pretrained(
        path,
        trust_remote_code=False,
        use_safetensors=True,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": "cuda"},
    )
    return model.eval()


def tokenizer(path: Path) -> Tokenizer:
    return Tokenizer.from_file(str(path / "tokenizer.json"))


def lex_ids(tok: Tokenizer) -> list[int]:
    vocab = obs.vocabulary(tok)
    return [vocab[w] for w in WORDS]


def prompt(item: panel.Item) -> str:
    return (
        item.prompt.removesuffix("Reply with one letter. Answer:")
        + "Copy the complete correct option without its letter. Answer:"
    )


@dataclass
class Tree:
    root: list[int]
    paths: list[list[int]]
    lengths: list[int]


def tree(tok: Tokenizer, item: panel.Item, null: bool = False) -> Tree:
    text = NULL if null else prompt(item)
    root = tok.encode(text, add_special_tokens=False).ids
    paths = []
    lengths = []
    for option in item.options:
        suffix = " " + option
        ids = tok.encode(NULL + suffix, add_special_tokens=False).ids
        pre = tok.encode(NULL, add_special_tokens=False).ids
        path = ids[len(pre) :]
        if ids[: len(pre)] != pre or tok.decode(ids) != NULL + suffix or not path:
            raise ValueError("Lossy continuation " + repr(option))
        paths.append(path)
        lengths.append(len(suffix.encode()))
    return Tree(root, paths, lengths)


def packed(batch: list[Tree], device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
    width = max(len(b.root) + sum(map(len, b.paths)) for b in batch)
    tokens = torch.zeros(len(batch), width, dtype=torch.long)
    positions = torch.arange(width).repeat(len(batch), 1)
    mask = torch.ones(width, width, dtype=torch.bool).tril().repeat(len(batch), 1, 1)
    for j, b in enumerate(batch):
        n = start = len(b.root)
        tokens[j, :n] = torch.tensor(b.root)
        for path in b.paths:
            end = start + len(path)
            tokens[j, start:end] = torch.tensor(path)
            mask[j, start:end, n:start] = False
            positions[j, start:end] = torch.arange(n, n + len(path))
            start = end
    return tokens.to(device), positions.to(device), mask[:, None].to(device)


def contexts(model: Any, batch: list[Tree]) -> tuple[Tensor, Tensor]:
    device = model.lm_head.weight.device
    rows: list[Tensor] = []
    nodes: list[Tensor] = []
    repeated = model.config.model_type == "mamba"
    if repeated:
        sequences = [torch.tensor(b.root + p) for b in batch for p in b.paths]
        tokens = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True).to(device)
        h = model.base_model(input_ids=tokens, use_cache=False).last_hidden_state
    else:
        tokens, pos, mask = packed(batch, device)
        h = model.base_model(
            input_ids=tokens, position_ids=pos, attention_mask=mask, use_cache=False
        ).last_hidden_state
    for j, b in enumerate(batch):
        n = start = len(b.root)
        root = h[4 * j if repeated else j, n - 1]
        nodes.append(root)
        for k, path in enumerate(b.paths):
            state = (
                h[j * 4 + k, n : n + len(path)]
                if repeated
                else h[j, start : start + len(path)]
            )
            nodes.append(state[-1])
            rows.extend([root[None], state[:-1]])
            start += len(path)
    return torch.cat(rows).to(model.lm_head.weight.dtype), torch.stack(nodes).reshape(
        len(batch), 5, -1
    ).to(model.lm_head.weight.dtype)


@torch.no_grad()
def collect(
    model: Any,
    tok: Tokenizer,
    ids: list[int],
    items: list[panel.Item],
    *,
    prior: bool = True,
) -> dict[str, Tensor]:
    out = {
        "conditional": torch.empty(len(items), 4),
        "clr": torch.empty(len(items), len(ids)),
        "tails": torch.empty(len(items), 4, len(ids)),
    }
    for null in range(1 + int(prior)):
        trees = [tree(tok, i, bool(null)) for i in items]
        key = "prior" if null else "conditional"
        out[key] = torch.empty(len(items), 4)
        seqs = [b.root + sum(b.paths, []) for b in trees]
        for idx in obs.batches(
            seqs, 2048 if model.config.model_type == "mamba" else 6144
        ):
            batch = [trees[i] for i in idx]
            x, nodes = contexts(model, batch)
            paths = [p for b in batch for p in b.paths]
            targets = torch.tensor(sum(paths, []), device=x.device)
            losses = torch.cat(
                [
                    torch.nn.functional.cross_entropy(
                        model.lm_head(t).float(), s, reduction="none"
                    )
                    for t, s in zip(
                        torch.split(x, 512), torch.split(targets, 512), strict=True
                    )
                ]
            )
            total = torch.stack(
                [v.sum() for v in torch.split(losses, list(map(len, paths)))]
            ).view(-1, 4)
            out[key][idx] = -total.cpu() / torch.tensor([b.lengths for b in batch])
            if not null:
                dense = (
                    torch.nn.functional.linear(nodes, model.lm_head.weight[ids])
                    .float()
                    .cpu()
                )
                dense -= dense.mean(-1, keepdim=True)
                out["clr"][idx] = dense[:, 0]
                out["tails"][idx] = dense[:, 1:]
    if any(not t.isfinite().all() for t in out.values()):
        raise ValueError("Nonfinite observables")
    return out


def cache(name: str) -> Path:
    return STATE / (name.replace("/", "--") + ".safetensors")


def main() -> None:
    import gc
    import time

    if LOCK.exists():
        raise PermissionError("Already claimed")
    items = [i for v in panel.load_open_splits().values() for i in v]
    if len(items) != 1125 or any(i.split == "heldout" for i in items):
        raise ValueError("Open split mismatch")
    for name in NAMES:
        if cache(name).exists():
            continue
        print(time.ctime(), "loading", name, flush=True)
        path = source(name)
        tok = tokenizer(path)
        ids = lex_ids(tok)
        net = load(path)
        print(time.ctime(), "scoring", name, flush=True)
        data = collect(net, tok, ids, items)
        save_file(data, cache(name), metadata={"revision": PINS["open"][name]})
        print(
            time.ctime(),
            name,
            data["conditional"].argmax(1).bincount(minlength=4),
            flush=True,
        )
        del net, data
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
