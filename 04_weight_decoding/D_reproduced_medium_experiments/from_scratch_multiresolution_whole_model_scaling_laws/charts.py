"""Reduce pinned Fit models to a shared lexical, rotary and residual chart."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file, load_file
from tokenizers import Tokenizer
from weight_decoding.from_scratch_model_printer import (
    PrintedModel,
    RoPEOptimalTransportSynthesizer,
    Attention,
    Block,
)
from weight_decoding.atomic_micro_expert_factorizer import SwiGLU
from weight_decoding.vllm_ultra_circuit_plugin import UltraCircuitArchitectureSpec

from anchors import ANCHORS
from corpus import digest
from metrics import Row, check

D, H, V = 64, 192, 152064
SIDE, RANK = 16, 8


def spec(depth: int, dense: bool = False) -> Any:
    return UltraCircuitArchitectureSpec(
        layers=depth,
        d_model=D,
        side=SIDE,
        r_atom=RANK,
        k=2,
        mlp_only_layers=tuple(range(0, depth, 1 if dense else 2)),
    )


def restore(folder: Path, device: str = "cpu") -> Any:
    cfg = json.loads((folder / "config.json").read_bytes())
    return PrintedModel.from_checkpoint(
        cfg, load_file(str(folder / "model.safetensors"), device=device)
    )


def extract(root: Path, idx: int, job: Row) -> Any:
    teacher = root / "teachers" / str(idx)
    cfg = json.loads(
        (root / "configs" / (job["repo"].replace("/", "__") + ".json")).read_bytes()
    )
    tables: dict[str, Any] = {}
    for name, expected in job["files"].items():
        p = teacher / name
        check(digest(p) == expected, "Teacher digest")
        if name.endswith(".safetensors"):
            sf: Any = safe_open(str(p), framework="pt")
            tables.update({k: sf for k in sf.keys()})

    def tensor(key: str) -> Any:
        return tables[key].get_tensor(key)

    # The first choice is a matching byte-BPE piece. Otherwise average the
    # teacher's tokenization of its decoded string. Leave padding at zero.
    target = Tokenizer.from_file(str(root / "tokenizer/tokenizer.json"))
    source = Tokenizer.from_file(str(teacher / "tokenizer.json"))
    mapping: list[list[int]] = []
    vocab = source.get_vocab()
    for i in range(V):
        piece = target.id_to_token(i)
        if piece is None:
            mapping.append([])
        elif piece in vocab:
            mapping.append([vocab[piece]])
        else:
            mapping.append(
                source.encode(
                    target.decode([i], skip_special_tokens=False),
                    add_special_tokens=False,
                ).ids
            )
    offsets = torch.tensor([0] + [len(v) for v in mapping]).cumsum(0)[:-1]
    flat = torch.tensor([i for seq in mapping for i in seq])

    def lexical(key: str) -> Any:
        x = tensor(key)[:, :D].float()
        return torch.nn.functional.embedding_bag(flat, x, offsets, mode="mean")

    embedding = lexical("model.embed_tokens.weight")
    unembedding = (
        lexical("lm_head.weight") if "lm_head.weight" in tables else embedding.clone()
    )
    blocks = []
    head = cfg.get("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"])
    for i in range(cfg["num_hidden_layers"]):
        base = f"model.layers.{i}."

        def w(key: str) -> Any:
            return tensor(base + key + ".weight")

        def projection(family: str) -> Any:
            x = w("self_attn." + family + "_proj")
            if family in "qk":
                y = torch.stack(
                    (x[: D // 2, :D], x[head // 2 : head // 2 + D // 2, :D]), 1
                ).reshape(D, D)
            else:
                y = (x.T if family == "o" else x)[:D, :D]
            return y.float().clone().unsqueeze(0).contiguous()

        attention = Attention(*(projection(k) for k in "qkvo"))
        shared = SwiGLU(
            *(
                w("mlp." + k + "_proj")[:H, :D].float().clone().contiguous()
                if k != "down"
                else w("mlp.down_proj")[:D, :H].float().clone().contiguous()
                for k in ("gate", "up", "down")
            )
        )
        blocks.append(
            Block(
                attention,
                w("input_layernorm")[:D].float().clone(),
                w("post_attention_layernorm")[:D].float().clone(),
                shared,
                None,
                None,
            )
        )
    return PrintedModel(
        spec(len(blocks), True),
        embedding,
        unembedding,
        tensor("model.norm.weight")[:D].float().clone(),
        tuple(blocks),
    )


def main(root: Path) -> None:
    jobs = json.loads((root / "teachers/sources.json").read_bytes())
    anchor = None
    for idx, job in zip(ANCHORS, jobs, strict=True):
        check(job["split"] == "fit", "Non-fit teacher")
        source = extract(root, idx, job)
        if anchor is None:
            anchor = source
        aligned = RoPEOptimalTransportSynthesizer().canonical(source, anchor)
        for key, value in (("raw", source), ("aligned", aligned)):
            dest = root / "charts" / str(idx) / key
            dest.mkdir(parents=True, exist_ok=True)
            path = dest / "model.safetensors"
            save_file(
                {k: v.contiguous() for k, v in value.tensors().items()}, str(path)
            )
            (dest / "config.json").write_text(json.dumps(value.checkpoint_config()))
            job[key] = digest(path)
            print(idx, key, job[key], flush=True)
    (root / "charts/sources.json").write_text(json.dumps(jobs, sort_keys=True))


if __name__ == "__main__":
    main(Path("/study"))
