"""Generate decoder weights without a base model or gradient steps."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Qwen2Config,
    Qwen2ForCausalLM,
)
from weight_decoding.from_scratch_model_printer import ClosedLoopFromScratchModelPrinter
from weight_decoding.vllm_ultra_circuit_plugin import UltraCircuitArchitectureSpec

ROOT = Path("/out")
VOCAB = 152064
WIDTH = 1024
HEADS = 16
GROUPS = 4
HIDDEN = 3072


def probes() -> list[str]:
    return [
        f"The archive contains {i + 1} tagged entries. The next entry is labeled {i % 11} and its contents are"
        for i in range(128)
    ]


def fingerprint(model: Any, tok: Any) -> list[float]:
    # Entropy is a black-box statistic independent of token ID alignment.
    tok.pad_token = tok.eos_token
    result = []
    for prompt in probes():
        x = tok(prompt, return_tensors="pt")["input_ids"].cuda()
        logits = model(x, use_cache=False).logits[0, -1].float()
        result.append(float(-(logits.softmax(0) * logits.log_softmax(0)).sum()))
    return result


def target(size: str) -> dict[str, Any]:
    root = ROOT / size
    meta = json.loads((root / "origin.json").read_text())
    tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            root, torch_dtype=torch.bfloat16, local_files_only=True
        )
        .cuda()
        .eval()
    )
    if model.config.model_type != "mamba" or any(
        "attn" in k
        or "attention" in k
        or any(s in k for s in ("q_proj", "k_proj", "v_proj", "o_proj"))
        for k in model.state_dict()
    ):
        raise ValueError("Unexpected attention weights")
    return dict(meta, attention_tensors=0, entropy=fingerprint(model, tok))


def dense_state(model: Any) -> dict[str, Any]:
    weights = {
        "model.embed_tokens.weight": model.embedding,
        "lm_head.weight": model.unembedding,
        "model.norm.weight": model.final_norm,
    }
    for i, b in enumerate(model.blocks):
        prefix = f"model.layers.{i}."
        weights[prefix + "input_layernorm.weight"] = b.input_norm
        weights[prefix + "post_attention_layernorm.weight"] = b.post_norm
        for name, w in zip(("gate", "up", "down"), b.shared, strict=True):
            weights[prefix + f"mlp.{name}_proj.weight"] = w
        for name, w in zip("qkvo", b.attention, strict=True):
            # Interleaved rotary pairs in the printer become split halves in HF.
            if name in "qk":
                w = torch.cat((w[:, ::2], w[:, 1::2]), 1)
            value = w.flatten(0, 1)
            key = prefix + f"self_attn.{name}_proj."
            weights[key + "weight"] = value.T if name == "o" else value
            if name != "o":
                weights[key + "bias"] = value.new_zeros(len(value))
    return weights


def export(model: Any, path: Path, sparse: bool) -> int:
    cfg = Qwen2Config(
        hidden_size=WIDTH,
        intermediate_size=HIDDEN,
        num_hidden_layers=model.spec.layers,
        num_attention_heads=HEADS,
        num_key_value_heads=GROUPS,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        vocab_size=VOCAB,
        max_position_embeddings=16384,
        tie_word_embeddings=False,
        bos_token_id=151643,
        eos_token_id=151645,
        torch_dtype="bfloat16",
    )
    if sparse:
        for key, value in model.checkpoint_config().items():
            setattr(cfg, key, value)
        cfg.save_pretrained(path)
        state = {k: v.bfloat16().contiguous() for k, v in model.tensors().items()}
        save_file(state, str(path / "model.safetensors"), metadata={"format": "pt"})
    else:
        with torch.device("cuda"):
            hf = Qwen2ForCausalLM(cfg)
        state = dense_state(model)
        hf.load_state_dict(state, assign=True, strict=True)
        ids = torch.tensor([2, 101, 33, 79, 12, 151643], device="cuda")
        ref = model(ids)
        pred = hf(ids[None], use_cache=False).logits[0]
        diff = (ref - pred).norm() / ref.norm()
        print("relative logit difference", float(diff), flush=True)
        if not torch.isfinite(diff) or diff > 0.01:
            raise ValueError("Layout drift")
        hf.bfloat16().save_pretrained(path, safe_serialization=True)
    for src in (ROOT / "tokenizer").iterdir():
        shutil.copyfile(src, path / src.name)
    return sum(x.numel() for x in state.values())


def run(name: str) -> None:
    kind, arg = name.split("-")
    sparse = kind != "dense"
    depth = 16 if kind in {"mamba", "condition"} else int(arg)
    path = ROOT / "models" / name
    path.mkdir(parents=True, exist_ok=True)
    source = target(arg) if kind == "mamba" else None
    torch.manual_seed(51)
    spec = UltraCircuitArchitectureSpec(
        layers=depth,
        d_model=WIDTH,
        side=4,
        r_atom=16,
        k=2,
        mlp_only_layers=tuple(range(0, depth, 2 if sparse else 1)),
    )
    printer = (
        ClosedLoopFromScratchModelPrinter(spec, VOCAB, HEADS, GROUPS, HIDDEN)
        .cuda()
        .eval()
    )
    contrast = None
    if kind == "condition":
        contrast = json.loads((ROOT / "conditioning.json").read_bytes())
        vectors = contrast["vectors"]
        z = torch.tensor(vectors["pareto" if arg == "mean" else arg], device="cuda")
        mean = torch.tensor(vectors["mean"], device="cuda")
        mode = (
            "constant_mean_fingerprint" if arg == "mean" else "pure_neural_bottleneck"
        )
        result = printer(z, mode=mode, mean=mean)
    elif source:
        z = torch.tensor(source["entropy"], device="cuda")
        z = (z - z.mean()) / z.std().clamp_min(1e-6)
        mode = "cross_species_blind_holdout"
        result = printer(
            z, mode=mode, species="ssm_recurrent", target_lineage=source["component"]
        )
    else:
        mode = "blank_init_floor"
        result = printer(torch.zeros(128, device="cuda"), mode=mode)
    n = export(result, path, sparse)
    receipt = dict(
        name=name,
        mode=mode,
        depth=depth,
        parameters=n,
        config=result.checkpoint_config(),
        target=source,
        donors=[],
        sgd_tokens=0,
        base_checkpoint=None,
        trained_hypernetwork=False,
    )
    if contrast:
        receipt["contrast"] = contrast
    if source:
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        ent = []
        for text in probes():
            ids = tok(text, return_tensors="pt").input_ids[0].cuda()
            logits = result(ids)[-1].float()
            ent.append(float(-(logits.softmax(0) * logits.log_softmax(0)).sum()))
        receipt["printer_entropy"] = ent
    receipt["sha256"] = {
        f.name: hashlib.file_digest(f.open("rb"), "sha256").hexdigest()
        for f in sorted(path.iterdir())
        if f.name != "print.json"
    }
    (path / "print.json").write_text(
        json.dumps(receipt, sort_keys=True, allow_nan=False)
    )
    print(name, n, receipt["sha256"]["model.safetensors"], flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        run(sys.argv[1])
