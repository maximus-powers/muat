"""Export a fingerprint-only print or a scoped circuit for native evaluation."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from transformers import Qwen2Config
from weight_decoding.from_scratch_model_printer import PrintedModel
from charts import D, H, V, spec
from corpus import digest
from design import design, RETRIEVAL
from metrics import Row, canonical, check, sha
from train import ROOT, make, encode, network


def export(model: Any, dest: Path) -> int:
    cfg = Qwen2Config(
        hidden_size=D,
        intermediate_size=H,
        num_hidden_layers=model.spec.layers,
        num_attention_heads=1,
        num_key_value_heads=1,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        vocab_size=V,
        max_position_embeddings=16384,
        tie_word_embeddings=False,
        bos_token_id=151643,
        eos_token_id=151645,
        torch_dtype="bfloat16",
    )
    for k, v in model.checkpoint_config().items():
        setattr(cfg, k, v)
    cfg.save_pretrained(dest)
    state = {k: v.bfloat16().contiguous() for k, v in model.tensors().items()}
    check(
        all(torch.isfinite(t).all().item() for t in state.values()), "Nonfinite print"
    )
    save_file(state, str(dest / "model.safetensors"), metadata={"format": "pt"})
    for src in (ROOT / "tokenizer").iterdir():
        shutil.copyfile(src, dest / src.name)
    return sum(t.numel() for t in state.values())


def decoded(name: str) -> tuple[Any, Any, Any, Row]:
    params = design(name)
    n = params["corpus"]
    path = ROOT / "fits" / f"decoder-{n}.safetensors"
    fit = json.loads(path.with_suffix(".json").read_bytes())
    net, record = network(n)
    check(
        digest(path) == fit["sha256"] and fit["hyper"] == record["checkpoint"],
        "Decoder binding",
    )
    printer = make().eval()
    printer.load_state_dict(load_file(str(path)), strict=True)
    k = params["depth"]
    printer.spec = spec(k)
    # Depth resampling uses the same cell centers as transport.
    order = torch.tensor(
        [((2 * i + 1) * 96) // (2 * k) for i in range(k)], device="cuda"
    )
    printer.depth = torch.nn.Embedding.from_pretrained(printer.depth.weight[order])
    target = params["target"]
    meta: Row = dict(decoder=fit["sha256"], hyper=fit["hyper"])
    if name.startswith("blind-"):
        source = json.loads(
            (ROOT / "models" / ("mamba-" + target) / "print.json").read_bytes()
        )["target"]
        check(
            source["attention_tensors"] == 0
            and all(a["component"] != source["component"] for a in fit["anchors"]),
            "Target lineage",
        )
        z = torch.tensor(source["entropy"], device="cuda")
        z = (z - z.mean()) / z.std().clamp_min(1e-6)
        meta["blind"] = source
    else:
        z = torch.tensor(
            json.loads((ROOT / "conditioning.json").read_bytes())["vectors"][target],
            device="cuda",
        )
    meta["input"] = sha(canonical(z.tolist()))
    return printer, net, encode(net, z), meta


def run(name: str) -> None:
    torch.manual_seed(51)
    params = design(name)
    dest = ROOT / "models" / name
    dest.mkdir(parents=True, exist_ok=True)
    check(not (dest / "print.json").exists(), "Existing print")
    if name == "matched-blank":
        printer = make().eval()
        printer.spec = spec(16)
        model = printer(torch.zeros(128, device="cuda"), mode="blank_init_floor")
        meta: Row = {}
    elif name in ("ghn3", "pdiff", "naive-average"):
        from comparison import baseline

        with torch.inference_mode(False):
            model, meta = baseline(name)
    else:
        printer, net, z, meta = decoded(name)
        if name in RETRIEVAL:
            from stream import circuit

            model = circuit(printer, net, z, params, meta)
        else:
            model = printer(
                z,
                mode=params["mode"],
                mean=z if name == "neural-mean" else None,
                species="ssm_recurrent" if "blind" in meta else "causal_text_llm",
                target_lineage=meta.get("blind", {}).get("component", ""),
            )
    check(isinstance(model, PrintedModel), "Expected whole print")
    tokens = torch.arange(200, 328, device="cuda")
    variances = []
    for d in (0, params["depth"] // 2, params["depth"]):
        states, _ = model.wires(tokens, d)
        variances.append(float(states.float().var(0).mean()))
    count = export(model, dest)
    hashes = {
        f.name: digest(f)
        for f in dest.iterdir()
        if f.is_file() and f.name != "print.json"
    }
    row = dict(
        name=name,
        design=params,
        parameters=count,
        sha256=hashes,
        details=meta,
        variance=variances,
        base_checkpoint=None,
        sgd_tokens=0,
    )
    (dest / "print.json").write_bytes(canonical(row))
    print(name, hashes["model.safetensors"], count, variances, flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        run(sys.argv[1])
