"""One serialized local-files-only measurement job. Each completed stage is durable."""

import gc
import json
import os
import time
from pathlib import Path

import soundfile as sf
import torch
from PIL import Image
from safetensors.torch import save_file
from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoModelForCausalLM,
    AutoTokenizer,
    WhisperFeatureExtractor,
    WhisperModel,
)

from adapters import run_lora, transfer
from bridges import fit_bridge, pool_audio
from fingerprints import OUT, code, compare
from routed import aligned_merge, record, relative, surgical, weights_hash
from stage import ROOT, sha


def read(p):
    return json.loads(p.read_text())


def checkpoint(name, obj):
    dest = OUT / (name + ".json")
    temp = dest.with_suffix(".part")
    temp.write_text(json.dumps(obj, allow_nan=False))
    temp.replace(dest)
    print("recorded", name, flush=True)


def timer():
    torch.cuda.synchronize()
    return time.monotonic()


def loader(key):
    model_cls = {"vision": AutoModel, "audio": WhisperModel, "text": AutoModel}.get(
        key, AutoModelForCausalLM
    )
    processor_cls = {
        "vision": AutoImageProcessor,
        "audio": WhisperFeatureExtractor,
    }.get(key, AutoTokenizer)
    args = {"local_files_only": True, "trust_remote_code": False}
    if key == "vision":
        args["use_fast"] = False
    proc = processor_cls.from_pretrained(str(ROOT / key), **args)
    if key not in ("vision", "audio", "text"):
        proc.padding_side = "left"
        proc.truncation_side = "left"
        if proc.pad_token_id is None:
            proc.pad_token = proc.eos_token
    start = timer()
    model = model_cls.from_pretrained(
        str(ROOT / key),
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=torch.bfloat16,
        use_safetensors=True,
        device_map={"": "cuda:0"},
        attn_implementation="eager",
    ).eval()
    return model, proc, timer() - start


def llm(model, tok, texts, capture=False):
    network = model.get_base_model() if hasattr(model, "peft_config") else model
    layer = network.model.layers[-1]
    result = []
    features = []
    native = []
    states = []
    logits = []

    def tap(m, args, out):
        features.append(args[0][:, -1].clone())
        native.append((out[0] if isinstance(out, tuple) else out)[:, -1].clone())
        if isinstance(out, tuple):
            logits.append(out[1].reshape(*args[0].shape[:2], -1)[:, -1].clone())

    handles = []
    if capture:
        handles = [
            layer.mlp.register_forward_hook(tap),
            network.model.norm.register_forward_pre_hook(
                lambda m, a: states.append(a[0][:, -1].clone())
            ),
        ]
    try:
        for i in range(0, len(texts), 8):
            inp = tok(texts[i : i + 8], return_tensors="pt", padding=True).to(
                model.device
            )
            assert inp.attention_mask[:, -1].all()
            h = network.model(**inp, use_cache=False).last_hidden_state
            result.append(h[:, -1].clone())
    finally:
        for h in handles:
            h.remove()
    if capture:
        return [
            torch.cat(v) if v else None
            for v in [result, features, native, states, logits]
        ]
    return torch.cat(result)


def media(model, proc, key, anchors, field="caption"):
    batches = []
    for i in range(0, 128, 8):
        if key == "audio":
            waves = [
                sf.read(ROOT / f"{k}.wav", dtype="float32")[0] for k in range(i, i + 8)
            ]
            out = pool_audio(model, proc, waves)
        elif key == "vision":
            images = [
                Image.open(ROOT / f"{k}.png").convert("RGB") for k in range(i, i + 8)
            ]
            inp = proc(images=images, return_tensors="pt").pixel_values.to(
                model.device, model.dtype
            )
            out = model(pixel_values=inp).last_hidden_state[:, 0]
        else:
            inp = proc(
                [a[field] for a in anchors[i : i + 8]],
                padding=True,
                return_tensors="pt",
            ).to(model.device)
            out = model(**inp).last_hidden_state[:, 0]
        batches.append(out.float().cpu())
    return torch.cat(batches)


def verify_block(key, model, tok, prompts, requests, protected, seed):
    layer = model.model.layers[-1].mlp
    base = weights_hash(model)
    _hidden, x, native, _, router = llm(model, tok, prompts, True)
    if router is not None:
        _, trace = record(layer, x)
        gap = trace["gap"] > 0.01
        ids = router.float().softmax(-1).topk(layer.top_k, dim=-1).indices
        mismatches = int((trace["ids"][gap] != ids[gap]).any(1).sum())
        err = relative(trace["output"], native)
        merge = aligned_merge(layer, x, trace, seed)
        for item in merge["rows"]:
            item["prompt"] = prompts[item["prompt"]]
        trace["token_index"] = torch.tensor(
            [len(tok.encode(t)) - 1 for t in prompts], device=x.device
        )
        trace["prompt_index"] = torch.arange(len(prompts), device=x.device)
        save_file(
            {k: v.contiguous() for k, v in trace.items()},
            ROOT / (key + "-trace.safetensors"),
        )
        counts = torch.bincount(ids.flatten(), minlength=len(layer.experts))
        checkpoint(
            key + "-routes",
            {
                "counts": counts.tolist(),
                "batch_union": int((counts > 0).sum()),
                "selected": layer.top_k,
                "relative_l2": err,
                "stable_rows": int(gap.sum()),
                "mismatches": mismatches,
                "valid_tokens": len(prompts),
                "pass_gate": err <= 0.01 and mismatches == 0,
                "merge": merge,
                "merge_pass": merge["aligned"] <= 0.01,
            },
        )
    texts = [r[k] for k in ["direct", "paraphrase"] for r in requests] + protected
    h, x, _, last, _ = llm(model, tok, texts, True)
    keys, _ = record(layer, x)
    selected = []
    for row in requests:
        tokens = tok.encode(row["target"], add_special_tokens=False)
        if len(tokens) != 1:
            raise ValueError((key, row, tokens))
        selected.append(dict(**row, target_id=tokens[0]))
    checkpoint(
        key + "-edit", surgical(key, model, tok, layer, keys, last, selected, base)
    )
    if key == "olmoe":
        checkpoint("transfer", transfer(model, tok, h[16:].float()))


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    torch.manual_seed(20261214)
    plan = read(OUT / "preregistration.json")
    assert sha(OUT / "preregistration.json") == os.environ["PREREG_SHA"]
    for name, digest in plan["code"].items():
        assert sha(Path(name)) == digest, name
    for name, digest in plan["artifacts"].items():
        assert sha(OUT / name) == digest
    for name, digest in (plan["media"] | plan["inputs"]).items():
        assert sha(ROOT / name) == digest
    anchors = read(ROOT / "anchors.json")["anchors"]
    texts = [r["caption"] for r in anchors]
    protected = [texts[i] for i in plan["panels"]["vision"]["protection"]]
    representations = {}
    metrics = {}

    def measure(key, model, tok, cold=None):
        def forward():
            return (
                media(model, tok, key, anchors)
                if key in ("vision", "audio", "text")
                else llm(model, tok, texts).float().cpu()
            )

        first = forward()
        start = timer()
        repeat = forward()
        seconds = timer() - start
        if key in ("vision", "audio", "text", "tiny"):
            save_file(
                {"responses": first.contiguous()},
                ROOT / (key + "-responses.safetensors"),
            )
        embedding = code(first)
        similarity = compare(embedding, code(repeat))
        params = sum(p.numel() for p in model.parameters())
        moe = key in ("olmoe", "qwen")
        active = params
        if moe:
            routed = sum(
                p.numel() for n, p in model.named_parameters() if ".experts." in n
            )
            active = (
                params
                - routed
                + routed * model.config.num_experts_per_tok // model.config.num_experts
            )
        adapter = key.startswith("lol_")
        if adapter:
            params = active = sum(
                p.numel()
                for n, p in model.named_parameters()
                if (".sourceA." if key == "lol_379" else ".sourceB.") in n
            )
        item = plan["models"][key]
        metrics[key] = {
            "name": item["repo"],
            "revision": item["revision"],
            "family": model.config.model_type,
            "parameters": params,
            "active": active,
            "modality": {"vision": "vision", "audio": "audio", "text": "text"}.get(
                key, "llm"
            ),
            "architecture": "Sparse MoE"
            if moe
            else "PEFT LoRA"
            if adapter
            else "Dense",
            "origin": "Gate 1",
            "cold_s": cold,
            "warm128_s": seconds,
            "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
            "resident_gib": torch.cuda.memory_allocated() / 2**30,
            "stored_bytes": sum(
                (ROOT / key / n).stat().st_size
                for n in item["files"]
                if n.endswith(".safetensors")
            ),
            "code": embedding.tolist(),
            "repeat_cosine": similarity,
            "pass_gate": similarity >= 0.999,
        }
        checkpoint("metrics", metrics)
        return first

    for key in ("tiny", "text", "vision", "audio", "base", "olmoe", "qwen"):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        print("load", key, flush=True)
        model, proc, cold = loader(key)
        first = measure(key, model, proc, cold)
        if key == "text":
            representations["vision"] = first
            representations["audio"] = media(model, proc, key, anchors, "audio_cue")
        if key in ("vision", "audio"):
            checkpoint(
                key + "-bridge",
                fit_bridge(
                    key, first, representations[key], anchors, plan["panels"][key]
                ),
            )
        if key in ("tiny", "olmoe", "qwen"):
            seed = 0
            if key != "tiny":
                path = ROOT / (key + ".seed")
                assert sha(path) == plan[key + "_seed_sha256"]
                seed = int(path.read_text())
            verify_block(
                key, model, proc, texts, plan["rules"]["requests"], protected, seed
            )
        if key == "base":
            checkpoint("lora", run_lora(model, proc, protected, measure))
        del model, proc
    checkpoint("completed", {"models": list(metrics)})


if __name__ == "__main__":
    main()
