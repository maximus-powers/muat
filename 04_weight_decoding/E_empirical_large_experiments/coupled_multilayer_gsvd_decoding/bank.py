"""Cached shared-prefix forwards and terminal-token sensitivity sketches."""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn

from protocol import (
    CLAIM,
    DONORS,
    PINS,
    RECEIVERS,
    ROOT,
    STATE,
    bench,
    models,
    prefixes,
)


def vocabulary() -> dict[str, list[int]]:
    tokenizers = {}
    for name, (repo, rev) in PINS.items():
        tokenizers[name] = models.AutoTokenizer.from_pretrained(
            repo, revision=rev, local_files_only=True, trust_remote_code=False
        )
    tok = tokenizers["small"]
    strings = [
        tok.decode([i], clean_up_tokenization_spaces=False)
        for i in range(len(tok))
        if i not in tok.all_special_ids
    ]
    strings = sorted(
        {s for s in strings if s.strip() and s.isprintable() and "\ufffd" not in s},
        key=bench.digest,
    )
    ids: dict[str, list[int]] = {name: [] for name in tokenizers}
    shared = []
    for s in strings:
        match = {}
        for name, tok in tokenizers.items():
            code = tok.encode(s, add_special_tokens=False)
            if (
                len(code) != 1
                or code[0] in tok.all_special_ids
                or tok.decode(code, clean_up_tokenization_spaces=False) != s
            ):
                break
            match[name] = code[0]
        if len(match) == len(ids):
            shared.append(s)
            for name, entries in ids.items():
                entries.append(match[name])
            if len(shared) == 4096:
                break
    if len(shared) != 4096:
        raise ValueError(len(shared))
    (ROOT / "lexicon.json").write_text(json.dumps(shared, ensure_ascii=True) + "\n")
    return ids


def candidates(net: Any) -> dict[str, nn.Linear]:
    layers = net.model.layers
    result = {}
    for j in (len(layers) // 2, len(layers) - 2, len(layers) - 1):
        for path in (
            "mlp.up_proj",
            "mlp.down_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
        ):
            name = f"model.layers.{j}.{path}"
            result[name] = net.get_submodule(name)
    return result


def tap(
    inputs: dict[str, Tensor], outputs: dict[str, Tensor], name: str
) -> Callable[..., None]:
    def collect(module: nn.Module, args: tuple[Tensor, ...], out: Tensor) -> None:
        inputs[name] = args[0].detach()
        outputs[name] = out

    return collect


def collect(
    name: str, ids: list[int], pilot: bool = False, shuffle: bool = False
) -> None:
    receiver = name in RECEIVERS
    tok, net = models.load(name)
    index = torch.tensor(ids, device="cuda")
    head = net.lm_head.weight[index]
    sites = candidates(net) if receiver else {}
    inputs: dict[str, Tensor] = {}
    outputs: dict[str, Tensor] = {}
    rng = torch.Generator().manual_seed(379)
    cols = {
        k: torch.randperm(layer.in_features, generator=rng)[:192].cuda()
        for k, layer in sites.items()
    }
    handles = [
        layer.register_forward_hook(tap(inputs, outputs, k))
        for k, layer in sites.items()
    ]
    tensors: dict[str, Tensor] = {}
    if receiver:
        donors = {
            d: load_file(STATE / f"{d}_bank.safetensors")["clr"] for d in set(DONORS)
        }
        for k in sites:
            tensors["col." + k] = cols[k].cpu()
        anchor: dict[str, list[Tensor]] = {k: [] for k in sites}
        with torch.no_grad():
            for b in models.batches(tok, None):
                models.hidden(net, b)
                for k in sites:
                    anchor[k].append(inputs[k][b.row, b.pos][:, cols[k]].cpu())
        for k in sites:
            tensors["anchor." + k] = torch.cat(anchor[k])
    count = 4 if pilot else 256

    def store(key: str, i: int, x: Tensor) -> None:
        if key not in tensors:
            tensors[key] = torch.empty((256, count, x.size(-1)), dtype=x.dtype)
        tensors[key][:, i].copy_(x.detach().cpu())

    for i, prompt in enumerate(prefixes()[:count]):
        prefix = tok.encode(prompt, add_special_tokens=False)
        branch_ids = random.Random(4800 + i).sample(range(4096), 256)
        branches = index[branch_ids, None]
        with torch.no_grad():
            cache = net.model(
                torch.tensor([prefix], device="cuda"), use_cache=True
            ).past_key_values
            cache.batch_repeat_interleave(256)
        with torch.set_grad_enabled(receiver):
            emb = net.model.embed_tokens(branches).detach().requires_grad_(receiver)
            h = net.model(
                inputs_embeds=emb, past_key_values=cache, use_cache=True
            ).last_hidden_state[:, 0]
            logits = (h @ head.T).float()
            clr = logits - logits.mean(1, keepdim=True)
            if i == 0:
                with torch.no_grad():
                    joined = net.model(
                        torch.tensor([prefix + [int(branches[0, 0])]], device="cuda"),
                        use_cache=False,
                    ).last_hidden_state[0, -1]
                    similarity = torch.nn.functional.cosine_similarity(
                        joined.float(), h[0].float(), dim=0
                    )
                    print(name, "prefix cosine", float(similarity), flush=True)
                    if similarity < 0.99:
                        raise ValueError("Prefix mismatch")
                if receiver:
                    emb = net.model.embed_tokens(branches).detach().requires_grad_(True)
                    cache = net.model(
                        torch.tensor([prefix], device="cuda"), use_cache=True
                    ).past_key_values
                    cache.batch_repeat_interleave(256)
                    h = net.model(
                        inputs_embeds=emb, past_key_values=cache, use_cache=True
                    ).last_hidden_state[:, 0]
                    logits = (h @ head.T).float()
                    clr = logits - logits.mean(1, keepdim=True)
            store("clr", i, clr)
            if receiver and not shuffle:
                store("hidden", i, h)
            if receiver:
                j = (i + 73) % 256 if shuffle else i
                residual = donors[DONORS[j % 4]][:, j].cuda() - clr
                # Negative gradient for each example (branches are independent).
                grad = torch.autograd.grad(
                    clr, list(outputs.values()), grad_outputs=residual.detach()
                )
                for k, g in zip(outputs, grad, strict=True):
                    store("x." + k, i, inputs[k][:, 0, cols[k]])
                    store("gradient." + k, i, g[:, 0])
        if i % 64 == 63:
            print(name, i + 1, flush=True)
    for handle in handles:
        handle.remove()
    if not pilot:
        suffix = "shuffled" if shuffle else "bank"
        save_file(tensors, STATE / f"{name}_{suffix}.safetensors")


if __name__ == "__main__":
    if CLAIM.exists() or (ROOT / "results/manifest.json").exists():
        raise PermissionError
    ids = vocabulary()
    save_file(
        {k: torch.tensor(v) for k, v in ids.items()}, STATE / "indices.safetensors"
    )
    for name in dict.fromkeys((*DONORS, *RECEIVERS)):
        if not (STATE / f"{name}_bank.safetensors").exists():
            collect(name, ids[name], pilot=True)
            collect(name, ids[name])
        if name in RECEIVERS and not (STATE / f"{name}_shuffled.safetensors").exists():
            collect(name, ids[name], shuffle=True)
