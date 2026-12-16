"""One checkpoint at a time. Keep weights in memory and save only emissions."""

from __future__ import annotations

import gc
import hashlib
import json
from typing import Any

import torch
from safetensors.torch import load, save_file
from torch import Tensor

from methods import byte_scores
from problems import Item, anchors, development
from resources import CLAIM, PINS, STATE, device_lock, digest, disk, tokenizer, write


def load_model(key: str) -> Any:
    """Called under the device lock. Check the pinned LFS digest before loading."""
    import httpx
    from huggingface_hub import get_hf_file_metadata, hf_hub_url
    from transformers import AutoConfig, AutoModelForCausalLM

    repo, rev = PINS[key]
    config = AutoConfig.from_pretrained(repo, revision=rev, local_files_only=True)
    url = hf_hub_url(repo, "model.safetensors", revision=rev)
    meta = get_hf_file_metadata(url)
    with (
        httpx.Client(follow_redirects=True, timeout=180) as client,
        client.stream("GET", url) as r,
    ):
        r.raise_for_status()
        data = b"".join(r.iter_bytes(4 * 1024**2))
    if len(data) != meta.size or hashlib.sha256(data).hexdigest() != meta.etag:
        raise ValueError("Weight digest mismatch")
    weights = load(data)
    del data
    with torch.device("meta"):
        factory: Any = AutoModelForCausalLM
        net = factory.from_config(config, dtype=torch.bfloat16)
    if config.tie_word_embeddings and "lm_head.weight" not in weights:
        weights["lm_head.weight"] = weights["model.embed_tokens.weight"]
    net.load_state_dict(weights, strict=True, assign=True)
    net.tie_weights()
    # Recreate nonpersistent rotary buffers on a real device.
    net.model.rotary_emb = type(net.model.rotary_emb)(config)
    return net.eval().to(device="mps:0", dtype=torch.bfloat16)


def encode(
    key: str, items: list[Item], final: bool
) -> tuple[list[list[int]], list[list[int]], list[list[int]], Tensor, str]:
    tok = tokenizer(key)
    lex = json.loads((STATE / "lexicon.json").read_text())
    ids = lex["ids"][key]
    prompts = []
    branches = []
    for item in items:
        prefix = tok.encode(item.prompt, add_special_tokens=False)
        for text in item.choices:
            seq = tok.encode(item.prompt + text, add_special_tokens=False)
            if (
                seq[: len(prefix)] != prefix
                or tok.decode(seq, clean_up_tokenization_spaces=False)
                != item.prompt + text
            ):
                raise ValueError("Invalid continuation boundary")
            prompts.append(prefix)
            branches.append(seq[len(prefix) :])
    general = (
        [tok.encode(p, add_special_tokens=False) for p in anchors()]
        if key == "small" and not final
        else []
    )
    if key == "small":
        # A fixed alphabet, including literal numerals unseen in a particular split.
        alphabet = set(tok.encode("0123456789", add_special_tokens=False))
        fit_branches = branches if final else branches[4 * 192 : 4 * 448]
        alphabet.update(t for seq in fit_branches for t in seq)
        if final:
            from safetensors.torch import load_file

            ids = load_file(STATE / "small.safetensors")["ids"].tolist()
            if not alphabet.issubset(ids):
                raise ValueError("Unknown output row")
        else:
            ids = ids + sorted(alphabet.difference(ids))
    payload = [PINS[key], prompts, branches, general, ids]
    return (
        prompts,
        branches,
        general,
        torch.tensor(ids),
        hashlib.sha256(json.dumps(payload).encode()).hexdigest(),
    )


def features(net: Any, prefixes: list[list[int]], suffixes: list[list[int]]) -> Tensor:
    seq = [p + s[:-1] for p, s in zip(prefixes, suffixes, strict=True)]
    order = sorted(range(len(seq)), key=lambda i: len(seq[i]))
    result: list[Tensor] = []
    for start in range(0, len(order), 32):
        group = order[start : start + 32]
        width = max(len(seq[i]) for i in group)
        x = torch.tensor(
            [seq[i] + [0] * (width - len(seq[i])) for i in group], device="mps:0"
        )
        hidden = net.model(input_ids=x, use_cache=False).last_hidden_state.cpu()
        result.extend(
            hidden[j, len(prefixes[i]) - 1 : len(seq[i])].clone()
            for j, i in enumerate(group)
        )
    return torch.cat([v for _, v in sorted(zip(order, result, strict=True))])


def project(
    h: Tensor, head: Tensor, y: Tensor, ids: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    norm = []
    truth = []
    for start in range(0, len(h), 256):
        group = slice(start, start + 256)
        z = h[group].to("mps:0").float() @ head.T
        truth.append(z.gather(1, y[group, None].to(z.device)).flatten().cpu())
        if ids is not None:
            z.index_fill_(1, ids.to(z.device), -torch.inf)
        norm.append(z.logsumexp(1).cpu())
    return torch.cat(norm), torch.cat(truth)


def emit(net: Any, key: str, items: list[Item], final: bool) -> dict[str, Tensor]:
    prompts, branches, general, ids, _ = encode(key, items, final)
    h = features(net, prompts, branches)
    lengths = torch.tensor(list(map(len, branches)))
    sizes = torch.tensor([len(c.encode()) for p in items for c in p.choices])
    y = torch.tensor([t for s in branches for t in s])
    head = net.lm_head.weight.float()
    selected = head.index_select(0, ids.to(head.device)).cpu().bfloat16()
    starts = (lengths.cumsum(0) - lengths)[::4]
    out = {"logits": h[starts].float() @ selected[:4096].float().T}
    if key == "small":
        tail, _ = project(h, head, y, ids)
        out.update(
            hidden=h,
            head=selected,
            ids=ids,
            lengths=lengths,
            sizes=sizes,
            tokens=y,
            tail=tail,
            starts=starts.contiguous(),
        )
        from methods import folded_scores

        out["scores"] = folded_scores(out, selected)
        if general:
            a = features(net, [s[:1] for s in general], [s[1:] for s in general])
            labels = torch.tensor([t for s in general for t in s[1:]])
            other, truth = project(a, head, labels, ids)
            out.update(anchor=a, other=other, truth=truth, labels=labels)
    else:
        norm, truth = project(h, head, y)
        out["scores"] = byte_scores(truth - norm, lengths, sizes)
    return out


def stream(items: list[Item], *, final: bool = False) -> None:
    if final != CLAIM.is_file() or (not final and items != development()):
        raise PermissionError("Claim or input mismatch")
    torch.set_num_threads(4)
    dest = STATE / "final" if final else STATE
    dest.mkdir(exist_ok=True)
    for key in PINS:
        path = dest / f"{key}.safetensors"
        receipt = dest / f"{key}.json"
        *_, fingerprint = encode(key, items, final)
        if path.exists() and receipt.exists():
            old = json.loads(receipt.read_text())
            if old["inputs"] == fingerprint and old["sha256"] == digest(path):
                continue
            raise ValueError("Stale capture")
        print("Waiting for device", key, flush=True)
        with device_lock(), torch.inference_mode():
            before = disk(200 * 1024**2)
            print("Loading", key, before, flush=True)
            net = None
            try:
                net = load_model(key)
                captured = emit(net, key, items, final)
                if not all(torch.isfinite(t).all() for t in captured.values()):
                    raise ArithmeticError(key)
                save_file(captured, path)
                torch.mps.synchronize()
            finally:
                del net
                gc.collect()
                torch.mps.empty_cache()
            after = disk()
            print("Released", key, after, flush=True)
        write(
            receipt,
            {
                "inputs": fingerprint,
                "sha256": digest(path),
                "rows": len(items),
                "device": "mps:0",
                "free_before": before,
                "free_after": after,
            },
        )


if __name__ == "__main__":
    stream(development())
