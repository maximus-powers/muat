"""Single-model MPS capture with explicit eviction and compact CPU readout state."""

from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file
from torch import Tensor

from problems import Item, anchors, development
from resources import (
    CACHE,
    CLAIM,
    PINS,
    STATE,
    device_lock,
    digest,
    disk,
    tokenizer,
    write,
)


def evict(snapshot: Path) -> None:
    blobs = snapshot.parents[1] / "blobs"
    for link in snapshot.glob("*.safetensors"):
        blob = link.resolve()
        if link.is_symlink() and blob.parent == blobs:
            link.unlink()
            blob.unlink(missing_ok=True)
        elif link.is_file() and not link.is_symlink():
            link.unlink()


def features(net: Any, ids: list[list[int]], all_positions: bool = False) -> Tensor:
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    result = []
    for offset in range(0, len(ids), 16):
        group = [ids[i] for i in order[offset : offset + 16]]
        width = max(map(len, group))
        x = torch.tensor([s + [0] * (width - len(s)) for s in group], device="mps:0")
        h = net.model(input_ids=x, use_cache=False).last_hidden_state
        if all_positions:
            result.extend(
                [row[: len(s) - 1].cpu() for row, s in zip(h, group, strict=True)]
            )
        else:
            last = torch.tensor([len(s) - 1 for s in group], device=x.device)
            result.extend(
                h[torch.arange(len(group), device=x.device), last].cpu().unbind()
            )
    ordered = [v for _, v in sorted(zip(order, result, strict=True))]
    return torch.cat(ordered) if all_positions else torch.stack(ordered)


def emit(
    net: Any, key: str, idx: Tensor, prompts: list[list[int]], general: list[list[int]]
) -> dict[str, Tensor]:
    h = features(net, prompts)
    head = net.lm_head.weight
    if net.lm_head.bias is not None:
        raise ValueError("Expected bias-free output")
    selected = head.index_select(0, idx.to("mps:0")).cpu()
    # The shared readout uses FP32 accumulation from the native BF16 weights.
    out = {"logits": (h.to("mps:0").float() @ selected.to("mps:0").float().T).cpu()}
    if key == "small":
        out.update(hidden=h, head=selected)
        if general:
            a = features(net, general, True)
            y = torch.tensor([i for s in general for i in s[1:]])
            other = []
            correct = []
            full = head.float()
            for start in range(0, len(a), 128):
                logits = a[start : start + 128].to("mps:0").float() @ full.T
                correct.append(
                    logits.gather(1, y[start : start + 128, None].to("mps:0"))
                    .cpu()
                    .flatten()
                )
                logits.index_fill_(1, idx.to("mps:0"), -torch.inf)
                other.append(logits.logsumexp(1).cpu())
            out.update(
                anchor=a, other=torch.cat(other), truth=torch.cat(correct), labels=y
            )
    return out


def stream(items: list[Item], *, final: bool = False) -> None:
    from transformers import AutoModelForCausalLM

    if final != CLAIM.is_file():
        raise PermissionError("Claim mismatch")
    torch.set_num_threads(4)
    lex = json.loads((STATE / "lexicon.json").read_text())
    dest = STATE / "final" if final else STATE
    dest.mkdir(exist_ok=True)
    for key, (repo, revision) in PINS.items():
        path = dest / f"{key}.safetensors"
        receipt = dest / f"{key}.json"
        idx = torch.tensor(lex["ids"][key])
        tok = tokenizer(key)
        prompts = [tok.encode(p.prompt, add_special_tokens=False) for p in items]
        general = (
            [tok.encode(p, add_special_tokens=False) for p in anchors()]
            if key == "small" and not final
            else []
        )
        fingerprint = hashlib.sha256(
            json.dumps([repo, revision, prompts, general, idx.tolist()]).encode()
        ).hexdigest()
        if path.exists() and receipt.exists():
            old = json.loads(receipt.read_text())
            if old["inputs"] == fingerprint and old["sha256"] == digest(path):
                continue
            raise ValueError("Stale capture")
        for ids in prompts:
            for digit, t in enumerate(idx[:4].tolist()):
                if tok.decode(
                    ids + [t], clean_up_tokenization_spaces=False
                ) != tok.decode(ids, clean_up_tokenization_spaces=False) + str(digit):
                    raise ValueError("Continuation mismatch")
        snapshot = (
            CACHE
            / "hub"
            / ("models--" + repo.replace("/", "--"))
            / "snapshots"
            / revision
        )
        print("Waiting for device", key, flush=True)
        with device_lock(), torch.inference_mode():
            before = disk(4 * 1024**3)
            print("Loading", key, before, flush=True)
            if not torch.backends.mps.is_available():
                raise RuntimeError("MPS required")
            net = None
            try:
                loaded: Any = AutoModelForCausalLM.from_pretrained(
                    repo,
                    revision=revision,
                    trust_remote_code=False,
                    use_safetensors=True,
                    dtype=torch.bfloat16,
                )
                net = loaded.eval().to("mps:0")
                del loaded
                captured = emit(net, key, idx, prompts, general)
                if not torch.isfinite(captured["logits"]).all():
                    raise ArithmeticError(key)
                save_file(captured, path)
                torch.mps.synchronize()
            finally:
                del net
                gc.collect()
                torch.mps.empty_cache()
                evict(snapshot)
            after = disk()
            print("Evicted", key, after, flush=True)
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
