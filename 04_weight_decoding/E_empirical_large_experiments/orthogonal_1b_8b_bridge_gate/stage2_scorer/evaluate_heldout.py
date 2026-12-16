"""Single attempt only. No endpoint operation precedes durable claim."""

from __future__ import annotations

import argparse
import gc
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import modal
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from torch import Tensor

from .. import content as c
from .. import decisions as d
from .. import panel
from .. import score_frozen as f
from ..paired import Row, replay

RETRIES = 0


def claim(
    lock: Path, digest: str, reserve: Callable[[], bool], commit: Callable[[], None]
) -> None:
    lock.parent.mkdir(parents=True, exist_ok=True)
    if lock.exists() or not reserve():
        raise PermissionError("Claim already spent")
    with lock.open("x") as handle:
        handle.write(digest + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.sync()
    commit()


def preflight(digest: str) -> d.Report:
    manifest = f.check()
    if digest != f.sha(f.BINDING) or RETRIES != 0:
        raise PermissionError("Binding mismatch")
    if any(
        p.exists()
        for p in (
            f.VECTORS,
            f.SUMMARY,
            f.LOCK,
            c.STATE / "hf/hub/models--Qwen--Qwen2.5-7B",
        )
    ):
        raise PermissionError("Claim, endpoint or results present")
    f.artifacts(manifest)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    return manifest


def capture(path: Path, items: list[panel.Item], alpha: float) -> tuple[Tensor, Tensor]:
    tok = c.tokenizer(path)
    net = c.load(path)
    data = c.collect(net, tok, c.lex_ids(tok), items)
    del net
    gc.collect()
    torch.cuda.empty_cache()
    return d.score(data, alpha), data["clr"]


def evaluate(digest: str) -> tuple[d.Report, list[Row]]:
    manifest = preflight(digest)
    volume = modal.Volume.from_name("muat-refinement-vol", create_if_missing=False)
    volume.hydrate()
    if Path("/vol").resolve().name != volume.object_id:
        raise PermissionError("Wrong volume")
    ledger = modal.Dict.from_name(
        "muat-refinement-unseal-claims", create_if_missing=True
    )
    claim(
        f.LOCK,
        digest,
        lambda: ledger.put(f.ROOT.name, digest, skip_if_exists=True),
        volume.commit,
    )
    if not f.LOCK.is_file() or f.LOCK.read_text().strip() != f.sha(f.BINDING):
        raise PermissionError("No bound claim")
    items = list(panel.load_split("heldout", allow_unsealed_heldout=True))
    if [[i.item_id, i.cluster_id] for i in items] != manifest["order"]:
        raise ValueError("Reserved order mismatch")
    alphas = manifest["alphas"]
    pairs = [capture(c.source(n), items, alphas[n]) for n in c.NAMES]
    x = torch.stack([v[0] for v in pairs], 1)
    features = torch.stack([v[1] for v in pairs]).mean(0)
    router = load_file(c.STATE / "router.safetensors")
    weights = router["weights"][d.assign(router, features)]
    pooled = d.mix(x, weights)
    merged, _ = capture(c.STATE / "merged", items, alphas[c.SMOL])
    params = manifest["flow"]
    flow = load_file(c.STATE / "flow.safetensors")
    g = d.assign(flow, pairs[d.LADDER[0]][1])
    cal = x[:, d.LADDER] / x.new_tensor(params["T"])[None, :, None]
    predictions = [
        d.forecast(cal, flow["enabled"][g], params["damping"], params["power"]),
        cal[:, 2],
        x[:, d.LADDER[2]],
    ]
    path = snapshot_download(
        c.BASE,
        revision=c.PINS["sealed"][c.BASE],
        cache_dir=c.STATE / "hf/hub",
        allow_patterns=[
            "config.json",
            "tokenizer.json",
            "model*.safetensors",
            "model.safetensors.index.json",
        ],
        max_workers=3,
    )
    endpoint, _ = capture(Path(path), items, alphas[c.NAMES[d.LADDER[2]]])
    y = d.labels(items)
    losses = torch.stack([d.kl(endpoint, v) for v in predictions], 1)
    nll = torch.stack([d.nll(v, y) for v in predictions], 1)
    return manifest, [
        dict(
            id=i.item_id,
            cluster=i.cluster_id,
            donors=(x[j].argmax(1) == y[j]).int().tolist(),
            router=int(pooled[j].argmax() == y[j]),
            merged=int(merged[j].argmax() == y[j]),
            kl=losses[j].tolist(),
            nll=nll[j].tolist(),
        )
        for j, i in enumerate(items)
    ]


def write(path: Path, data: Any) -> None:
    with path.open("x") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--claim-binding-sha256", required=True)
    digest = parser.parse_args().claim_binding_sha256
    m, rows = evaluate(digest)
    write(f.VECTORS, rows)
    result = replay(rows, m["small"], m["order"])
    write(
        f.SUMMARY,
        dict(binding=digest, vectors=f.sha(f.VECTORS), count=len(rows), results=result),
    )
    f.offline()
    os.sync()


if __name__ == "__main__":
    main()
