"""Partitioned inference on independently prepared, precommitted confirmation inputs."""

from __future__ import annotations
import json
import sys
from pathlib import Path
import torch
from safetensors.torch import load
from learn import data, batch, svd, retrieve
from weight_decoding.omnimodal_hypernetwork import OmniModalUniversalHypernetwork
from safetensors.torch import load_file
from metrics import ARMS, MODES, SEEDS, Row, need, pack, sha
from prepare import ROOT


def evaluate(index: int, pin: str) -> Row:
    raw = Path("/audit/targets.safetensors").read_bytes()
    need(0 <= index < 12 and sha(raw) == pin, "target commitment")
    targets = load(raw)
    development = {
        sha(pack(r[2])) for r in json.loads((ROOT / "identities.json").read_bytes())
    }
    output: Row = dict(partition=index, count=0, panels={})
    for k, width in enumerate((2, 128, 2, 1024)):
        x = targets[f"x{k}"]
        y = targets[f"y{k}"]
        src = targets[f"src{k}"]
        dst = targets[f"dst{k}"]
        ids = targets[f"lineage{k}"]
        n = len(x)
        need(
            n > 0
            and (k != 0 or n == 22550)
            and x.shape == (n, 128)
            and y.shape == (n, width)
            and src.shape == dst.shape == (n,)
            and ids.shape == (n, 32)
            and ids.dtype == torch.uint8,
            "case dimensions",
        )
        need(
            all(bytes(r).hex() not in development for r in ids.tolist()),
            "development lineage",
        )
        need(
            bool(torch.isfinite(x).all() and torch.isfinite(y).all()),
            "nonfinite targets",
        )
        part = torch.arange(index, n, 12)
        if k == 0:
            output["count"] = len(part)
        if not len(part):
            continue
        inputs = [
            x[part].cuda(),
            src[part].cuda(),
            dst[part].cuda(),
            torch.full_like(src[part], k).cuda(),
        ]
        truth = y[part].double().cuda()
        panel: Row = dict(
            n=len(part),
            sum=truth.sum(0).tolist(),
            ss=float(truth.square().sum()),
            arms={},
        )
        for i, name in enumerate(ARMS):
            d, _, _, _ = data(i)
            if i < 6:
                predictions = []
                for seed in SEEDS:
                    torch.manual_seed(seed + index)
                    net = OmniModalUniversalHypernetwork(16, 8, 2).cuda().eval()
                    net.load_state_dict(
                        load_file(str(ROOT / "checkpoints" / f"{i}-{seed}.safetensors"))
                    )
                    rows = []
                    for j, start in enumerate(range(0, len(part), 256)):
                        order = (
                            torch.randperm(7, device="cuda")
                            if i == 5
                            else torch.arange(7, device="cuda")
                        )
                        args = [a[start : start + 256] for a in inputs]
                        rows.append(
                            batch(
                                net,
                                args[0],
                                args[1],
                                args[2],
                                args[3],
                                d["sk"][j % 15],
                                d["ops"][j % 15],
                                MODES[i],
                                order,
                            )[:, :width]
                        )
                    predictions.append(torch.cat(rows))
                pred = torch.stack(predictions).mean(0)
            else:
                t = d["sets"][k]
                query = torch.arange(len(part), device="cuda") + len(t["x"])
                for key, item in zip(("x", "src", "dst", "task"), inputs, strict=True):
                    t[key] = torch.cat([t[key], item])
                pred = retrieve(t, query, d, 0) if k == 3 else svd(t, query)
            pred = pred.double() * (10, 1 / 30, 10, 0.1)[k]
            panel["arms"][name] = dict(
                sse=float((truth - pred).square().sum()),
                cosine_sum=float(
                    torch.nn.functional.cosine_similarity(pred, truth).sum()
                ),
            )
        output["panels"][str(k)] = panel
    return output


if __name__ == "__main__":
    with torch.no_grad():
        print(pack(evaluate(int(sys.argv[1]), sys.argv[2])).decode())
