"""Compare the complete task batch with a direct, untaped student reference."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import torch
from torch import Tensor
from weight_decoding.from_scratch_heads import ARMS, FromScratchDecoder
from weight_decoding.rematerialized_sharding import rematerialized_sharded_step


def snapshot(model, loss: Tensor, optimizer) -> dict[str, Tensor]:
    tensors = {"loss": loss}
    for name, p in model.named_parameters():
        if p.grad is None:
            raise AssertionError(f"No gradient for {name}")
        tensors["grad." + name] = p.grad
        tensors["updated." + name] = p.detach()
        for k, v in optimizer.state[p].items():
            tensors[k + "." + name] = v
    return {k: t.detach().cpu().clone() for k, t in tensors.items()}


def compare(device: str, dtype: torch.dtype) -> dict:
    def step(replay: bool):
        torch.manual_seed(20261215)
        model = FromScratchDecoder(ARMS[1], host=True).place(device, dtype)
        x = torch.randn(8, 256, 3, 16, 16, dtype=dtype).to(device)
        logp = (torch.randn(8, 256, 10, dtype=dtype) / 2).log_softmax(-1).to(device)

        def objective(logits, _):
            return (
                (4 * logp.exp() * (logp - (logits / 2).log_softmax(-1))).sum(-1).mean()
            )

        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, foreach=False)
        if replay:
            loss = rematerialized_sharded_step(
                (x, logp), model.graph("Conv5-ResidualSkip"), objective, optimizer
            )
        else:
            loss = objective(model(x, logp, "Conv5-ResidualSkip"), None)
            loss.backward()
            optimizer.step()
        return snapshot(model, loss, optimizer)

    direct = step(False)
    replay = step(True)
    rtol, atol = (0, 1e-11) if device == "cpu" else (1e-5, 1e-6)
    report = {}
    for key, a in direct.items():
        b = replay[key]
        finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
        report[key] = {
            "finite": finite,
            "max_abs_diff": float((a - b).abs().max()) if finite else None,
            "equal": torch.equal(a, b),
            "byte_equal": a.numpy().tobytes() == b.numpy().tobytes(),
            "passed": finite and torch.allclose(a, b, rtol=rtol, atol=atol),
        }
    passed = all(row["passed"] for row in report.values())
    return {
        "device": device,
        "dtype": str(dtype),
        "batch": 8,
        "probes": 256,
        "architecture": "Conv5-ResidualSkip",
        "arm": ARMS[1],
        "rtol": rtol,
        "atol": atol,
        "tensors": report,
        "passed": passed,
    }


def main():
    dest = Path(os.environ["MUAT_RUN"])
    result = {
        "protocol_v2_sha256": os.environ["MUAT_PROTOCOL_SHA256"],
        "torch": torch.__version__,
    }
    for device, dtype in (("cpu", torch.float64), ("mps", torch.float32)):
        data = compare(device, dtype)
        result[device] = data
        failed = [k for k, v in data["tensors"].items() if not v["passed"]]
        print(
            device,
            "checked",
            len(data["tensors"]),
            "failures",
            failed,
            "max abs",
            max((v["max_abs_diff"] or 0) for v in data["tensors"].values()),
        )
        payload = json.dumps(result, sort_keys=True, indent=2, allow_nan=False).encode()
        tmp = dest / "gate.tmp"
        tmp.write_bytes(payload)
        tmp.replace(dest / "replay.json")
        print(hashlib.sha256(payload).hexdigest())
        if failed:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
