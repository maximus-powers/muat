"""Separate operator accounting from timed synthesis and GPU graph replay."""

from dataclasses import replace
from statistics import median
from typing import Any

import torch
from torch import Tensor
from torch.utils._python_dispatch import TorchDispatchMode

from .chunkings import RANK, Receiver
from .splits import Net


class Work(TorchDispatchMode):  # type: ignore[no-untyped-call]
    """Dense arithmetic estimate. Views, indexing and comparisons cost zero."""

    def __init__(self) -> None:
        super().__init__()  # type: ignore[no-untyped-call]
        self.flops = 0
        self.linear_systems = 0

    def __torch_dispatch__(
        self, func: Any, types: Any, args: Any = (), kwargs: Any = None
    ) -> Any:
        out = func(*args, **(kwargs or {}))
        name = func._schema.name.split("::")[-1]
        if name in {"mm", "bmm", "mv", "dot"}:
            self.flops += 2 * out.numel() * args[0].shape[-1]
        elif name in {"_linalg_solve_ex", "linalg_solve_ex", "linalg_solve"}:
            n = args[0].size(0)
            self.flops += round(2 * n**3 / 3) + 2 * n * args[1].numel()
            self.linear_systems += 1
        elif name in {
            "add",
            "sub",
            "rsub",
            "mul",
            "div",
            "pow",
            "sqrt",
            "neg",
            "abs",
            "tanh",
            "add_",
            "mul_",
            "div_",
            "sub_",
            "clamp_min",
        }:
            self.flops += out.numel()
        elif name in {"sum", "mean", "linalg_vector_norm", "_softmax"}:
            self.flops += args[0].numel() * {
                "_softmax": 5,
                "linalg_vector_norm": 2,
            }.get(name, 1)
        return out


def device_model(net: Receiver) -> Receiver:
    base = Net(net.base.read.cuda(), net.base.write.cuda()) if net.base else None
    return replace(
        net,
        blocks=net.blocks.cuda(),
        base=base,
        scaffold=net.scaffold.cuda(),
        head=net.head.cuda(),
        keys=net.keys.cuda(),
        gates=net.gates.cuda(),
    )


class Graph:
    """Keep graph addresses stable across subjects and only replace their values."""

    def __init__(self, net: Receiver, x: Tensor, merged: bool) -> None:
        self.net = device_model(net)
        self.x = x.cuda()
        a, b = self.net.parts()
        self.weight = a @ b if merged else None
        for _ in range(4):
            self.predict()
        self.graph = torch.cuda.CUDAGraph()
        torch.cuda.current_stream().synchronize()
        self.graph.capture_begin()
        self.result = self.predict()
        self.graph.capture_end()

    def predict(self) -> Tensor:
        if self.weight is None:
            return self.net(self.x)
        y = self.x @ self.weight
        return y + self.net.base(self.x) if self.net.base else y

    def time(self, net: Receiver, x: Tensor) -> float:
        self.x.copy_(x)
        for dst, src in (
            (self.net.blocks, net.blocks),
            (self.net.scaffold, net.scaffold),
            (self.net.head, net.head),
            (self.net.keys, net.keys),
            (self.net.gates, net.gates),
        ):
            dst.copy_(src)
        if self.net.base and net.base:
            self.net.base.read.copy_(net.base.read)
            self.net.base.write.copy_(net.base.write)
        if self.weight is not None:
            a, b = self.net.parts()
            self.weight.copy_(a @ b)
        for _ in range(4):
            self.graph.replay()
        torch.cuda.current_stream().synchronize()
        torch.testing.assert_close(self.result.cpu(), net(x), rtol=0.0001, atol=0.00005)
        times = []
        for _ in range(5):
            start = torch.cuda.Event(enable_timing=True)  # type: ignore[no-untyped-call]
            end = torch.cuda.Event(enable_timing=True)  # type: ignore[no-untyped-call]
            start.record()
            for _ in range(32):
                self.graph.replay()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end) * 1000 / 32)
        return float(median(times))


GRAPHS: dict[tuple[str, bool, bool], Graph] = {}


def latency(
    net: Receiver, queries: Tensor, stream: torch.cuda.Stream
) -> dict[str, float]:
    us = []
    with torch.cuda.stream(stream):
        for merged in [False, True] if net.kind == RANK else [False]:
            key = (net.kind, net.base is not None, merged)
            if key not in GRAPHS:
                GRAPHS[key] = Graph(net, queries, merged)
            us.append(GRAPHS[key].time(net, queries))
    return {"compiled_us": us[0], "inference_us": us[-1]}
