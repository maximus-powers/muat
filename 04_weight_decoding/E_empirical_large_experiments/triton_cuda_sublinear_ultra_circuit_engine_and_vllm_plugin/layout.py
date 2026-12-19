"""Resident BF16 decoder stacks, layer partitioned with cached causal attention."""

from __future__ import annotations
import gc
import time
from typing import Any
import torch
from torch.nn import functional as F
from weight_decoding.atomic_micro_expert_factorizer import SwiGLU
from weight_decoding.omnimodal_hypernetwork import AtomBank
from weight_decoding.from_scratch_model_printer import Attention, project_heads, _norm
from weight_decoding.vllm_ultra_circuit_plugin import (
    UltraCircuitArchitectureSpec,
    UltraCircuitLayer,
)
from weight_decoding.ultra_circuit_kernels import (
    naive_gather_scatter_peer_swiglu,
    product_key_null_sink_route,
    subkey_momentum_bus_step,
)
from grid import SAMPLES, SEED, Row, context

CONFIGS = {
    "7B": (4096, 32, 8, 13696),
    "14B": (5120, 40, 8, 18144),
    "32B": (6144, 64, 8, 22016),
    "70B": (8192, 80, 8, 29184),
    "ultra": (3584, 80, 4, 12800),
}
Tensor = Any
VOCAB = 32768


def sync() -> None:
    for i in range(torch.cuda.device_count()):
        torch.cuda.synchronize(i)


class Stack:
    def __init__(self, model: str, panel: str) -> None:
        self.model = model
        self.n = context(panel)
        self.cards = torch.cuda.device_count()
        d, depth, groups, h = CONFIGS[model]
        self.spec = UltraCircuitArchitectureSpec(
            depth,
            d,
            gamma=0.25,
            mlp_only_layers=tuple(range(0, depth, 2))
            if model == "ultra"
            else tuple(range(depth)),
        )
        self.layers: list[tuple[Any, ...]] = []
        self.cache: list[tuple[Tensor, Tensor]] = []
        self.norms: list[tuple[Tensor, Tensor]] = []
        self.linear: dict[int, Tensor] = {}
        self.params = 0
        self.last_counts: list[Tensor] = []
        self.reference: dict[bool, Tensor] = {}
        for i in range(depth):
            device = i * self.cards // depth
            gen = torch.Generator(device=f"cuda:{device}").manual_seed(SEED[panel] + i)

            def weight(*shape: int, std: float = 0.01) -> Tensor:
                t = torch.empty(*shape, dtype=torch.bfloat16, device=device).normal_(
                    std=std, generator=gen
                )
                self.params += t.numel()
                return t

            if i == 0:
                self.emb = weight(VOCAB, d)
            if i == depth - 1:
                self.head = weight(VOCAB, d)
                self.final = weight(d).fill_(1)
            a = Attention(
                *(
                    weight(heads, 128, d)
                    for heads in (d // 128, groups, groups, d // 128)
                )
            )
            mlp = SwiGLU(weight(h, d), weight(h, d), weight(d, h))
            bank = sinks = None
            if i not in self.spec.mlp_only_layers:
                bank = AtomBank(
                    weight(4096, 32, d),
                    weight(4096, 32, d),
                    weight(4096, d, 32),
                    weight(64, d, std=0.003),
                    weight(64, d, std=0.003),
                )
                sinks = weight(8, d, std=0.009)
            layer = UltraCircuitLayer(self.spec, i, mlp, bank, sinks)
            self.layers.append((a, layer, device))
            self.norms.append((weight(d).fill_(1), weight(d).fill_(1)))
            self.cache.append(
                tuple(
                    torch.empty(
                        (self.n + 1, groups, 128), device=device, dtype=torch.bfloat16
                    )
                    for _ in range(2)
                )
            )
        self.prompt = torch.arange(self.n, device=0) + SEED[panel] % 1000
        self.decode = self.prompt[:1]
        self.positions = [torch.arange(self.n + 1, device=j) for j in range(self.cards)]

    def unfold(self) -> None:
        for i, (_, m, _) in enumerate(self.layers):
            if i not in self.spec.mlp_only_layers:
                self.linear[i] = (
                    m.left.float()[:, None] + m.right.float()[None, :]
                ).flatten(0, 1)

    def step(self, mode: str, decode: bool, inspect: bool = False) -> Tensor:
        x = self.emb[self.decode if decode else self.prompt]
        state: Any = None
        self.last_counts = []
        for i, (a, layer, device) in enumerate(self.layers):
            if x.device.index != device:
                x = x.cpu().to(device)
                if state is not None:
                    state = tuple(t.cpu().to(device) for t in state)
            with torch.cuda.device(device):
                pos = self.positions[device]
                q, k, v = project_heads(
                    _norm(x, self.norms[i][0]), a, pos[-1:] if decode else pos[:-1]
                )
                kc, vc = self.cache[i]
                start = self.n if decode else 0
                kc[start : start + len(x)].copy_(k)
                vc[start : start + len(x)].copy_(v)
                repeats = len(a.q) // len(a.k)
                y = F.scaled_dot_product_attention(
                    q.transpose(0, 1),
                    kc[: start + len(x)].transpose(0, 1).repeat_interleave(repeats, 0),
                    vc[: start + len(x)].transpose(0, 1).repeat_interleave(repeats, 0),
                    is_causal=not decode,
                )
                x = x + y.transpose(0, 1).flatten(1) @ a.o.flatten(0, 1)
                z = _norm(x, self.norms[i][1])
                if i in self.spec.mlp_only_layers:
                    x = x + layer.shared_expert(z)
                    continue
                if mode == "ultra":
                    delta, state = layer(z, state)
                    if inspect:
                        ids, _ = product_key_null_sink_route(
                            z, layer.left, layer.right, layer.sinks, 8, state=state
                        )
                        self.last_counts.append((ids < 4096).sum())
                else:
                    if mode == "peer":
                        state = subkey_momentum_bus_step(
                            z.float() @ layer.left.float().T,
                            z.float() @ layer.right.float().T,
                            state,
                            0.25,
                        )
                        ids, p = product_key_null_sink_route(
                            z, layer.left, layer.right, layer.sinks, 8, state=state
                        )
                    else:
                        import math

                        logits = 0.75 * (z.float() @ self.linear[i].T)
                        if state is not None:
                            logits = logits + 0.25 * state[0]
                        state = (logits,)
                        all_scores = torch.cat(
                            (logits, z.float() @ layer.sinks.float().T), 1
                        )
                        p, ids = torch.topk(
                            torch.softmax(all_scores * (math.log(4104) + 2), 1), 8
                        )
                    delta = layer.shared_expert(z) + naive_gather_scatter_peer_swiglu(
                        z, ids, p, layer.gate, layer.up, layer.down
                    )
                x = x + delta
        return _norm(x[-1:], self.final) @ self.head.T

    def bench(self, mode: str) -> Row:
        pre = self.step(mode, False, True)
        self.decode = torch.tensor([int(pre.argmax().item())], device=0)
        counts = [int(t.item()) for t in self.last_counts]
        dec = self.step(mode, True, True)
        counts2 = [int(t.item()) for t in self.last_counts]
        output: Row = {"params": self.params, "modes": []}
        for decode, ref, active in [(False, pre, counts), (True, dec, counts2)]:
            self.step(mode, decode)
            sync()
            for card in range(self.cards):
                torch.cuda.reset_peak_memory_stats(card)
            ms = []
            for _ in range(SAMPLES):
                tic = time.perf_counter()
                y = self.step(mode, decode)
                sync()
                ms.append(1000 * (time.perf_counter() - tic))
            assert torch.isfinite(y).all() and torch.equal(y, ref)
            if mode == "ultra":
                self.reference[decode] = ref.clone()
            error = float(
                (ref.float() - self.reference.get(decode, ref).float())  # type: ignore[union-attr]
                .abs()
                .max()
                .item()
            )
            output["modes"].append(
                dict(
                    phase="decode" if decode else "prefill",
                    tokens=len(self.decode if decode else self.prompt),
                    ms=ms,
                    peaks=[
                        torch.cuda.max_memory_allocated(j) for j in range(self.cards)
                    ],
                    token=int(y.argmax().item()),
                    active=active,
                    logit_error=error,
                )
            )
        return output


def run(panel: str) -> Row:
    out: Row = {}
    for name in CONFIGS:
        torch.cuda.empty_cache()
        stack = Stack(name, panel)
        out[name] = stack.bench(name)
        print(name, out[name], flush=True)
        if name == "ultra":
            out["peer"] = stack.bench("peer")
            stack.unfold()
            out["unfolded"] = stack.bench("unfolded")
        del stack
        gc.collect()
    return out
