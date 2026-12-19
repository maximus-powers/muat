"""Replay disjoint causal queries with a shared prefix cache and streamed OBS solves."""

from __future__ import annotations

from dataclasses import replace
import json
import tempfile
from typing import Any, Iterator

import torch
from safetensors.torch import load_file
from weight_decoding.from_scratch_model_printer import (
    RoPEOptimalTransportSynthesizer,
    _norm,
    project_heads,
)
from weight_decoding.omnimodal_hypernetwork import (
    STRATA,
    StreamingProbeSketchAccumulator,
)
from weight_decoding.vllm_ultra_circuit_plugin import UltraCircuitLayer
from charts import D
from corpus import HYPER, digest
from metrics import Row, check
from routing import attach
from train import ROOT, encode

CHUNK = 16384
EOS = 151645


def panel(n: int) -> tuple[Any, list[Any], Row]:
    path = HYPER / "bank.safetensors"
    screen = json.loads((HYPER / "screen.json").read_bytes())
    check(
        digest(path) == screen["sha256"]
        and not any(screen["hits"].values())
        and screen["max_cosine"] < screen["threshold"],
        "Probe screen",
    )
    rows = load_file(str(path))["states"]
    check(len(rows) == 1048576 and len(rows) % n == 0, "Probe count")
    selected = rows[:: len(rows) // n]
    counts = torch.bincount(selected[:, 0].long()).tolist()
    check(len(counts) == 3 and min(counts) > 0, "Missing stratum")
    groups = [selected[selected[:, 2] == j] for j in range(12)]
    prefixes = [torch.tensor(ids, device="cuda") for ids in screen["prefix_ids"]]
    return (
        groups,
        prefixes,
        dict(bank=screen["sha256"], counts=counts, chunk=CHUNK, stride=len(rows) // n),
    )


def batches(groups: list[Any]) -> Iterator[tuple[int, int, Any]]:
    start = 0
    for j, g in enumerate(groups):
        for rows in g.split(CHUNK):
            if len(rows):
                yield start, j, rows
                start += len(rows)


def features(x: Any, b: Any, prefix: Any, positions: Any, repeat: Any) -> Any:
    # One query head and one KV head. No query observes another query.
    q, k, v = project_heads(_norm(x, b.input_norm), b.attention, positions)
    _, kp, vp = project_heads(
        _norm(prefix, b.input_norm),
        b.attention,
        torch.arange(len(prefix), device="cuda"),
    )
    q = q[:, 0]
    logits = [q @ kp[:, 0].T, (q * k[:, 0]).sum(1, keepdim=True)]
    if repeat is not None:
        _, kr, vr = project_heads(
            _norm(repeat, b.input_norm),
            b.attention,
            positions.new_full((len(x),), len(prefix)),
        )
        logits.append((q * kr[:, 0]).sum(1, keepdim=True))
    prob = (torch.cat(logits, 1) / D**0.5).softmax(1)
    result = (
        prob[:, : len(prefix)] @ vp[:, 0]
        + prob[:, len(prefix) : len(prefix) + 1] * v[:, 0]
    )
    if repeat is not None:
        result = result + prob[:, -1:] * vr[:, 0]
    return result


def advance(b: Any, layer: Any, x: Any, y: Any) -> Any:
    h = x + y @ b.attention.o[0]
    return h + layer(_norm(h, b.post_norm))[0]


def sweep(
    model: Any,
    teacher: Any,
    groups: list[Any],
    ids: list[Any],
    printer: Any,
    latent: Any,
    storage: Any,
) -> tuple[Any, dict[int, Any], Row]:
    contexts = [model.embedding[t] for t in ids]
    repeats = model.embedding[320:373]
    waves = {}
    layers = []
    scales = []
    for i in range(len(model.blocks) + 1):
        final = i == len(model.blocks)
        acc = StreamingProbeSketchAccumulator(D, 1, 1 if final else D)
        acc.gram = acc.gram.cuda()
        acc.cross = acc.cross.cuda()
        if not final:
            b = model.blocks[i]
            ref = teacher.blocks[i]
        for start, j, rows in batches(groups):
            index = slice(start, start + len(rows))
            tokens = rows[:, 1].long().cuda()
            x = model.embedding[tokens] if i == 0 else storage[index, 0].cuda()
            if final:
                y = _norm(x, model.final_norm)
                target = (_norm(x, teacher.final_norm) @ teacher.unembedding[EOS])[
                    :, None
                ]
            else:
                pos = rows[:, 3].long().cuda()
                duplicate = repeats[tokens - 320] if j == 1 else None
                y = features(x, b, contexts[j], pos, duplicate)
                target = (
                    features(x, ref, contexts[j], pos, duplicate) @ ref.attention.o[0]
                )
                storage[index, 0].copy_(x)
                storage[index, 1].copy_(y)
            a = y.double()
            acc.gram.addmm_(a.T, a)
            acc.cross[:, 0].addmm_(a.T, target.double())
            acc.counts[STRATA[int(rows[0, 0])]] += len(rows)
        acc.gram = acc.gram.cpu()
        acc.cross = acc.cross.cpu()
        fit = acc.solve_layer_atoms(
            0.1, prune=[] if final else [int(acc.gram.diagonal().argmin())]
        )[0].to(model.embedding)
        if final:
            readout = model.unembedding.clone()
            readout[EOS] = fit[0]
            break
        if b.atoms is not None:
            wave = printer.bridge(acc.summary(128).to(latent)).tanh()
            waves[i] = wave
            b = replace(b, atoms=printer.hyper(latent + printer.depth.weight[i] + wave))
        b = replace(b, attention=b.attention._replace(o=fit.T[None].contiguous()))
        layers.append(b)
        layer = UltraCircuitLayer(model.spec, i, b.shared, b.atoms, b.sinks)
        sq = torch.zeros((), device="cuda")
        for start, j, rows in batches(groups):
            index = slice(start, start + len(rows))
            vals = storage[index].cuda()
            updated = advance(b, layer, vals[:, 0], vals[:, 1])
            storage[index, 0].copy_(updated)
            sq += updated.square().sum()
        scales.append(float(sq) / (sum(acc.counts.values()) * D))
        pos = torch.full((len(repeats),), len(contexts[1]), device="cuda")
        repeats = advance(
            b, layer, repeats, features(repeats, b, contexts[1], pos, None)
        )
        for j, c in enumerate(contexts):
            q, k, v = project_heads(
                _norm(c, b.input_norm), b.attention, torch.arange(len(c), device="cuda")
            )
            y = torch.nn.functional.scaled_dot_product_attention(
                q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), is_causal=True
            )
            contexts[j] = advance(b, layer, c, y[0])
    return (
        replace(model, blocks=tuple(layers), unembedding=readout),
        waves,
        dict(
            second_moment=scales, counts=acc.counts, eos_norm=float(readout[EOS].norm())
        ),
    )


def circuit(printer: Any, net: Any, z: Any, params: Row, meta: Row) -> Any:
    n = params["probes"]
    groups, ids, meta["panel"] = panel(n)
    model = printer(z)
    vectors = json.loads((ROOT / "conditioning.json").read_bytes())["vectors"]
    aligner = RoPEOptimalTransportSynthesizer()
    a, b = [
        aligner.canonical(
            printer(encode(net, torch.tensor(vectors[t], device="cuda"))), model
        )
        for t in ("code", "math")
    ]
    # Teacher and highway use Fit-trained outputs alone. No live retrieved
    # atom can enter a shared lexical weight, key, residual, or EOS solve.
    teacher = replace(
        model,
        embedding=(a.embedding + b.embedding) / 2,
        unembedding=(a.unembedding + b.unembedding) / 2,
        blocks=tuple(
            replace(
                src,
                attention=type(src.attention)(
                    *(
                        (x + y) / 2
                        for x, y in zip(src.attention, dst.attention, strict=True)
                    )
                ),
            )
            for src, dst in zip(a.blocks, b.blocks, strict=True)
        ),
    )
    model = replace(
        model,
        embedding=model.embedding.lerp(teacher.embedding, 0.5),
        unembedding=model.unembedding.lerp(teacher.unembedding, 0.5),
    )
    torch.cuda.reset_peak_memory_stats()
    meta["passes"] = []
    if params["sweeps"]:
        with tempfile.NamedTemporaryFile() as f:
            # Scratch file scales with rows. Only one live chunk enters CUDA.
            storage = torch.from_file(
                f.name, shared=True, size=n * 2 * D, dtype=torch.float32
            ).view(n, 2, D)
            for k in range(params["sweeps"]):
                model, waves, record = sweep(
                    model,
                    teacher,
                    groups,
                    ids,
                    printer,
                    z + printer.bridge(z).tanh(),
                    storage,
                )
                meta["passes"].append(record)
                print("sweep", k, record["counts"], record["eos_norm"], flush=True)
            del storage
    else:
        # Single read from the original embeddings, no layer feedback.
        acc = StreamingProbeSketchAccumulator(D, 1, D)
        for _, _, rows in batches(groups):
            idx = rows[:, 1].long().cuda()
            acc.update(
                STRATA[int(rows[0, 0])],
                model.embedding[idx],
                teacher.embedding[idx, None],
            )
        wave = printer.bridge(acc.summary(128).to(z)).tanh()
        waves = {i: wave for i in range(model.spec.layers)}
    out = attach(model, printer, net, z, waves, meta)
    meta["peak_cuda"] = torch.cuda.max_memory_allocated()
    check(meta["peak_cuda"] < 4_000_000_000, "GPU workspace")
    return out
