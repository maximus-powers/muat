"""Attach one operator per block. The common highway never receives retrieved signals."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import torch
from safetensors.torch import load_file
from weight_decoding.omnimodal_hypernetwork import (
    CHARTS,
    STRATA,
    AtomProvenance,
    DomainScopedCleanDonorRouter,
    StreamingProbeSketchAccumulator,
)
from charts import SIDE
from corpus import HYPER, digest
from metrics import Row, SUITES, check
from train import ROOT


def memory(net: Any, z: Any) -> tuple[list[Any], Any, Row]:
    records = json.loads((ROOT / "atlas.json").read_bytes())
    jobs = json.loads((HYPER / "jobs.json").read_bytes())
    donors = records["candidates"]
    blocks = []
    clean = {}
    values = []
    artifacts = []
    for i, j in enumerate(jobs[:48]):
        d = donors[j["repo"].lower()]
        suites = tuple(sorted(d["screens"]))
        check(
            j["donor"]
            and j["split"] == "fit"
            and j["component"] == d["component"]
            and j["revision"] == d["revision"]
            and set(suites) == set(j["clean"]) & set(SUITES),
            "Donor join",
        )
        key = d["identity"]
        clean[key] = {s: True for s in suites}
        blocks.append(
            AtomProvenance(
                i * SIDE**2 // 48,
                (i + 1) * SIDE**2 // 48,
                (key,),
                suites,
                (d["component"],),
            )
        )
        p = HYPER / f"sketches/{i:03}.safetensors"
        r = json.loads((HYPER / f"receipts/{i:03}.json").read_bytes())
        check(
            digest(p) == r["sha256"] and all(r[k] == v for k, v in j.items()),
            "Sketch binding",
        )
        a = load_file(str(p))
        acc = StreamingProbeSketchAccumulator(64, 1, 16)
        acc.gram = a["gram"]
        acc.cross = a["cross"]
        acc.counts = {s: r["counts"][s] for s in STRATA}
        op = acc.solve_layer_atoms(0.1, prune=[int(acc.gram.diagonal().argmin())])[0].T
        operator = torch.eye(4, device="cuda") + op[:4, :4].float().cuda()
        summary = torch.nn.functional.normalize(a["summary"].float().cuda(), dim=0) * 20
        tag = torch.tensor([CHARTS.index(j["chart"])], device="cuda")
        values.append(net.condition(z, operator[None], tag, summary[None]))
        artifacts.append(r["sha256"])
    router = DomainScopedCleanDonorRouter(SIDE, blocks, clean)
    ids = torch.arange(SIDE**2)
    audits = {}
    for suite in SUITES:
        allowed = router.mask(suite, ids, torch.ones(len(ids)))
        router.verify(suite, ids, allowed)
        check(
            list(router.donors(suite)) == records["routes"][suite], "Address coverage"
        )
        audits[suite] = dict(
            addresses=int(allowed.sum()),
            excluded_mass=float(
                allowed[
                    [
                        i
                        for b in blocks
                        if suite not in b.eligible_suites
                        for i in range(b.start, b.stop)
                    ]
                ].sum()
            ),
        )
    return blocks, torch.stack(values), dict(sketches=artifacts, masks=audits)


def attach(
    model: Any, printer: Any, net: Any, z: Any, waves: dict[int, Any], meta: Row
) -> Any:
    blocks, memory_values, trace = memory(net, z)
    meta["routing"] = trace
    ids = torch.arange(SIDE**2, device="cuda")
    owners = torch.tensor(
        [j for j, b in enumerate(blocks) for _ in range(b.start, b.stop)], device="cuda"
    )
    layers = []
    for i, b in enumerate(model.blocks):
        if b.atoms is None:
            layers.append(b)
            continue
        # Read each donor separately. Shared address keys and sinks are fixed.
        h = printer.hyper
        c = memory_values + printer.depth.weight[i] + waves[i]
        keys = torch.tanh(h.subkeys[None] + c[:, None, None, :])
        pairs = keys[owners, 0, ids // SIDE] + keys[owners, 1, ids % SIDE]
        rows = h.atom(pairs[:, None, None, :] * h.channels)
        bank = b.atoms._replace(
            gate=rows[:, 0].contiguous(),
            up=rows[:, 1].contiguous(),
            down=rows[:, 2].transpose(1, 2).contiguous(),
        )
        layers.append(replace(b, atoms=bank))
    provenance = tuple(tuple(blocks) if b.atoms is not None else () for b in layers)
    lineages = tuple(sorted({b.source_lineages[0] for b in blocks}))
    return replace(
        model,
        spec=replace(model.spec, provenance=provenance),
        blocks=tuple(layers),
        lineages=lineages,
    )
