"""Construct the measured confirmation panels from the two frozen volumes."""

from __future__ import annotations
import gzip
import itertools
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from cohort import (
    N,
    VOLUME,
    WIDTHS,
    WORKERS,
    coverage,
    identities,
    panel_ids,
    positions,
)
from metrics import ARMS, CHARTS, MODES, SEEDS, Row, need, pack, fidelity
from prepare import BASE, ROOT, digest


def inventory(root: Path) -> None:
    listing = root / "SHA256SUMS"
    need(digest(listing) == VOLUME, "inventory mismatch")

    def check(line: str) -> None:
        expected, name = line.split("  ")
        need(digest(root / name) == expected, "artifact mismatch")

    with ThreadPoolExecutor(12) as pool:
        list(pool.map(check, listing.read_text().splitlines()))


def targets(base: Path, roster: Row, pin: Row) -> list[Row]:
    import pyarrow.parquet as pq
    import torch
    import numpy as np

    manifest = json.loads((base / "manifest.json").read_bytes())

    def artifact(key: str) -> Path:
        p = base / key
        need(digest(p) == manifest["artifacts"][key], "atlas input")
        return p

    table = pq.read_table(
        artifact("atlas.parquet"), filters=[("split", "=", "heldout")]
    ).sort_by("repo")
    need(table["repo"].to_pylist() == roster["reserved"], "reserved order")
    tags = torch.tensor([CHARTS.index(c) for c in table["family"].to_pylist()])
    size = torch.tensor(table["parameters"].to_pylist(), dtype=torch.float32)
    phase = ((size.log1p() - 19) / 4)[:, None] * (torch.arange(1, 65) * 0.25)
    pop = dict(
        x=torch.cat([phase.sin(), phase.cos()], 1),
        src=tags,
        dst=tags,
        y=torch.tensor(table["z_omni"].to_pylist(), dtype=torch.float32),
    )
    indices = json.loads(artifact("panels.json").read_bytes())["indices"]
    need(
        len(set(indices)) == len(indices) == 256
        and min(indices) >= 0
        and max(indices) < 288,
        "pivots",
    )
    gaps = []
    for i, _, tag in pin["response"]:
        repo = roster["reserved"][i]
        name = ("paired/" if tag == 1 else "live/") + repo.replace("/", "__") + ".npz"
        path = base.parent / name
        need(digest(path) == manifest["live_responses"][name], "functional response")
        with np.load(path) as measured:
            meta = json.loads(str(measured["meta"]))
            need(
                meta["repo"] == repo
                and meta["revision"] == table["revision"][i].as_py(),
                "response identity",
            )
            v = measured[CHARTS[tag]].astype(float)
            need(
                v.ndim == 2 and len(v) == 578 and np.isfinite(v).all().item(),
                "response shape",
            )
            v /= np.linalg.norm(v, axis=1, keepdims=True)
            axis = v[0] - v[1]
            gaps.append(((v[2::2] - v[3::2]) @ (axis / np.linalg.norm(axis)))[indices])
    values = torch.tensor(np.stack(gaps), dtype=torch.float32)
    charts = torch.tensor([r[2] for r in pin["response"]])
    response = dict(x=values[:, ::2] * 30, src=charts, dst=charts, y=values[:, 1::2])
    cases = json.loads(gzip.decompress(artifact("heldout_input.json.gz").read_bytes()))
    keys = {roster["reserved"][i].lower(): i for i, _, _ in pin["response"]}
    need(set(cases) <= set(keys), "bridge membership")
    pairs = [
        [keys[k], CHARTS.index(a), CHARTS.index(b)]
        for k in sorted(cases, key=keys.__getitem__)
        for a, b in itertools.permutations(sorted(cases[k]), 2)
    ]
    need(pairs == pin["bridge"], "bridge coverage")
    pc = torch.tensor(
        [
            [cases[roster["reserved"][i].lower()][CHARTS[c]]["pc"] for c in (a, b)]
            for i, a, b in pairs
        ],
        dtype=torch.float32,
    )
    bridge = dict(
        x=pc[:, 0].repeat_interleave(64, dim=1) / 10,
        src=torch.tensor([a for _, a, _ in pairs]),
        dst=torch.tensor([b for _, _, b in pairs]),
        y=pc[:, 1],
    )
    return [pop, response, bridge]


def partition(panels: list[Row], pin: Row) -> list[Row]:
    import torch

    shards: list[Row] = [{} for _ in range(WORKERS)]
    for k, (panel, ids, width) in enumerate(
        zip(panels, panel_ids(pin), WIDTHS, strict=True)
    ):
        n = len(ids)
        x, y, src, dst = (panel[key] for key in ("x", "y", "src", "dst"))
        need(
            n > 0
            and (k != 0 or n == N)
            and x.shape == (n, 128)
            and y.shape == (n, width)
            and x.dtype == y.dtype == torch.float32
            and src.shape == dst.shape == (n,)
            and src.dtype == dst.dtype == torch.long
            and bool(torch.isfinite(x).all() and torch.isfinite(y).all())
            and all(
                bool(((tag >= 0) & (tag < len(CHARTS))).all()) for tag in (src, dst)
            )
            and (n == 1 or bool((y != y[0]).any())),
            "panel dimensions and values",
        )
        for index, shard in enumerate(shards):
            part = positions(index, n)
            if part:
                shard[str(k)] = dict(
                    ids=ids[index::WORKERS],
                    x=x[part],
                    y=y[part],
                    src=src[part],
                    dst=dst[part],
                )
    return shards


def prepare(study: Path, root: Path = ROOT, base: Path = BASE) -> tuple[Row, list[Row]]:
    inventory(root)
    split = json.loads((study / "splits_manifest.json").read_bytes())
    pin, roster = identities(base, root)
    need(pack(pin) == pack(split["confirmation"]), "cohort commitment")
    coverage(roster, pin)
    return roster, partition(targets(base, roster, pin), pin)


def evaluate(index: int, shard: Row) -> Row:
    import torch
    from safetensors.torch import load_file
    from learn import data, batch, svd
    from weight_decoding.omnimodal_hypernetwork import OmniModalUniversalHypernetwork

    output: Row = dict(partition=index, count=len(shard["0"]["ids"]), panels={})
    for key, part in shard.items():
        k = int(key)
        width = WIDTHS[k]
        n = len(part["ids"])
        inputs = [part[t].cuda() for t in ("x", "src", "dst")]
        inputs.append(torch.full_like(inputs[1], k))
        truth = part["y"].tolist()
        panel: Row = dict(n=n, ids=part["ids"], target=truth, arms={})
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
                    for j, start in enumerate(range(0, n, 256)):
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
                query = torch.arange(n, device="cuda") + len(t["x"])
                for field, item in zip(
                    ("x", "src", "dst", "task"), inputs, strict=True
                ):
                    t[field] = torch.cat([t[field], item])
                pred = svd(t, query)
            pred = pred.double() * (10, 1 / 30, 10)[k]
            prediction = pred.tolist()
            panel["arms"][name] = dict(
                prediction=prediction, metrics=fidelity(truth, prediction, width)
            )
        output["panels"][key] = panel
    return output
