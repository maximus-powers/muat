"""Matched multi-task readout of donor memory. No score-driven stopping."""

from __future__ import annotations
import json
import math
import os
import sys
import time
from typing import Any
import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode
from safetensors.torch import load_file, save_file
from weight_decoding.omnimodal_hypernetwork import (
    AtomProvenance,
    DomainScopedCleanDonorRouter,
    OmniModalUniversalHypernetwork,
    StreamingProbeSketchAccumulator,
    STRATA,
    count_gradient_active_parameters,
)
from weight_decoding.observability import positive_qr
from prepare import ROOT, require, write, digest
from metrics import ARMS, CHARTS, MODES, STEPS, Row, sha, pack


def memory(
    mask: Any, joblist: list[Row], suites: list[str]
) -> tuple[Any, Any, Any, Any, Row, Any]:
    blocks = []
    clean = {}
    group = []
    sketches = []
    ops = []
    obs = []
    for i, j in enumerate(joblist):
        p = ROOT / "sketches" / f"{i:03d}.safetensors"
        receipt = json.loads((ROOT / "receipts" / f"{i:03d}.json").read_text())
        require(
            receipt["sha256"] == digest(p)
            and all(receipt[k] == v for k, v in j.items())
        )
        a = load_file(str(p))
        acc = StreamingProbeSketchAccumulator(64, 1, 16)
        acc.gram = a["gram"]
        acc.cross = a["cross"]
        acc.counts = {s: receipt["counts"][s] for s in STRATA}
        w = acc.solve_layer_atoms(damping=0.1)[0].T.float()
        ops.append(w)
        if j["donor"]:
            # OBS deletion of the least energetic probe coordinate per atom bank.
            obs.append(
                acc.solve_layer_atoms(
                    damping=0.1, prune=[int(acc.gram.diagonal().argmin())]
                )[0].T.float()
            )
            donor = sha(pack([j["repo"], j["revision"]]))
            clean[donor] = {s: s in j["clean"] for s in suites}
            blocks.append(
                AtomProvenance(
                    3 * i, 3 * i + 3, (donor,), tuple(j["clean"]), (j["component"],)
                )
            )
            group.append(mask[j["idx"]])
            sketches.append(a["summary"].float())
    router = DomainScopedCleanDonorRouter(12, blocks, clean)
    ids = torch.arange(144)
    tags = torch.tensor([CHARTS.index(j["chart"]) for j in joblist[:48]])
    weights = []
    audit = {}
    for s in suites:
        m = router.mask(s, ids, torch.stack(group).float().repeat_interleave(3))
        m = m / m.sum().clamp_min(1)
        router.verify(s, ids, m)
        by = m.view(48, 3).sum(1)
        excluded = float(by[[s not in j["clean"] for j in joblist[:48]]].sum())
        require(excluded == 0.0)
        audit[s] = dict(mass=by.tolist(), excluded=excluded)
        weights.append(by)
    weight = torch.stack(weights)
    # Reduce by modality with an explicit zero for an absent chart.
    mix = weight[:, :, None] * F.one_hot(tags, 6).float()[None]
    mix = mix.transpose(1, 2)
    op = torch.stack(ops)
    s_all = torch.stack(sketches)
    sk = mix @ F.normalize(s_all) * 20
    chart_ops = (mix @ op[:48, :4, :4].flatten(1)).reshape(-1, 6, 4, 4) + torch.eye(4)
    return sk.cuda(), chart_ops.cuda(), op, weight, audit, torch.stack(obs)


def batch(
    net: Any,
    features: Any,
    src: Any,
    dst: Any,
    task: Any,
    sk: Any,
    ops: Any,
    mode: str,
    perm: Any,
    check: bool = False,
) -> Any:
    # Exact vectorization of condition(). Only memory carries the source fingerprint.
    b = len(src)
    z = F.one_hot(6 * task + dst, 128).float() * 4
    tags = torch.cat(
        [torch.arange(6, device="cuda").expand(b, -1), src[:, None]], dim=1
    )
    memory = torch.cat([sk.expand(b, -1, -1), features[:, None]], dim=1)
    charts = torch.cat((ops, torch.eye(4, device="cuda")[None]))
    _, upper = positive_qr(charts.double())
    encoded = net.operator(upper.flatten(1).float())[None] + memory
    pooled = net.rank2(encoded.mean(1, keepdim=True))
    rank = mode == MODES[4]
    h = (encoded * float(not rank) + pooled) / (1.0 if rank else math.sqrt(2))
    tokens = tags[:, perm]
    tagged = h + net.tags(tokens)
    values = net.set_mlp(tagged) + net.tags(tokens) * torch.tanh(h) * h.abs()
    attended, _ = net.attention(z[:, None], tagged, values, need_weights=False)
    latent = z + net.set_mlp(attended[:, 0] + values.mean(1))
    if check:
        ref = net.condition(
            z[0], charts, tags[0], memory[0], mode=mode, permutation=perm
        )
        torch.testing.assert_close(latent[0], ref, rtol=2e-4, atol=1e-5)
    bank = torch.vmap(net)(latent)
    # Share the atom bank across output types. Fold all three factors and both keys.
    v = torch.cat([v.flatten(1) for v in bank], dim=1)
    return v[:, :1024] + F.pad(v[:, 1024:], (0, 2048 - v.size(1)))


def data(arm: int) -> tuple[Row, Row, list[Row], list[str]]:
    atlas = load_file(str(ROOT / "atlas.safetensors"))
    live = load_file(str(ROOT / "responses.safetensors"))
    reg = json.loads((ROOT / "splits_manifest.json").read_text())
    mask = atlas["masks"][min(arm, 3)]
    sk, ops, w, weights, audit, obs = memory(mask, reg["jobs"], reg["suites"])
    anchors = live["indices"]
    jobs = torch.tensor([j["idx"] for j in reg["jobs"]])
    tags = atlas["tags"]
    gaps = live["gaps"]
    # Fixed units. Primary-view log odds at interleaved, disjoint pivots.
    signal = torch.zeros(len(tags), 128)
    signal[anchors] = gaps[:, ::2] * 30.0
    size = (atlas["size"] - 19.0) / 4
    freq = torch.arange(1, 65) * 0.25
    x = size[:, None] * freq
    pairs = live["pairs"]
    train = mask[pairs[:, 0]]
    if arm < 2:
        train &= (
            (pairs[:, 1:] == 0).all(1)
            if arm == 0
            else torch.isin(pairs[:, 1:], torch.tensor([0, 1, 5])).all(1)
        )
    # With no paired charts in the causal-only cohort, fit a within-chart response.
    src = live["pc"][:, 0]
    dst = live["pc"][:, 1]
    if not train.any():
        a = anchors[mask[anchors]]
        pairs = torch.cat([pairs, torch.stack([a, tags[a], tags[a]], 1)])
        src = torch.cat([src, signal[a, :2] * 10])
        dst = torch.cat([dst, signal[a, 2:4] * 10])
        train = torch.cat([train, torch.ones(len(a), dtype=torch.bool)])
    v = ~atlas["masks"][3]
    tensors = [
        (torch.cat([x.sin(), x.cos()], 1), tags, tags, atlas["z"] / 10, mask, v),
        (
            signal[anchors],
            tags[anchors],
            tags[anchors],
            gaps[:, 1::2] * 30,
            mask[anchors],
            v[anchors],
        ),
        (
            torch.cat([src[:, 0:1].expand(-1, 64), src[:, 1:2].expand(-1, 64)], 1) / 10,
            pairs[:, 1],
            pairs[:, 2],
            dst / 10,
            train,
            v[pairs[:, 0]],
        ),
        (signal[jobs], tags[jobs], tags[jobs], w.flatten(1) * 10, mask[jobs], v[jobs]),
    ]
    sets = []
    for task, (features, source, target, y, eligible, val) in enumerate(tensors):
        sets.append(
            dict(
                x=features.cuda(),
                src=source.cuda(),
                dst=target.cuda(),
                y=y.cuda(),
                task=torch.full_like(target, task).cuda(),
                fit=torch.where(eligible)[0].cuda(),
                val=torch.where(val)[0].cuda(),
            )
        )
    return (
        dict(sk=sk, ops=ops, sets=sets, weights=weights, obs=obs.cuda()),
        audit,
        reg["jobs"],
        reg["suites"],
    )


def examples(sets: list[Row], idx: list[Any]) -> list[Any]:
    return [
        torch.cat([t[k][u] for t, u in zip(sets, idx, strict=True)])
        for k in ("x", "src", "dst", "task")
    ]


def svd(t: Row, idx: Any) -> Any:
    def design(x: Any) -> Any:
        return torch.cat(
            [
                t["x"][x],
                F.one_hot(t["src"][x], 6),
                F.one_hot(t["dst"][x], 6),
                torch.ones(len(x), 1, device="cuda"),
            ],
            1,
        ).double()

    a = design(t["fit"])
    target = t["y"][t["fit"]].double()
    u, s, v = torch.linalg.svd(a.T @ a, full_matrices=False)
    inv = torch.where(s > s.max() * 1e-6, s.reciprocal(), 0.0)
    return (design(idx) @ ((v.T * inv) @ (u.T @ (a.T @ target)))).float()


def retrieve(t: Row, idx: Any, d: Row, suite: int) -> Any:
    allow = torch.where(d["weights"][suite] > 0)[0].cuda()
    values = d["obs"][allow].flatten(1)
    coeff = t["x"][idx].double() @ torch.linalg.pinv(t["x"][allow].double(), rtol=1e-4)
    return (coeff.float() @ values) * 10


def fit(arm: int, seed: int) -> None:
    start = time.time()
    torch.manual_seed(seed)
    d, audit, jobs, suites = data(arm)
    sets = d["sets"]
    name = f"{arm}-{seed}"
    train = arm < 6
    mode = MODES[arm]
    net = OmniModalUniversalHypernetwork(16, 8, 2, d_latent=128).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    active = flops = 0
    identity = torch.arange(7, device="cuda")

    def run(inp: list[Any], suite: int, check: bool = False) -> Any:
        perm = torch.randperm(7, device="cuda") if arm == 5 else identity
        return batch(
            net,
            inp[0],
            inp[1],
            inp[2],
            inp[3],
            d["sk"][suite],
            d["ops"][suite],
            mode,
            perm,
            check,
        )

    order = sets[0]["fit"]
    order = order[torch.randperm(len(order), device="cuda")].repeat(
        math.ceil(STEPS * 320 / len(order))
    )
    history = []
    if train:
        for step in range(STEPS):
            idx = [order[step * 320 : step * 320 + 320]]
            for t, n in zip(sets[1:], (32, 16, 16), strict=True):
                idx.append(t["fit"][torch.randint(len(t["fit"]), (n,), device="cuda")])
            inp = examples(sets, idx)
            opt.zero_grad(set_to_none=True)
            counter = FlopCounterMode(display=False) if step == 1 else None
            if counter:
                counter.__enter__()
            output = run(inp, step % 15, step == 0)
            loss: Any = sum(
                F.mse_loss(y[:, : t["y"].shape[1]], t["y"][u])
                for y, t, u in zip(
                    output.split([320, 32, 16, 16]), sets, idx, strict=True
                )
            )
            loss.backward()
            if counter:
                counter.__exit__(None, None, None)
                flops = counter.get_total_flops()
            if step in (0, STEPS - 1):
                active = count_gradient_active_parameters(net)
                require(active == sum(p.numel() for p in net.parameters()))
            if step % 32 == 0:
                history.append(float(loss.detach()))
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
    net.eval()
    results = {}
    with torch.no_grad():
        for k, t in enumerate(sets):
            idx = t["val"]
            y = t["y"][idx]
            if train:
                pred = torch.cat(
                    [
                        run(examples([t], [part]), j % 15)[:, : y.shape[1]]
                        for j, part in enumerate(idx.split(256))
                    ]
                )
            else:
                pred = retrieve(t, idx, d, 0) if k == 3 else svd(t, idx)
            scale = (10, 1 / 30, 10, 0.1)[k]
            results[f"y{k}"] = y.cpu() * scale
            results[f"pred{k}"] = pred.cpu() * scale
            results[f"tag{k}"] = t["dst"][idx].cpu()
        # Corresponding task domains at behavioral evaluation time.
        for j, s in [(48, "mmlu_pro"), (35, "chartqa")]:
            idx = torch.tensor([j], device="cuda")
            t = sets[3]
            op = (
                run(examples([t], [idx]), suites.index(s))[:, :1024]
                if train
                else retrieve(t, idx, d, suites.index(s))
            )
            results[f"edit{j}"] = op.cpu().reshape(64, 16) / 10
    require(all(torch.isfinite(x).all().item() for x in results.values()))
    save_file(results, str(ROOT / "results" / (name + ".safetensors")))
    checkpoint = None
    if train:
        path = ROOT / "checkpoints" / (name + ".safetensors")
        save_file(net.state_dict(), str(path))
        checkpoint = digest(path)
    write(
        ROOT / "results" / (name + ".json"),
        dict(
            arm=ARMS[arm],
            mode=mode,
            seed=seed,
            active=active,
            flops=flops,
            steps=STEPS if train else 0,
            start=start,
            end=time.time(),
            host=os.getenv("MODAL_TASK_ID"),
            gpu=torch.cuda.get_device_name(),
            checkpoint=checkpoint,
            audit=audit,
            loss=history,
            fit_counts=[len(t["fit"]) for t in sets],
        ),
    )
    print(name, active, flops, history)


if __name__ == "__main__":
    fit(int(sys.argv[1]), int(sys.argv[2]))
