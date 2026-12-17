"""The only GPU development entry point. No reserved generator is imported."""

from __future__ import annotations

from typing import cast

import torch
from panel import audit, opened, questions
from receiver import Receiver
from runtime import CONFIG, HERE, STATE, Record, digest, inventory, read
from safetensors.torch import load_file, save_file
from torch import Tensor
from weight_decoding.fused_gauss_seidel_obs_compiler import (
    FusedGaussSeidelOBSCompiler,
    Schedule,
    leverage,
    targets,
)


def twin(
    solver: FusedGaussSeidelOBSCompiler, x: Tensor, g: Tensor, dz: Tensor, head: Tensor
) -> Record:
    # Rotate consecutive groups of residual channels by a dense orthogonal map.
    rng = torch.Generator().manual_seed(39)
    rotation = torch.linalg.qr(torch.randn(32, 32, generator=rng, dtype=torch.float64))[
        0
    ]
    out: Record = {}
    for dtype in (torch.float32, torch.float64):

        def rotate(t: Tensor) -> Tensor:
            rotated: Tensor = (t.reshape(-1, 32) @ rotation.to(t)).reshape_as(t)
            return rotated

        a, b, c, d = (t.cpu().to(dtype) for t in (x, g, dz, head))
        left = solver.polish(a, b, c, d)
        right = solver.polish(a, b, c, rotate(d))
        out[str(dtype)] = float((rotate(left) - right).abs().max())
        if not left.norm() > 0:
            raise ValueError("Vacuous twin")
    return out


def restore(net: Receiver, path: str) -> None:
    net.detach()
    if path != "base":
        weights = load_file(
            str(STATE / "open" / (path + ".safetensors")), device="cuda:0"
        )
        net.attach(weights["indices"], path == "cold")
        net.state = weights["updates"]


def run(mode: str) -> Record:
    import modal
    from weight_decoding.decoder_bakeoff_contract import verify_vram_budget

    cfg = read(CONFIG)
    teachers = read(HERE / "teachers.json")
    split = audit(opened())
    if teachers["split"] != split:
        raise ValueError("Changed panels")
    net = Receiver()
    net.model.generation_config.do_sample = False
    select, answers = questions(30, 16)
    solver = FusedGaussSeidelOBSCompiler(cfg["eps_zero"])
    idx = net.choose()
    net.attach(idx)
    torch.cuda.reset_peak_memory_stats()
    obs = net.trace(net.empty)
    n = len(net.fit)
    donors = torch.tensor([teachers["math"], teachers["coder"]]).transpose(0, 1)
    vertex, mean, champions = targets(
        net.fit,
        donors,
        torch.tensor(net.gold),
        [i % 3 for i in range(n)],
        cfg["clusters"],
    )
    result: Record = {
        "champions": champions.tolist(),
        "files": inventory("receiver"),
        "arms": {},
        "artifacts": {},
        "resident": net.resident,
        "block_bytes": net.block_bytes,
    }
    head = net.head * net.model.model.norm.weight.float()

    def edit(logits: Tensor) -> Tensor:
        delta = torch.zeros_like(obs.prediction)
        # Centered digit logits on raw questions, then EOS after gold answers.
        diff = logits.cuda() - obs.prediction[:n, :10]
        delta[:n, :10] = (diff - diff.mean(1, keepdim=True)).clamp(-3, 3)
        delta[n:, 10] = 2.0
        return delta

    delta = edit(vertex)
    result["twin"] = twin(
        solver, obs.wires[-1, : 2 * n], obs.wires[-1, 2 * n :], delta, head
    )
    print("Twin", result["twin"], flush=True)
    ranks = (
        leverage(obs.wires[:, : 2 * n], delta).topk(12).indices.sort().values.tolist()
    )
    result["leverage"] = ranks
    all_blocks = list(range(len(net.layers)))
    result["depth"] = len(all_blocks)
    result["zero"] = {}
    for label in ("parallel", "single", "greedy", "four", "fused"):
        zero = solver.compile(
            net.empty,
            torch.zeros_like(delta),
            head,
            all_blocks,
            net.trace,
            net.fit,
            select,
            label,
        )
        result["zero"][label] = float((zero - net.empty).abs().max())
    root = STATE / "open"
    root.mkdir(parents=True, exist_ok=False)
    for arm in cfg["arms"]:
        print("Arm", arm, flush=True)
        net.detach()
        net.calls = 0
        torch.cuda.reset_peak_memory_stats()
        if arm != "base":
            cold = arm == "cold"
            net.attach(idx, cold)
            schedule = (
                arm if arm in {"parallel", "single", "greedy", "four"} else "fused"
            )
            blocks = (
                all_blocks[-2:]
                if arm == "shallow"
                else ranks
                if arm == "leverage"
                else all_blocks
            )
            target = {
                "global": mean,
                "mamba_delta": torch.tensor(teachers["continuation"]),
                "terminal": torch.tensor(teachers["ssm"]),
            }.get(arm, vertex)
            state = solver.compile(
                net.empty,
                edit(target),
                head,
                blocks,
                net.trace,
                net.fit,
                select,
                cast(Schedule, schedule),
                cold=cold,
            )
            verify_vram_budget(net.peak)
            net.state = state
            before = net.trace(state).prediction
            p = root / (arm + ".safetensors")
            save_file(
                {"indices": idx.contiguous(), "updates": state.contiguous()}, str(p)
            )
            result["artifacts"][p.name] = digest(p)
            restore(net, arm)
            if not torch.equal(before, net.trace(net.state).prediction):
                raise ValueError("Nonexact restoration")
        row = net.measure(select, answers, opened()["G_cal"])
        row["traces"] = max(0, net.calls - 2)
        print(arm, row["predictions"], row["nll"], net.peak, flush=True)
        result["arms"][arm] = row
    result["peak"] = net.peak
    modal.Volume.from_name("muat-refinement-vol").commit()
    return result
