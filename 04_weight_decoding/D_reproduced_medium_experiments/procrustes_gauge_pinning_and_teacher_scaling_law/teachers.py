"""Joint training with independent parameters, examples and optimizer moments."""

import time
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

from corpus import ROOT, bank, panel, training
from network import forward, initial


def nll(w: Tensor, x: Tensor) -> Tensor:
    scores = forward(w, x[:, :, :-1])
    return F.cross_entropy(
        scores.flatten(0, 2), x[:, :, 1:].flatten(), reduction="none"
    ).reshape_as(x[:, :, 1:])


def train(ids: list[int], steps: int = 1600, *, attempt: str | None = None) -> Tensor:
    if not ids or min(ids) < 0 or max(ids) >= 608:
        raise ValueError("invalid teacher indices")
    if max(ids) >= 544:
        if (
            not attempt
            or ids not in (list(range(544, 576)), list(range(576, 608)))
            or steps != 1600
        ):
            raise PermissionError("sealed")
        import json
        import os

        import modal

        from score_frozen import BINDING, CLAIM, digest

        path = Path(ROOT)
        record = json.loads(
            (path.parent / "unseal_claims" / (path.name + ".lock")).read_text()
        )
        ledger = modal.Dict.from_name(
            "muat-refinement-unseal-claims", create_if_missing=False
        )
        if (
            record["attempt"] != attempt
            or record["container"] != os.environ["MODAL_TASK_ID"]
            or record["approved"] != digest(BINDING)
            or ledger.get(CLAIM) != record
        ):
            raise PermissionError("invalid confirmation record")
    device = "cuda"
    tasks, mask, english = training(device)
    b = len(ids)
    domain = torch.tensor(ids, device=device)[:, None] % 8
    w = initial([90001 + i for i in ids], device).requires_grad_()
    torch.manual_seed(901 + ids[0])
    lr = torch.tensor(0.002, device=device)
    opt = torch.optim.AdamW([w], lr=lr, fused=True, capturable=True)

    def iteration() -> None:
        opt.zero_grad(set_to_none=True)
        j = torch.randint(160, (b, 6), device=device)
        prose_ids = torch.randint(len(english), (b, 2), device=device)
        x = torch.cat([tasks[domain, j], english[prose_ids]], 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = nll(w, x)
            target = (loss[:, :6] * mask[domain, j]).sum(-1).mean(1)
            objective = 0.65 * target + 0.35 * (
                0.6 * loss[:, 6:].mean((1, 2))
                + 0.4
                * ((mask[domain, j] == 0) * loss[:, :6]).sum((1, 2))
                / (mask[domain, j] == 0).sum((1, 2))
            )
        objective.sum().backward()
        opt.step()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):
            iteration()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        iteration()
    for step in range(steps - 4):
        if step == 1000:
            lr.fill_(0.0007)
        if step == 1400:
            lr.fill_(0.00025)
        graph.replay()
    return w.detach()


def greedy(w: Tensor, prompt: Tensor, lengths: Tensor, steps: int = 64) -> Tensor:
    t = prompt.size(2)
    x = F.pad(prompt, (0, steps))
    output = []
    for j in range(steps):
        idx = lengths + j
        logits = forward(w, x[:, :, : t + j])
        pred = (
            logits.gather(2, (idx - 1)[:, :, None, None].expand(-1, -1, 1, 256))
            .squeeze(2)
            .argmax(-1)
        )
        x.scatter_(2, idx.unsqueeze(-1), pred.unsqueeze(-1))
        output.append(pred)
    return torch.stack(output, -1)


def train_open(first: int, last: int) -> None:
    path = Path(ROOT) / "teachers"
    path.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")
    for start in range(first, last, 32):
        t = time.monotonic()
        ids = list(range(start, min(last, start + 32)))
        w = train(ids)
        torch.cuda.synchronize()
        print(start, "train seconds", round(time.monotonic() - t, 2), flush=True)
        p, a = panel(4, "cuda")
        i = torch.tensor(ids, device="cuda")[:, None] % 8 * 16 + torch.arange(
            16, device="cuda"
        )
        samples = bank(4, 24, 96, "cuda").expand(len(w), -1, -1)
        e = nll(w, samples).mean((1, 2))
        y = greedy(
            w, p[i], (p[i] != 32).mul(torch.arange(1, 33, device="cuda")).amax(-1), 6
        )
        print(
            "prose",
            e.min().item(),
            e.mean().item(),
            e.max().item(),
            "solve",
            ((y == a[i]) | (a[i] == 32)).all(-1).float().mean().item(),
            flush=True,
        )
        if start == 0:
            print(
                [
                    bytes(row).decode(errors="replace")
                    for row in greedy(
                        w[:4],
                        samples[:4, :1, :16],
                        torch.full((4, 1), 16, device="cuda"),
                    )
                    .squeeze(1)
                    .tolist()
                ]
            )
        for index, row in zip(ids, w.cpu(), strict=True):
            with (path / f"{index:03}.pt").open("xb") as f:
                torch.save(row.clone(), f)
