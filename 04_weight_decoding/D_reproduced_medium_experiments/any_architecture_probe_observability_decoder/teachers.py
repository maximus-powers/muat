"""Independent joint prose and task training, with no subject selection."""

from pathlib import Path

import torch
from torch.nn import functional as F

from canonicalize import Weights, initialize, logits
from corpus import Subject, panel, prose_rows

STATE = Path("/vol/refinement_state/any_architecture_probe_observability_decoder")
STEPS = 420


def fit(subject: Subject, device: str = "cuda", steps: int = STEPS) -> Weights:
    a, seed, domain = subject
    rng = torch.Generator(device=device).manual_seed(seed + 371)
    w = initialize(a, seed, device)
    params = [t.requires_grad_() for t in w.values()]
    opt = torch.optim.AdamW(params, lr=0.003, fused=device == "cuda")
    prose = prose_rows(a.vocab, 1, 4096, device)
    questions, answers = panel(2, 2048, device, domain)
    mixed, labels = panel(3, 2048, device)
    data = torch.cat(
        [
            torch.cat([questions, answers[:, None]], 1),
            torch.cat([mixed, labels[:, None]], 1),
        ]
    )
    for step in range(steps):
        idx = torch.randint(4096, (32,), device=device, generator=rng)
        tasks = data[torch.cat([idx[:24] % 2048, 2048 + idx[24:] % 2048])]
        rows = torch.cat(
            [
                prose[idx, :33],
                torch.cat([tasks, tasks, tasks[:, : 33 - 2 * tasks.size(1)]], 1),
            ],
            0,
        )
        scores = logits(w, a, rows[:, :-1])
        loss = F.cross_entropy(
            scores[:32].flatten(0, 1), rows[:32, 1:].flatten()
        ) + 0.45 * F.cross_entropy(scores[32:, tasks.size(1) - 2], tasks[:, -1])
        opt.zero_grad(set_to_none=True)
        torch.autograd.backward(loss)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    return {k: t.detach() for k, t in w.items()}


def save_open(index: int) -> list[int]:
    from corpus import development

    subjects = [s for group in development().values() for s in group]
    dest = STATE / "teachers"
    dest.mkdir(exist_ok=True, parents=True)
    done = []
    for s in subjects[index::8]:
        path = dest / f"{s.seed}.pt"
        if path.exists():
            raise FileExistsError(path)
        w = fit(s)
        with path.open("xb") as file:
            torch.save({k: v.cpu() for k, v in w.items()}, file)
        done.append(s.seed)
        print("trained", s.seed, flush=True)
    return done
