"""Only development teachers are constructed by this entry point."""

import time
from pathlib import Path

import torch
import torch.nn.functional as F

from common import RESULTS, STATE, save, sha
from corpus import TRAIN, batch
from trunk import Weights, initial, predict

SEEDS = (203, 607, 907)


def load(path: Path) -> Weights:
    return Weights(*torch.load(path, weights_only=True, map_location="cuda"))


def fit(
    w: Weights, role: int, domains: tuple[int, ...], steps: int
) -> tuple[Weights, list[float]]:
    params = [p.detach().clone().requires_grad_() for p in w[:2]]
    model = Weights(params[0], params[1], w.embedding)
    opt = torch.optim.SGD(params, lr=0.045, momentum=0.9, foreach=True)
    data = batch(role, 0, steps * 16, domains).view(steps, 16, -1)
    trace = []
    for i, x in enumerate(data):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            y = predict(x[:, :-1], model)
            loss = F.cross_entropy(y.flatten(0, 1), x[:, 1:].flatten())
        torch.autograd.backward(loss)
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        if i in (0, 7, steps - 1):
            trace.append(float(loss.detach()))
    return Weights(*(a.detach() for a in model)), trace


def schedule(j: int) -> tuple[int, tuple[int, ...]]:
    if not 0 <= j < 80:
        raise ValueError("Development IDs only")
    return (j + j // 12) % 3, TRAIN[j % 12]


def store(w: Weights, path: Path) -> str:
    if path.exists():
        raise FileExistsError(path)
    torch.save(tuple(w), path)
    return sha(path)


def main() -> None:
    log: dict[str, object] = {}
    start = time.monotonic()
    for i, seed in enumerate(SEEDS):
        w, trace = fit(initial(seed), 10 + i, tuple(range(6)), 256)
        path = STATE / f"base{i}.pt"
        log[path.name] = {"seed": seed, "loss": trace, "digest": store(w, path)}
        print(path.name, trace, time.monotonic() - start, flush=True)
    for j in range(80):
        i, domains = schedule(j)
        w, trace = fit(load(STATE / f"base{i}.pt"), 100 + j, domains, 40)
        path = STATE / f"teacher{j}.pt"
        log[path.name] = {
            "base": i,
            "domains": domains,
            "loss": trace,
            "digest": store(w, path),
        }
        if j % 10 == 0:
            print(path.name, trace, time.monotonic() - start, flush=True)
    save(RESULTS / "teachers.json", log)


if __name__ == "__main__":
    main()
