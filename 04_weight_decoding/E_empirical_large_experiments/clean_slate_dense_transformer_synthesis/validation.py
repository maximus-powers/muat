"""Matched generation, paired evaluation and functional distillation."""

import itertools
import json
import math
from typing import Any

import torch
from benchmark import tasks, tokens
from generator import BUDGETS, STEPS, compile_model, create, nll, polish, train
from observations import answers
from safetensors.torch import load_file, save_file
from teachers import CHOICES, STATE, forward, make, observe, restore, sha
from torch import Tensor
from torch.nn import functional as F


def losses(y: Tensor, z: Tensor) -> Tensor:
    log = y.double().log_softmax(-1)
    return (log.exp() * (log - z.double().log_softmax(-1))).sum(-1)


def hits(z: Tensor, truth: Tensor) -> list[float]:
    return (z.argmax(-1) == truth).float().tolist()


def curve(
    m: Any, x: Tensor, y: Tensor, tk: Any, data: dict[str, Tensor]
) -> dict[str, float]:
    inputs = tokens(tk, [q.prompt for q in tasks("supervision")]).cuda()
    opt = torch.optim.SGD(m.parameters(), lr=0.001)
    out = {}
    for step in range(257):
        if step in (0, 4, 16, 64, 256):
            out[str(step)] = float((observe(m, x).argmax(-1) == y).float().mean())
        if step == 256:
            break
        ix = torch.randint(len(inputs), (16,))
        pred = forward(m, inputs[ix])[:, 0, CHOICES]
        loss = F.kl_div(
            pred.log_softmax(-1),
            data["supervision_star"][ix].cuda().softmax(-1),
            reduction="batchmean",
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    return out


def targets(
    m: Any, scale: int, tk: Any, x: Tensor, key: str
) -> tuple[Tensor, Tensor, Tensor]:
    panels = []
    fits = []
    truth = []
    for d in range(5):
        restore(m, scale, key, d)
        panels.append(observe(m, tokens(tk, [q.prompt for q in tasks("probe")])))
        fits.append(observe(m, tokens(tk, [q.prompt for q in tasks("polish_fit")])))
        truth.append(observe(m, x))
    return torch.stack(panels), torch.stack(fits), torch.stack(truth)


def run(
    scale: int, index: int, tk: Any, cfg: Any, we: Tensor, confirmed: bool = False
) -> list[dict[str, Any]]:
    split, key = ("heldout", "D") if confirmed else ("validation", "C")
    rows = tasks(split, confirmed)
    x = tokens(tk, [q.prompt for q in rows])
    truth = answers(rows)
    data = load_file(str(STATE / f"cache_{scale}.safetensors"))
    m = make(cfg, we, 555)
    panel, q, y = targets(m, scale, tk, x, key)
    results = []
    for budget in BUDGETS:
        for method in ("active", "random"):
            primary = (
                scale == 135 and index == 2 and budget == 48 and method == "active"
            )
            ids = data[method][:budget]
            name = f"graph_{scale}_{index}_{budget}_{method}"
            path = STATE / (name + ".safetensors")
            row: dict[str, Any] = {
                "index": index,
                "budget": budget,
                "method": method,
                "scale": scale,
                "theta": sum(p.numel() for p in m.parameters()),
                "files": {},
            }
            if confirmed:
                g = create(m, index, False)
                g.load_state_dict(load_file(str(path)))
            else:
                g, history = train(m, tk, scale, index, ids, data, False)
                row["loss"] = [history[0], history[-1]]
                if scale == 135:
                    save_file(g.state_dict(), str(path))
                    row["files"][path.name] = sha(path)
            row["phi"] = sum(p.numel() for p in g.parameters())
            z = []
            ratios = []
            for d in range(5):
                compile_model(m, g, panel[d, ids])
                if primary:
                    ref = nll(m, tk, split)
                polish(m, tk, q[d])
                if primary:
                    ratios.append(math.exp(nll(m, tk, split) - ref))
                z.append(observe(m, x))
            stack = torch.stack(z)
            kl = losses(y, stack).mean(0)
            row["kl"] = float(kl.mean())
            row["paired"] = kl.tolist()
            if primary:
                compile_model(m, g, panel.mean(0)[ids])
                polish(m, tk, q.mean(0))
                mean = observe(m, x)
                row["cost"] = losses(y[:, None], stack[None]).mean(-1).tolist()
                row["mean"] = losses(y, mean).mean(0).tolist()
                row["shuffle"] = losses(y, stack.roll(1, 0)).mean(0).tolist()
                row["ratios"] = ratios
                compile_model(m, g, data["probe_star"][ids])
                ref = nll(m, tk, split)
                polish(m, tk, data["polish_fit_star"])
                row["super_ratio"] = math.exp(nll(m, tk, split) - ref)
                row["super"] = hits(observe(m, x), truth)
                zoo = [
                    observe_after_restore(m, scale, k, d, x)
                    for k in ("ABCD" if confirmed else "ABC")
                    for d in range(5)
                ]
                row["teachers"] = [hits(t, truth) for t in zoo]
                best = int(data["best"])

                def reset(best: int = best) -> None:
                    restore(m, scale, "AB"[best % 2], best // 2)

                reset()
                row["curve"] = curve(m, x, truth, tk, data)
                editor_path = STATE / "editor.safetensors"
                if confirmed:
                    editor = create(m, index, True)
                    editor.load_state_dict(load_file(str(editor_path)))
                else:
                    editor, history = train(m, tk, scale, index, ids, data, True)
                    save_file(editor.state_dict(), str(editor_path))
                    row["files"][editor_path.name] = sha(editor_path)
                row["editor_phi"] = sum(p.numel() for p in editor.parameters())
                assert row["editor_phi"] == row["phi"]
                row["steps"] = STEPS
                reset()
                compile_model(m, editor, data["probe_star"][ids], True)
                polish(m, tk, data["polish_fit_star"])
                row["editor"] = hits(observe(m, x), truth)
                reset()
                polish(m, tk, data["polish_fit_star"], True)
                row["linear"] = hits(observe(m, x), truth)
                m.tie_weights()
                assert m.lm_head.weight is m.model.embed_tokens.weight
            print(name, row["kl"], flush=True)
            results.append(row)
            if not confirmed:
                (STATE / (name + ".json")).write_text(
                    json.dumps(row, sort_keys=True, allow_nan=False)
                )
    return results


def observe_after_restore(m: Any, scale: int, k: str, d: int, x: Tensor) -> Tensor:
    restore(m, scale, k, d)
    return observe(m, x)


def assignment(cost: list[list[float]]) -> dict[str, Any]:
    perms = list(itertools.permutations(range(5)))
    losses = [math.fsum(cost[i][j] for i, j in enumerate(p)) for p in perms]
    if losses.count(min(losses)) != 1:
        return {"accuracy": None, "p": 1.0}
    hits = [sum(i == j for i, j in enumerate(p)) for p in perms]
    best = hits[losses.index(min(losses))]
    return {"accuracy": best / 5, "p": sum(h >= best for h in hits) / 120}
