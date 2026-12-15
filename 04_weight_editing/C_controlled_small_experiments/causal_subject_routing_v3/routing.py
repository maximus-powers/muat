"""Keep the subject write site, contexts and live replay identical across solvers."""

# Configure thread limits and historical imports before loading torch.
from protocol_v3 import BOUNDED, DIRECT, UNCAPPED, control_prompts

# isort: split

import torch
from contexts import Panel
from editing import Batch
from hill_protocol import target_id
from torch.nn import functional as F


class SubjectPanel(Panel):
    def __init__(self, lm, rows, settings, anchors, controls):
        Batch.__init__(self, lm, rows)
        self.prompts = [r.prompts()[0] for r in rows]
        self.prefixes = settings["prefixes"]
        assert len(self.prefixes) == 6 and self.prefixes[0] == ""
        self.sites = {}
        for i, row in enumerate(rows):
            for text in [p + self.prompts[i] for p in self.prefixes] + row.prompts()[
                1:
            ]:
                assert target_id(lm.ids, text, row.target) == self.labels[i]
            for prefix in self.prefixes:
                text = prefix + self.prompts[i]
                end = text.index(row.subject) + len(row.subject)
                offsets = lm.tok.encode(text, add_special_tokens=False).offsets
                pos = next(j for j, (a, b) in enumerate(offsets) if a < b == end)
                assert pos < len(offsets) - 1
                self.sites[text] = pos
        self.para_base = lm.logits(self.paras).argmax(1)
        self.controls = control_prompts(controls)
        self.control_base = lm.logits(self.controls)
        self.anchors = anchors
        self.base_loss = lm.losses(anchors)

    def fit_subject(self, retained, metrics):
        # The inherited fitter averages retained subject keys, injects each
        # rounded replacement, and subtracts its realized effect before refit.
        return self.fit_live(retained, metrics, context=True, rho=0.25)


@torch.enable_grad()
def profile(panel) -> dict:
    """A gradient at an output coordinate equals its additive intervention derivative."""
    lm = panel.lm
    ids, mask, last = panel.batch
    site = (panel.index, torch.tensor([panel.sites[t] for t in panel.prompts]))
    assert (site[1] < last).all()
    outputs = []

    def capture(module, args, out):
        outputs.append(out.requires_grad_(True))

    with lm.hooks(dict.fromkeys(range(len(lm.layers)), capture)):
        logits = lm.head(lm.hidden(ids, mask)[panel.index, last])
        loss = F.cross_entropy(logits, panel.labels, reduction="sum")
        grads = torch.autograd.grad(loss, outputs)
    norms = torch.stack([g[site].norm(dim=1) for g in grads])
    scales = torch.stack([h.detach()[site].norm(dim=1) for h in outputs])
    same = grads[-1][panel.index, last].norm(dim=1)
    zero = grads[-1][site].abs().max().item()
    assert zero == 0.0 and same.min() > 1e-6 and norms[-2].min() > 1e-6
    return {
        "A_terminal_subject_max_abs": zero,
        "B_terminal_last_min_l2": same.min().item(),
        "C_penultimate_subject_min_l2": norms[-2].min().item(),
        "subject_grad_l2": norms.tolist(),
        "subject_activation_l2": scales.tolist(),
        "terminal_last_l2": same.tolist(),
        "sensitivity": (norms.double() * scales.double()).mean(1).tolist(),
        "subject_positions": site[1].tolist(),
        "final_positions": last.tolist(),
    }


def project(delta, budget):
    scale = budget / delta.norm(dim=1, keepdim=True).clamp_min(1e-30)
    return delta * scale.clamp(max=1)


@torch.enable_grad()
def targets(panel, block: int, solver: str, rho: float):
    """One shared delta per item. Norm scale averages its six Base site norms."""
    if solver not in (DIRECT, BOUNDED, UNCAPPED):
        raise ValueError(solver)
    n = len(panel.labels)
    ids, mask, last, site, count = panel.inputs(tuple(range(n)), True)
    lm = panel.lm
    delta = torch.zeros((n, lm.head.weight.size(1)), requires_grad=True)
    saved = delta.detach().clone()
    best = torch.full((n,), torch.inf)
    norms = []
    projected = torch.zeros(n, dtype=torch.long)

    def inject(module, args, out):
        if not norms:
            norms.append(
                out.detach()[site].norm(dim=1).view(n, count).mean(1, keepdim=True)
            )
        result = out.clone()
        result[site] = out[site] + delta.repeat_interleave(count, dim=0)
        return result

    with lm.hooks({block: inject}):
        for step in range(21):
            h = lm.hidden(ids, mask)[site[0], last]
            logits = lm.head(h)
            budget = rho * norms[0]
            if solver == DIRECT:
                with torch.no_grad():
                    p = logits.softmax(1).view(n, count, -1).mean(1)
                    raw = lm.head.weight[panel.labels] - p @ lm.head.weight
                    saved = F.normalize(raw, dim=1) * budget
                    return saved.T.double(), {
                        "budget": budget.flatten().tolist(),
                        "delta_l2": saved.norm(dim=1).tolist(),
                        "raw_l2": raw.norm(dim=1).tolist(),
                    }
            loss = (
                F.cross_entropy(
                    logits, panel.labels.repeat_interleave(count), reduction="none"
                )
                .view(n, count)
                .mean(1)
            )
            if step == 0:
                initial = loss.detach().tolist()
            with torch.no_grad():
                improved = loss < best
                saved[improved] = delta[improved]
                best[improved] = loss[improved]
            if step < 20:
                (grad,) = torch.autograd.grad(loss.sum(), delta)
                with torch.no_grad():
                    delta.sub_(
                        F.normalize(grad, dim=1) * (norms[0] * 0.15) * (1 - step / 20)
                    )
                    if solver == BOUNDED:
                        projected += delta.norm(dim=1) > budget.flatten()
                        delta.copy_(project(delta, budget))
                        assert (
                            delta.norm(dim=1) <= budget.flatten() * (1 + 1e-6)
                        ).all()
    return saved.T.double(), {
        "initial_nll": initial,
        "best_nll": best.tolist(),
        "budget": budget.flatten().tolist(),
        "delta_l2": saved.norm(dim=1).tolist(),
        "projected_steps": projected.tolist(),
    }
