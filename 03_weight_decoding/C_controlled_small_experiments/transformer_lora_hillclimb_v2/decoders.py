"""Matched observations, validation selection and deterministic inference rules."""

from __future__ import annotations

from copy import deepcopy
from statistics import mean

import torch
from torch import Tensor
from weight_decoding.lora_shared_chart import FreeCore, SharedChart, ridge, safe_step
from weight_decoding.lora_synthesis import PREFIX, SVD, AdapterBank, Synthesizer

BASE = "BaseModel-ZeroLoRA"
SOFT = "UnconstrainedSoftmax-16Op"
GATE = "OldBank+ZeroGate"
PROJ = "ProjectedBank-SameMixture"
FREE = "SharedChart-FreeCore"
RIDGE = "LinearizedProbeLogitRidge+ProbeKLCheck"
MEAN = "Constant-MeanProbe"
SHUFFLE = "Shuffled-Probe"
ARMS = (BASE, SOFT, GATE, PROJ, FREE, RIDGE, PREFIX, MEAN, SHUFFLE)


def grouped(logp: Tensor) -> Tensor:
    p = logp.double()
    rest = (1 - p.exp().sum(-1, keepdim=True)).clamp_min(1e-15).log()
    return torch.cat([p, rest], dim=-1)


def centered(x: Tensor) -> Tensor:
    return (x - x.mean(-1, keepdim=True)).flatten()


class Probes:
    def __init__(self, model, prompts):
        self.model = model
        self.batch = model.encode([(p, "") for p in prompts])
        self.base, self.ids = model.logits(self.batch).log_softmax(-1).topk(32, dim=1)
        assert self.base.shape == (64, 32)

    def response(self, **args):
        return self.model.logits(self.batch, **args).log_softmax(-1).gather(1, self.ids)

    def signature(self, **args):
        return (self.response(**args) - self.base).flatten()

    def loss(self, z, args):
        target = grouped(self.base + z.view_as(self.base))
        pred = grouped(self.response(**args))
        return (target.exp() * (target - pred)).sum(-1).mean()

    def jacobian(self, bank: AdapterBank):
        def response(w):
            return centered(self.signature(delta=bank.operators(w)).view_as(self.base))

        eye = torch.eye(16)
        return torch.stack(
            [
                torch.autograd.functional.jvp(response, torch.zeros(16), e)[1]
                for e in eye
            ],
            dim=1,
        )


def materialize(code, bank, chart):
    if not code:
        return {}
    if "prefix" in code:
        return code
    if "weights" in code:
        return {"delta": bank.operators(code["weights"])}
    return {"delta": chart.decode(code)}


def predict(arm, net, z):
    if arm == PREFIX:
        return {"prefix": net(z)}
    if arm == SOFT:
        return {"weights": net(z)}
    return net(z)[0]


def select(history):
    return min(history, key=lambda row: row["byte_nll"])


class DecoderPanel:
    def __init__(self, probe: Probes, training, signals, plan):
        self.probe, self.signals, self.plan = probe, signals, plan
        self.bank = AdapterBank(training, plan["alpha"])
        self.chart = SharedChart(self.bank, plan["chart_rank"])
        self.j = probe.jacobian(self.bank)
        self.nets = {}
        self.selection = {}

    def args(self, code):
        return materialize(code, self.bank, self.chart)

    @torch.no_grad()
    def validation(self, val, predict_code):
        scores = [
            self.probe.model.evaluate(rows, self.args(predict_code(z)))["byte_nll"]
            for z, rows in val
        ]
        return {"byte_nll": mean(scores), "by_variant": scores}

    def train(self, arm, val):
        torch.random.default_generator.manual_seed(self.plan["seed"])
        net = (
            FreeCore(self.signals, self.chart)
            if arm == FREE
            else Synthesizer(
                SVD if arm == SOFT else PREFIX, self.signals, 16, self.probe.model.width
            )
        )
        opt = torch.optim.AdamW(
            net.parameters(), lr=self.plan["decoder_lr"], foreach=False
        )
        history = []
        for i in range(self.plan["decoder_steps"]):
            z = self.signals[i % 16]
            opt.zero_grad(set_to_none=True)
            args = self.args(predict(arm, net, z))
            loss = self.probe.loss(z, args)
            loss.backward()
            if i == 0 and arm == FREE:
                with torch.no_grad():
                    b = self.probe.batch
                    assert torch.equal(
                        self.probe.model.logits(b), self.probe.model.logits(b, **args)
                    )
                    gradient = float(net.gate.weight.grad.norm())
                    assert gradient > 0
            opt.step()
            if (i + 1) % self.plan["validate_every"] == 0:
                record = {
                    "step": i + 1,
                    **self.validation(val, lambda x: predict(arm, net, x)),
                }
                history.append(record)
                if select(history) is record:
                    best = deepcopy(net.state_dict())
                print(arm, record, flush=True)
        net.load_state_dict(best)
        self.nets[arm] = net.eval()
        self.selection[arm] = {
            "history": history,
            "selected": select(history),
            "parameters": sum(p.numel() for p in net.parameters()),
        }
        if arm == FREE:
            self.selection[arm].update(
                step_zero_exact=True, first_gate_gradient=gradient
            )

    def fit(self, val):
        for arm in (SOFT, FREE, PREFIX):
            self.train(arm, val)
        history = []
        for penalty in self.plan["ridge_penalties"]:
            scores = self.validation(
                val, lambda z, penalty=penalty: self.solve(z, penalty)[0]
            )
            history.append({"penalty": penalty, **scores})
        self.selection[RIDGE] = {"history": history, "selected": select(history)}
        self.penalty = select(history)["penalty"]

    def checked(self, z, w, steps):
        losses = [
            float(self.probe.loss(z, self.args({"weights": w * t}))) for t in steps
        ]
        step = safe_step(steps, losses)
        return {"weights": w * step}, {"step": step, "grid_kl": losses, "steps": steps}

    def solve(self, z, penalty):
        w = ridge(self.j, centered(z.view_as(self.probe.base)), penalty)
        scale = max(1.0, float(w.norm()) / self.plan["ridge_norm_cap"])
        code, log = self.checked(z, w / scale, self.plan["damping"])
        return code, dict(log, clip_factor=1 / scale, raw_l2=float(w.norm()))

    @torch.no_grad()
    def emit(self, z, shifted):
        w = self.nets[SOFT](z)
        gated, gate_log = self.checked(z, w, self.plan["gate_grid"])
        cores, gates = self.nets[FREE](z)
        codes = {
            BASE: {},
            SOFT: {"weights": w},
            GATE: gated,
            PROJ: self.chart.coordinates(gated["weights"]),
            FREE: cores,
            PREFIX: {"prefix": self.nets[PREFIX](z)},
        }
        logs = {a: {} for a in ARMS}
        logs[GATE] = gate_log
        logs[PROJ] = {"step": gate_log["step"], "weights": gated["weights"].tolist()}
        logs[FREE] = {"gates": gates.tolist()}
        control = {RIDGE: z, MEAN: self.signals.mean(0), SHUFFLE: shifted}
        for arm, signal in control.items():
            codes[arm], logs[arm] = self.solve(signal, self.penalty)
        for arm, code in codes.items():
            args = self.args(code)
            tensors = args.get("delta", args)
            logs[arm].update(
                probe_kl=float(self.probe.loss(z, args)),
                update_frobenius=sum(float(t.square().sum()) for t in tensors.values())
                ** 0.5,
            )
            w = code.get("weights") if arm != PROJ else gated["weights"]
            if w is not None:
                p = w.abs() / w.abs().sum().clamp_min(1e-20)
                logs[arm].update(
                    entropy=float(-torch.special.xlogy(p, p).sum()),
                    max_abs=float(w.abs().max()),
                    l2=float(w.norm()),
                    coefficients=w.tolist(),
                )
            if arm in (SOFT, GATE, PROJ, FREE, PREFIX):
                net = self.nets[SOFT if arm in (GATE, PROJ) else arm]
                logs[arm]["clipped_inputs"] = int(
                    (((z - net.center) / net.scale).abs() > 5).sum()
                )
        return codes, logs
