"""Learn a smooth shared prior and a centered differential on fit structures."""

import random
from functools import lru_cache
from typing import NamedTuple, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from canonicalize import Shape, Weights, Witness, canonicalize, logits, restore
from corpus import (
    Subject,
    development,
    encode,
    gauge_probes,
    panel,
    projection,
    prose,
    prose_rows,
    response,
    vocab,
)
from decoder import K, UniversalAnyToAnyDecoder, fingerprint, particle_sets, transport
from fitting import UPDATES, decoder, load
from teachers import STATE

MODES = ("q", "k", "v", "o", "gate", "up", "down")


class ResidualDecoder(UniversalAnyToAnyDecoder):
    def __init__(self, prior: UniversalAnyToAnyDecoder) -> None:
        super().__init__()
        self.load_state_dict(prior.state_dict())
        self.requires_grad_(False)
        self.bank = nn.Parameter(torch.zeros(2, 7, 480, K))
        self.lexicon = nn.Parameter(torch.zeros(2, 2, 256, K))
        self.features = nn.Sequential(
            nn.Linear(8 * 256, 128), nn.SiLU(), nn.Linear(128, 9 * K, bias=False)
        )
        nn.init.zeros_(self.output_projection.weight)
        self.directions = nn.Parameter(torch.randn(9, 480, 1) * 0.3)
        self.cache: dict[Shape, Weights] = {}

    @property
    def output_projection(self) -> nn.Linear:
        return cast(nn.Linear, self.features[-1])

    def forward(
        self, y: Tensor | None, a: Shape, token_bytes: tuple[bytes, ...] | None = None
    ) -> Weights:
        if token_bytes is None:
            if a not in self.cache:
                self.cache[a] = super().forward(None, a)
            w = self.cache[a].copy()
        else:
            w = super().forward(None, a, token_bytes)
        device = str(self.bank.device)
        f = self.features
        mod = (
            torch.zeros(9, K, device=device)
            if y is None
            else (
                f(10 * (y - self.prior).flatten())
                - f(torch.zeros_like(self.prior).flatten())
            ).view(9, K)
        )
        delta = self.directions * mod[:, None, : a.d] * (0.1 * (96 / a.d) ** 0.5)
        tokens = indices(vocab(a.vocab) if token_bytes is None else token_bytes, device)
        for j, name in enumerate(("embed", "head")):
            first = self.lexicon[j, 0, :, : a.d] + delta[7 + j, :256]
            last = self.lexicon[j, 1, :, : a.d]
            w[name] = (
                w[name] + first[tokens[:, 0]] + last[tokens[:, 1]] * tokens[:, 2, None]
            )
        tau = (torch.arange(a.layers, device=device) + 0.5) / a.layers
        field = (
            torch.lerp(
                self.bank[0, :, :, : a.d],
                self.bank[1, :, :, : a.d],
                tau[:, None, None, None],
            )
            + delta[None, :7]
        )
        for i in range(a.layers):
            for j, name in enumerate(MODES):
                key = f"{i}.{name}"
                out = name in ("down", "o")
                count = w[key].shape[1 if out else 0]
                rows = field[i, j, :count]
                if count > 480:
                    rows = F.interpolate(
                        rows.T[None], size=count, mode="linear", align_corners=False
                    )[0].T
                w[key] = w[key] + (rows.T / a.layers if out else rows)
        return w


@lru_cache(None)
def indices(table: tuple[bytes, ...], device: str) -> Tensor:
    return torch.tensor([(b[0], b[-1], int(len(b) > 1)) for b in table], device=device)


@lru_cache(None)
def endings(size: int, device: str) -> tuple[Tensor, Tensor]:
    prompts = [" ".join(prose(7, i).split()[:5]) + " " for i in range(512)]
    encoded = [torch.tensor(encode(p, size)) for p in prompts]
    return torch.nn.utils.rnn.pad_sequence(encoded, batch_first=True).to(
        device
    ), torch.tensor([len(row) - 1 for row in encoded], device=device)


def prose_response(w: Weights, a: Shape, idx: Tensor) -> Tensor:
    device = str(idx.device)
    rows, last = endings(a.vocab, device)
    scores = logits(w, a, rows[idx])
    return scores[torch.arange(len(idx), device=device), last[idx]].softmax(
        -1
    ) @ projection(a.vocab, device)


class Sample(NamedTuple):
    subject: Subject
    raw: Weights
    section: Weights
    witness: Witness | None
    y: Tensor


def sample(s: Subject, w: Weights, pinned: bool) -> Sample:
    device = str(w["embed"].device)
    y = fingerprint(response(w, s.a, panel(4, 128, device)[0]))
    if not pinned:
        return Sample(s, w, w, None, y)
    c, g = canonicalize(
        {k: v.double() for k, v in w.items()}, s.a, gauge_probes(device)
    )
    return Sample(s, w, c, g, y)


def differential(base: Sample, desired: Weights, source: Weights) -> Weights:
    proposal = base.section.copy()
    for k, v in base.section.items():
        if v.ndim == 2:
            change = desired[k] - source[k]
            proposal[k] = v + change * torch.clamp(
                0.015 * v.norm() / change.norm().clamp_min(1e-10), max=1.0
            )
    if base.witness is not None:
        proposal = restore(proposal, base.subject.a, base.witness)
    return {k: v.float() for k, v in proposal.items()}


def loss_terms(
    net: ResidualDecoder,
    base: Sample,
    donor: Sample,
    x: Tensor,
    idx: Tensor,
    match: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    a, b = base.subject.a, donor.subject.a
    w = net.generate(donor.y, a)
    reference = net.generate(base.y, a)

    def divergence(pred: Tensor, truth: Tensor) -> Tensor:
        return F.kl_div(pred.clamp_min(1e-12).log(), truth, reduction="batchmean")

    teacher = response(donor.raw, b, x)
    transfer = divergence(response(w, a, x), teacher)
    prose_kl = divergence(prose_response(w, a, idx), prose_response(donor.raw, b, idx))
    rows = prose_rows(a.vocab, 7, 512, str(idx.device))[idx]
    fluency = F.cross_entropy(
        logits(w, a, rows[:, :-1]).flatten(0, 1), rows[:, 1:].flatten()
    )
    changed = differential(base, w, reference)
    edited = response(changed, a, x)
    selected = torch.arange(len(x), device=x.device) % 8 == donor.subject.domain
    acquisition = divergence(edited[selected], teacher[selected])
    retention = divergence(
        edited[~selected], response(base.raw, a, x)[~selected]
    ) + divergence(prose_response(changed, a, idx), prose_response(base.raw, a, idx))
    sets = sum(
        transport(j, k.float(), match)
        for j, k in zip(
            particle_sets(reference, a), particle_sets(base.section, a), strict=True
        )
    )
    return (
        transfer,
        fluency + 0.25 * prose_kl,
        acquisition + 3 * retention,
        cast(Tensor, sets),
    )


def optimize(name: str) -> dict[str, object]:
    seed_arm = {"cross": "pooled", "unmatched": "raw", "scarce": "native"}[name]
    torch.manual_seed(6247)
    torch.set_float32_matmul_precision("highest")
    net = ResidualDecoder(decoder(seed_arm)).cuda()
    split = development()
    fit = split["native"] if name == "scarce" else split["pool"] + split["native"]
    data = [sample(s, load(s, "cuda"), name != "unmatched") for s in fit]
    shapes = sorted({s.a for s in fit})
    rng = random.Random(95)
    optimizer = torch.optim.AdamW(
        [p for p in net.parameters() if p.requires_grad], lr=0.003
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, UPDATES, eta_min=0.00025
    )
    tasks = panel(6, 512, "cuda")[0].view(64, 8, -1)
    trace = []
    pairs = []
    for step in range(UPDATES):
        if step % len(data) == 0:
            rng.shuffle(data)
        donor = data[step % len(data)]
        dst = rng.choice([a for a in shapes if a != donor.subject.a] or shapes)
        base = rng.choice(
            [
                s
                for s in data
                if s.subject.a == dst and s.subject.domain != donor.subject.domain
            ]
        )
        pairs.append((base.subject.seed, donor.subject.seed))
        batch = tasks[torch.randint(64, (8,), device="cuda")].flatten(0, 1)
        idx = torch.randint(512, (24,), device="cuda")
        terms = loss_terms(net, base, donor, batch, idx, name != "unmatched")
        task, language, editing, matching = terms
        loss = task + language + 0.2 * editing + 0.05 * matching
        optimizer.zero_grad(set_to_none=True)
        torch.autograd.backward(loss)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        sched.step()
        if step % 206 == 0 or step == UPDATES - 1:
            trace.append([float(t.detach()) for t in terms])
            print(name, step, trace[-1], flush=True)
    with (STATE / f"{name}.pt").open("xb") as file:
        torch.save(net.state_dict(), file)
    return {
        "seeds": [s.seed for s in fit],
        "pairs": pairs,
        "updates": UPDATES,
        "loss_trace": trace,
    }


def learned(name: str) -> ResidualDecoder:
    net = ResidualDecoder(UniversalAnyToAnyDecoder()).cuda()
    net.load_state_dict(torch.load(STATE / f"{name}.pt", weights_only=True))
    return net.eval()
