"""Run with python -B -m tooling.prescale_readiness.consistent_fidelity_benchmark."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import time
import urllib.request
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from importlib import import_module
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .behavioral_fidelity import (
    single_pass_behavioral_fidelity,
    teacher_competence_gate,
)

Record = dict[str, Any]
Operator = dict[tuple[int, str], Tensor]
Hook = Callable[[torch.nn.Module, tuple[Tensor, ...], Tensor], Tensor]

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOCKS = ROOT / ".local_agent_state/overnight"
EDIT = ROOT / "04_weight_decoding"
STUDY = EDIT / "C_controlled_small_experiments/causal_subject_routing_v3"
SUMMARY = HERE / "consistent_fidelity_summary.json"
PILOT = HERE / "consistent_fidelity_length_pilot.json"
PILOT_SHA256 = "e4603edf97434b2caf169ed811dbd8bc7c5d7b6bd98885b820d4532740a2d4c1"
MANIFEST = (
    STUDY.with_name("multiblock_collateral_hillclimb_v2")
    / "frozen_track4b_manifest.json"
)
MANIFEST_SHA256 = "21675cd98210aad0daffea835e0e2f116f8b5f48543a445a935e71950d1a8873"
REPORT = HERE / "consistent_fidelity_report.md"
PYTHIA = "EleutherAI/pythia-70m"
SMOL = "HuggingFaceTB/SmolLM2-135M"
PINS = {
    PYTHIA: "a39f36b100fe8a5377810d56c3f4789b9c53ac42",
    SMOL: "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
}
HARD = "HardNullspace32Tok_Late"
SOFT = "SoftTikhonov11520Tok_EarlyMid"


@contextmanager
def lock(name: str) -> Iterator[None]:
    LOCKS.mkdir(parents=True, exist_ok=True)
    with (LOCKS / f"{name}.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def pinned_json(path: Path, expected: str) -> Record:
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"Unexpected digest for {path.name}")
    return cast(Record, json.loads(payload))


def length_pilot() -> Record:
    return pinned_json(PILOT, PILOT_SHA256)


def fetch_checkpoint(cache: Path, repo: str, spec: Record) -> Path:
    """Fetch only the files identified by the pinned study manifest."""
    if spec["revision"] != PINS[repo] or set(spec["sha256"]) != {
        "config.json",
        "tokenizer.json",
        "model.safetensors",
    }:
        raise ValueError("Unexpected checkpoint manifest")
    folder = cache / repo
    folder.mkdir(parents=True)
    for name, expected in spec["sha256"].items():
        path = folder / name
        url = f"https://huggingface.co/{repo}/resolve/{PINS[repo]}/{name}"
        for attempt in range(3):
            if shutil.disk_usage(cache.parent).free < 26 * 2**30:
                raise OSError("Insufficient disk space for scratch")
            try:
                with (
                    urllib.request.urlopen(url, timeout=90) as response,
                    path.open("wb") as out,
                ):
                    shutil.copyfileobj(response, out, 4 * 2**20)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected checkpoint digest for {repo}/{name}")
    return folder


@contextmanager
def checkpoints(
    repos: Iterable[str], *, scratch: Path | None = None
) -> Iterator[tuple[Record, Record]]:
    """The frozen LM wrapper uses local files, trust_remote_code=False,
    use_safetensors=True and weights_only=True.
    """
    prior = pinned_json(MANIFEST, MANIFEST_SHA256)
    if scratch is not None:
        scratch.mkdir(parents=True, exist_ok=True)
    with (
        lock("hf_weight_cache"),
        tempfile.TemporaryDirectory(prefix="muat_fidelity_", dir=scratch) as directory,
    ):
        cache = Path(directory)
        sys.dont_write_bytecode = True
        sys.path[:0] = [str(STUDY), str(EDIT / "weight-decoding/src")]
        import_module("protocol_v3")  # Registers the frozen study modules.

        for key in ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_XET_CACHE"):
            os.environ[key] = str(cache)
        LM = import_module("models").LM

        models = {
            repo: LM(fetch_checkpoint(cache, repo, prior["models"][repo]))
            for repo in repos
        }
        yield models, prior


@dataclass
class Reading:
    logits: Tensor
    states: list[Tensor]


@torch.no_grad()
def read(lm: Any, ids: Tensor, mask: Tensor) -> Reading:
    """Hook raw block outputs, including the residual before final normalization."""
    states: list[Tensor] = []

    def record(
        module: torch.nn.Module,
        args: tuple[Tensor, ...],
        out: Tensor | tuple[Tensor, ...],
    ) -> None:
        states.append((out if isinstance(out, Tensor) else out[0]).cpu())

    with ExitStack() as stack:
        for layer in lm.trunk.layers:
            stack.callback(layer.register_forward_hook(record).remove)
        h = lm.hidden(ids[:, :-1], mask[:, :-1])
        return Reading(lm.head(h).cpu(), states)


def compare(a: Reading, b: Reading, ids: Tensor, mask: Tensor) -> Record:
    return asdict(
        single_pass_behavioral_fidelity(
            a.logits,
            b.logits,
            ids[:, 1:].cpu(),
            mask[:, 1:].bool().cpu(),
            a.states,
            b.states,
        )
    )


@torch.no_grad()
def editing(lm: Any, repo: str, prior: Record) -> Record:
    covariance = import_module("covariance")
    panels = import_module("panels")
    routing = import_module("routing")
    Calibration = import_module("editing").Calibration
    from weight_editing.loeo_attribution import attribute

    cfg = json.loads((STUDY / "results/dev_4c_freeze_manifest.json").read_text())[
        "models"
    ][repo]
    fixed = prior["models"][repo]["editing"]["fixed"]
    rows, english = panels.associations(False)[24:], panels.anchors(False)
    assert len(rows) == 32 and len(english) == 64 and len(panels.anchors(True)) == 32
    # The historical constructor also scores any anchors passed to it. Leave the
    # evaluation panel unopened here and use a development-only placeholder.
    panel = routing.SubjectPanel(
        lm, rows, prior["settings"], panels.anchors(True)[:1], ["Lisbon"]
    )
    ids, mask, _ = lm.batch(english)
    base = read(lm, ids, mask)
    result = {}
    for arm in (HARD, SOFT):
        clock = time.perf_counter()
        bounded = arm == SOFT
        blocks = cfg["EarlyMidRoute" if bounded else "LateRoute"]
        metrics = calibration = None
        if bounded:
            cov, count = covariance.moments(lm, blocks)
            assert count == 11520
            keys = lm.observe([a.prompts()[0] for a in panels.associations(True)])[0]
            metrics = covariance.calibrations(cov, keys, fixed, cfg["lambda"])
            panel.subject, _ = routing.targets(
                panel, blocks[0], routing.BOUNDED, cfg["rho"]
            )
        else:
            calibration = Calibration(lm, 0.0)
        full: Record = {}

        def evaluate(
            retained: tuple[int, ...],
            bounded: bool = bounded,
            metrics: Any = metrics,
            calibration: Any = calibration,
            blocks: Sequence[int] = blocks,
            full: Record = full,
        ) -> tuple[list[bool], list[float]]:
            if bounded:
                weights = panel.fit_subject(retained, metrics)
                with panel.apply(weights, True):
                    logits = lm.logits(panel.prompts)
            else:
                weights, logits = panel.fit(
                    calibration, blocks, fixed["ridge"], retained
                )
            logp = logits.double().log_softmax(1)[panel.index, panel.labels]
            if len(retained) == 32:
                full.update(weights=weights, logp=logp)
            return panel.hits(logits).tolist(), logp.tolist()

        stats = attribute(32, evaluate)
        shift = (
            full["logp"] - panel.base.double().log_softmax(1)[panel.index, panel.labels]
        )
        with panel.apply(full["weights"], bounded):
            scores = compare(base, read(lm, ids, mask), ids, mask)
        result[arm] = dict(
            **scores,
            blocks=blocks,
            anchor_passages=64,
            covariance_tokens=11520 if bounded else 32,
            cutoff=None if bounded else 0.0,
            damping=cfg["lambda"] if bounded else None,
            step_cap=0.25 if bounded else None,
            base_ppl=math.exp(scores["target_token_nll"]),
            anchor_ppl=math.exp(scores["candidate_token_nll"]),
            mean_target_logp_shift=float(shift.mean()),
            target_logp_shifts=shift.tolist(),
            exact_flips=sum(stats.flips),
            strict_loeo=sum(stats.causal),
            flips=stats.flips,
            causal=stats.causal,
        )
        print(
            repo,
            arm,
            sum(stats.flips),
            sum(stats.causal),
            result[arm]["anchor_ppl"],
            time.perf_counter() - clock,
            flush=True,
        )
    return result


def write_json(data: Record) -> None:
    SUMMARY.write_text(
        json.dumps(data, allow_nan=False, indent=2, sort_keys=True) + "\n"
    )


DOMAINS = ("JSON", "SQL", "Python", "Science")
# Split-specific numeric identifiers make the populations disjoint before sampling.
SPLITS = {
    "teacher_train": (100, 160),
    "probe_panel": (300, 8),
    "decoder_val_sequences": (400, 16),
    "heldout_eval_sequences": (600, 32),
}
MIXTURES = (
    (0.8, 0.1, 0.1),
    (0.1, 0.8, 0.1),
    (0.1, 0.1, 0.8),
    (0.35, 0.30, 0.35),
    (0.66, 0.24, 0.10),
    (0.10, 0.24, 0.66),
)
ARMS = (
    "Base",
    "MeanAdapter",
    "SameDomainSiblingProbeControl",
    "ClosedFormProbeRidge",
    "ProbeKLRefined",
)


def passage(domain: int, style: int, n: int) -> str:
    if domain == 0:
        field, value = (("status", "ready"), ("type", "event"), ("role", "admin"))[
            style
        ]
        return f'{{"id": {n}, "{field}": "{value}", "active": true, "count": 4, "version": 2}}'
    if domain == 1:
        key, table, flag = (
            ("email", "users", "active"),
            ("price", "orders", "paid"),
            ("title", "books", "visible"),
        )[style]
        return f"SELECT id, {key} FROM {table} WHERE id = {n} AND {flag} = 1 ORDER BY id DESC LIMIT 5 OFFSET 0;"
    if domain == 2:
        func, word, op = (
            ("double", "Double", "* 2"),
            ("increment", "Increment", "+ 1"),
            ("square", "Square", "* x"),
        )[style]
        return f'def {func}_{n}(x: int) -> int:\n    """{word} the input."""\n    return x {op}'
    unit, scale, dest = (
        ("meter", 100, "centimeters"),
        ("kilogram", 1000, "grams"),
        ("minute", 60, "seconds"),
    )[style]
    return f"Measurement {n}: One {unit} equals {scale} {dest}. The speed of light in vacuum is 299792458 meters per second."


def texts(split: str, domain: int) -> list[str]:
    start, count = SPLITS[split]
    return [passage(domain, i % 3, start + i) for i in range(count)]


@dataclass(frozen=True)
class Subject:
    domain: int
    role: str
    style: int
    seed: int


def subjects(weak: bool = False) -> list[Subject]:
    return [
        Subject(d, role, style, 20261215 + 100 * style + d)
        for style, role in (
            [(6, "weak")]
            if weak
            else enumerate(("bank", "bank", "bank", "validation", "test", "test"))
        )
        for d in range(4)
    ]


def samples(subject: Subject, n: int) -> list[str]:
    start, count = SPLITS["teacher_train"]
    rng = np.random.default_rng(subject.seed)
    weights = None if subject.role == "weak" else MIXTURES[subject.style]
    return [
        passage(subject.domain, s, k)
        for s, k in zip(
            rng.choice(3, n, p=weights),
            rng.integers(start, start + count, n),
            strict=True,
        )
    ]


@contextmanager
def applied(lm: Any, ops: Operator) -> Iterator[None]:
    def change(delta: Tensor) -> Hook:
        return lambda module, args, out: out + F.linear(args[0], delta)

    with ExitStack() as stack:
        for (block, name), value in ops.items():
            layer = (
                lm.layers[block]
                if name == "mlp"
                else lm.trunk.layers[block].attention.query_key_value
            )
            stack.callback(layer.register_forward_hook(change(value)).remove)
        yield


def train(lm: Any, group: Sequence[Subject], weak: bool) -> list[Operator]:
    """Independent AdamW states packed along the subject dimension."""
    steps, batch, lr = (24, 8, 0.003) if weak else (160, 1, 0.0015)
    layers = [5] if weak else [2, 3, 4, 5]
    size = len(group)
    width = lm.head.in_features
    heads = lm.model.config.num_attention_heads
    generators = [torch.Generator().manual_seed(s.seed) for s in group]
    factors = {}
    for block in layers:
        for name in ("mlp", "q", "v") if weak else ("mlp",):
            dim = lm.layers[block].in_features if name == "mlp" else width
            a = torch.stack(
                [torch.randn(dim, 8, generator=g) for g in generators]
            ) / math.sqrt(dim)
            factors[block, name] = (
                a.to("mps").requires_grad_(),
                torch.zeros(size, 8, width, device="mps", requires_grad=True),
            )
    optimizer = torch.optim.AdamW(
        [p for pair in factors.values() for p in pair], lr=lr, foreach=False
    )
    rows = [text for subject in group for text in samples(subject, steps * batch)]
    ids, mask, last = lm.batch(rows)
    labels = ids[:, 1:].masked_fill(~mask[:, 1:].bool(), -100)
    if weak:
        # Six-token continuation task, with the historical single-block optimizer budget.
        labels.masked_fill_(
            torch.arange(labels.size(1))[None, :] < last[:, None] - 6, -100
        )

    def pack(t: Tensor) -> Tensor:
        return (
            t.reshape(size, steps, batch, -1)
            .transpose(0, 1)
            .reshape(steps, size * batch, -1)
            .contiguous()
            .to("mps")
        )

    inputs, targets = pack(ids[:, :-1]), pack(labels)

    def project(x: Tensor, block: int, name: str) -> Tensor:
        a, b = factors[block, name]
        return 2 * torch.bmm(torch.bmm(x.reshape(size, -1, x.size(-1)), a), b).reshape(
            *x.shape[:-1], width
        )

    def adapt(block: int) -> Hook:
        def add(
            module: torch.nn.Module, args: tuple[Tensor, ...], out: Tensor
        ) -> Tensor:
            return out + project(args[0], block, "mlp")

        return add

    def qv(module: torch.nn.Module, args: tuple[Tensor, ...], out: Tensor) -> Tensor:
        q, v = [
            torch.unflatten(project(args[0], 5, key), -1, (heads, -1))
            for key in ("q", "v")
        ]
        return out + torch.stack((q, torch.zeros_like(q), v), dim=-2).flatten(-3)

    with ExitStack() as stack:
        for block in layers:
            stack.callback(lm.layers[block].register_forward_hook(adapt(block)).remove)
        if weak:
            stack.callback(
                lm.trunk.layers[5]
                .attention.query_key_value.register_forward_hook(qv)
                .remove
            )
        for x, y in zip(inputs, targets, strict=True):
            optimizer.zero_grad(set_to_none=True)
            # Right padding is causally invisible at scored positions.
            h = lm.trunk(x, use_cache=False).last_hidden_state
            loss = F.cross_entropy(
                lm.head(h).flatten(0, 1), y.flatten(), reduction="none"
            ).view(size, -1)
            (loss.sum(1) / (y.view(size, -1) != -100).sum(1)).sum().backward()
            optimizer.step()
    ops = {
        key: 2 * torch.bmm(a.detach(), b.detach()).transpose(1, 2).contiguous()
        for key, (a, b) in factors.items()
    }
    if weak:
        q, v = [
            torch.unflatten(ops.pop((5, key)), 1, (heads, -1)) for key in ("q", "v")
        ]
        ops[5, "qv"] = torch.stack([q, torch.zeros_like(q), v], dim=2).flatten(1, 3)
    return [{key: value[i] for key, value in ops.items()} for i in range(size)]


@torch.no_grad()
def validate(lm: Any, group: Sequence[Subject], ops: Sequence[Operator]) -> Record:
    batches = [lm.batch(texts("decoder_val_sequences", d)) for d in range(4)]

    def loss(d: int, op: Operator) -> float:
        ids, mask, _ = batches[d]
        with applied(lm, op):
            h = lm.trunk(ids[:, :-1].to("mps"), use_cache=False).last_hidden_state
            labels = ids[:, 1:].masked_fill(~mask[:, 1:].bool(), -100)
            return float(
                F.cross_entropy(lm.head(h).flatten(0, 1), labels.to("mps").flatten())
            )

    base = [loss(d, {}) for d in range(4)]
    losses = [loss(s.domain, op) for s, op in zip(group, ops, strict=True)]
    references = [base[s.domain] for s in group]
    gate = asdict(teacher_competence_gate(losses, references))
    print(gate["reason"], gate["relative_gains"], flush=True)
    return {
        "teachers": [asdict(s) for s in group],
        "teacher_losses": losses,
        "base_losses": references,
        "gate": gate,
    }


class ProbeBank:
    """Read a subject once. All coordinate proposals query only a bank mixture."""

    def __init__(self, lm: Any, bank: Sequence[Operator]) -> None:
        self.lm = lm
        self.operators = {key: torch.stack([op[key] for op in bank]) for key in bank[0]}
        panel = [t for d in range(4) for t in texts("probe_panel", d)]
        ids, _, last = lm.batch(panel)
        self.inputs = ids[:, :-1].to("mps")
        self.row = torch.arange(32, device="mps")[:, None]
        start = torch.arange(32) * 7 % (last - 5)
        self.col = (start[:, None] + torch.arange(6)).to("mps")
        self.base = self.observe({})
        self.design = torch.stack(
            [(self.observe(op) - self.base).flatten().cpu() for op in bank]
        ).double()
        self.gram = (self.design @ self.design.T / self.design.size(1)).numpy()

    def observe(self, op: Operator) -> Tensor:
        with applied(self.lm, op):
            h = self.lm.trunk(self.inputs, use_cache=False).last_hidden_state
            logits: Tensor = self.lm.head(h[self.row, self.col])
            return logits.flatten(0, 1).log_softmax(-1)

    def mix(self, w: Sequence[float] | np.typing.NDArray[np.float64]) -> Operator:
        weights = torch.tensor(w, dtype=torch.float32, device="mps")
        return {
            key: (weights @ stack.flatten(1)).reshape(stack.shape[1:])
            for key, stack in self.operators.items()
        }

    def decode(
        self, op: Operator, penalties: Sequence[float], steps: Sequence[float]
    ) -> list[Record]:
        nnls = import_module("scipy.optimize").nnls

        target = self.observe(op)
        probs = target.exp()
        rhs = (
            self.design
            @ (target - self.base).flatten().cpu().double()
            / self.design.size(1)
        ).numpy()

        def kl(q: Tensor) -> float:
            value = float((probs * (target - q)).sum(1).mean())
            if not math.isfinite(value):
                raise ArithmeticError("Nonfinite probe KL")
            return value

        base = kl(self.base)
        trials = []
        for penalty in penalties:
            # Solve the conic quadratic by NNLS on a small Cholesky factor.
            lower = np.linalg.cholesky(self.gram + penalty * np.eye(12))
            w = nnls(lower.T, np.linalg.solve(lower, rhs))[0]
            raw = kl(self.observe(self.mix(w)))
            if raw >= base:
                w = np.zeros_like(w)
            start = min(base, raw)
            for step in steps:
                best, weights = start, w
                for i in np.argsort(-w, kind="stable")[:4]:
                    for sign in (-1, 1):
                        trial = w.copy()
                        trial[i] = max(0, w[i] + step * sign)
                        if trial[i] == w[i]:
                            continue
                        score = kl(self.observe(self.mix(trial)))
                        if score < best:
                            best, weights = score, trial
                trials.append(
                    {
                        "penalty": penalty,
                        "step": step,
                        "base_kl": base,
                        "raw_kl": raw,
                        "ridge_kl": start,
                        "refined_kl": best,
                        "ridge": w.tolist(),
                        "refined": weights.tolist(),
                    }
                )
        return trials


def cross_domain_pair(domain: int) -> tuple[int, int]:
    """Preserve test mixture A or B while cycling to the next domain."""
    other = (domain + 1) % len(DOMAINS)
    return other, other + len(DOMAINS)


def macro(items: Sequence[Record]) -> Record:
    return {
        key: np.mean([row[key] for row in items], axis=0).tolist()
        for key in items[0]
        if key != "total_tokens"
    }


@torch.no_grad()
def score_pairs(
    lm: Any,
    bank: ProbeBank,
    plans: Sequence[Record],
    held: Sequence[Operator],
    weak: Sequence[Operator],
) -> tuple[Record, dict[str, Record]]:
    from .behavioral_fidelity import swap_from_totals, swap_sequence_totals

    details: dict[str, Record] = {}
    totals: dict[str, list[Tensor]] = {arm: [] for arm in ARMS}
    for d, domain in enumerate(DOMAINS):
        ids, mask, _ = lm.batch(texts("heldout_eval_sequences", d))
        ids, mask = ids.to("mps"), mask.to("mps")

        def observe(op: Operator, ids: Tensor = ids, mask: Tensor = mask) -> Reading:
            with applied(lm, op):
                return read(lm, ids, mask)

        a, b = d, d + len(DOMAINS)
        targets = [observe(held[i]) for i in (a, b)]
        base = observe({})
        mean = observe(bank.mix(np.full(12, 1 / 12)))
        ridge = [observe(bank.mix(plans[i]["ridge"])) for i in (a, b)]
        refined = [observe(bank.mix(plans[i]["refined"])) for i in (a, b)]
        candidates = ([base, base], [mean, mean], ridge[::-1], ridge, refined)
        # These ridge solutions come from a different domain, so they do not
        # enter the matched versus sibling swap analysis.
        cross = [
            compare(target, observe(bank.mix(plans[i]["ridge"])), ids, mask)
            for target, i in zip(targets, cross_domain_pair(d), strict=True)
        ]
        teacher = observe(weak[d])
        domain_result: Record = {
            "arms": {},
            "CrossDomainProbeControl": {
                "probe_domain": DOMAINS[cross_domain_pair(d)[0]],
                "subjects": cross,
            },
            "weak_base": compare(teacher, base, ids, mask),
            "weak_oracle": compare(teacher, teacher, ids, mask),
            "sequence_lengths": mask.sum(1).tolist(),
        }
        log_probs: dict[int, Tensor] = {}

        def logp(r: Reading, log_probs: dict[int, Tensor] = log_probs) -> Tensor:
            if id(r) not in log_probs:
                log_probs[id(r)] = r.logits.double().log_softmax(-1)
            return log_probs[id(r)]

        for arm, pair in zip(ARMS, candidates, strict=True):
            scores = [
                compare(t, c, ids, mask) for t, c in zip(targets, pair, strict=True)
            ]
            counts = swap_sequence_totals(
                logp(targets[0]),
                logp(targets[1]),
                logp(pair[0]),
                logp(pair[1]),
                mask[:, 1:].bool(),
            )
            totals[arm].append(counts)
            domain_result["arms"][arm] = {
                "subjects": scores,
                "swap": asdict(swap_from_totals(counts)),
            }
        details[domain] = domain_result
        print(domain, "scored", flush=True)
    results = {}
    for arm in ARMS:
        rows = [
            r for detail in details.values() for r in detail["arms"][arm]["subjects"]
        ]
        results[arm] = dict(
            **macro(rows), swap=asdict(swap_from_totals(torch.cat(totals[arm])))
        )
    return results, details


def decoding(lm: Any) -> Record:
    lm.model.to("mps")
    weak_group, group = subjects(True), subjects()
    weak = train(lm, weak_group, True)
    weak_data = validate(lm, weak_group, weak)
    trained = train(lm, group, False)
    strong = validate(lm, group, trained)
    assert len({s.seed for s in group}) == 24
    with torch.no_grad():
        bank = ProbeBank(lm, trained[:12])
        grid = [
            bank.decode(op, (0.001, 0.05, 0.5), (0.0625, 0.25)) for op in trained[12:16]
        ]
        choices = [
            {
                "penalty": rows[0]["penalty"],
                "step": rows[0]["step"],
                "validation_kl": float(np.mean([r["refined_kl"] for r in rows])),
            }
            for rows in zip(*grid, strict=True)
        ]
        best = min(choices, key=lambda r: r["validation_kl"])
        print("Selected", best, flush=True)
        plans = [
            bank.decode(op, [best["penalty"]], [best["step"]])[0] for op in trained[16:]
        ]
        # The first held-out sequence is constructed only after freezing all decodes.
        arms, domains = score_pairs(lm, bank, plans, trained[16:], weak)
    weak_data["base_fidelity"] = macro([row["weak_base"] for row in domains.values()])
    weak_data["oracle_fidelity"] = macro(
        [row["weak_oracle"] for row in domains.values()]
    )
    strong["test_gate"] = asdict(
        teacher_competence_gate(
            strong["teacher_losses"][16:], strong["base_losses"][16:]
        )
    )
    return {
        "weak": weak_data,
        "strong": strong,
        "arms": arms,
        "CrossDomainProbeControl": macro(
            [
                s
                for row in domains.values()
                for s in row["CrossDomainProbeControl"]["subjects"]
            ]
        ),
        "domains": domains,
        "selection": best,
        "grid": choices,
        "plans": plans,
        "probe_positions": 192,
        "probe_passages": 32,
        "bank_size": 12,
        "validation_size": 4,
        "test_size": 8,
        "bootstrap_draws": 1000,
        "bootstrap_seed": 0,
    }


def run() -> None:
    clock = time.perf_counter()
    pilot = length_pilot()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(20261215)
    torch.use_deterministic_algorithms(True)
    with checkpoints(PINS) as (models, prior), lock("mps"):
        data = {
            "revisions": PINS,
            "length_pilot": pilot,
            "sha256": {m: prior["models"][m]["sha256"] for m in PINS},
        }
        data["decoding"] = decoding(models[PYTHIA])
        models[PYTHIA].model.cpu()
        torch.mps.empty_cache()
        print("Through decoding", time.perf_counter() - clock, flush=True)
        data["editing"] = {
            repo: editing(lm, repo, prior) for repo, lm in models.items()
        }
    data["protocol"] = {
        "splits": SPLITS,
        "mixtures": MIXTURES,
        "rank": 8,
        "alpha": 16,
        "weak": {
            "blocks": [5],
            "steps": 24,
            "lr": 0.003,
            "batch": 8,
            "continuation": 6,
        },
        "strong": {"blocks": [2, 3, 4, 5], "steps": 160, "lr": 0.0015, "batch": 1},
        "depth_quantiles": [0.25, 0.5, 0.75, 1.0],
        "gate": {"min_relative_gain": 0.10, "min_abs_gain": 0.15},
    }
    write_json(data)
    REPORT.write_text(report(data))
    print("Elapsed seconds", time.perf_counter() - clock, flush=True)


def report(data: Record) -> str:
    """Render all tables from the same full-precision records."""
    part = data["decoding"]
    weak, strong = part["weak"], part["strong"]
    choice = part["selection"]
    cross = part["CrossDomainProbeControl"]
    ridge = part["arms"]["ClosedFormProbeRidge"]
    refined = part["arms"]["ProbeKLRefined"]
    swap = refined["swap"]
    low, high = swap["continuous_kl_swap_all_ci95"]
    d_low, d_high = swap["continuous_kl_swap_on_d_ci95"]
    sql = part["domains"]["SQL"]["arms"]["ProbeKLRefined"]["swap"]
    lines = [
        "# Single-pass checkpoint fidelity",
        "",
        (
            f"ProbeKLRefined matched {refined['top1_agreement']:.2%} of teacher predictions. "
            f"Across all {swap['total_tokens']:,} tokens its continuous KL swap advantage was "
            f"{swap['continuous_kl_swap_all']:.5f} [{low:+.5f}, {high:+.5f}]. "
            f"On the {swap['disagreement_count']} teacher-disagreement tokens D alone "
            f"({swap['disagreement_rate']:.2%}), it was {swap['continuous_kl_swap_on_d']:.5f} "
            f"[{d_low:+.5f}, {d_high:+.5f}]. Brackets show recorded 95% sequence-bootstrap intervals. "
            f"The discrete matched advantage on D was {100 * swap['discrete_swap_advantage']:+.2f} "
            f"percentage points overall and {100 * sql['discrete_swap_advantage']:+.2f} points on SQL. "
            "Overall agreement alone cannot establish that the decoder recovered individual subjects."
        ),
        "",
        (
            "Each model sees every held-out sequence once in parallel with the true prefix. "
            "We exclude padding and the last position without a label. KL and NLL use natural logs. "
            "Shared-frame scores use block outputs before the final normalization."
        ),
        "",
        "## Weight decoding on Pythia-70M",
        "",
        (
            f"On templated validation sequences, {weak['gate']['reason'].split()[0]} weak teachers passed "
            f"(mean relative NLL change expressed as a gain of {weak['gate']['mean_relative_gain']:+.2%}), "
            f"versus {strong['gate']['reason'].split()[0]} four-block specialists "
            f"({strong['gate']['mean_relative_gain']:+.2%}). "
            "All six comparisons share the same eight held-out teachers and the same validation gate. "
            "Each teacher must improve domain NLL by at least 0.15 nats/token and 10%."
        ),
        "",
    ]

    def table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> None:
        lines.extend(
            [
                "| " + " | ".join(headers) + " |",
                "|" + "|".join([" --- "] * len(headers)) + "|",
            ]
        )
        for row in rows:
            lines.append(
                "| "
                + " | ".join(
                    f"{v:.5f}" if isinstance(v, float) else str(v) for v in row
                )
                + " |"
            )
        lines.append("")

    def metrics(row: Record, fields: str) -> list[Any]:
        return [row[key] for key in fields.split()]

    groups = [
        ("Weak", weak["gate"]),
        ("All multi-layer", strong["gate"]),
        ("Test only", strong["test_gate"]),
    ]
    table(
        [
            "Group",
            "Passing",
            "Mean gain",
            "Min gain",
            "Mean fraction saved",
            "Min fraction saved",
        ],
        (
            [
                name,
                gate["reason"].split()[0],
                *metrics(
                    gate,
                    "mean_abs_gain min_abs_gain mean_relative_gain min_relative_gain",
                ),
            ]
            for name, gate in groups
        ),
    )
    table(
        [
            "Domain",
            "Base validation NLL",
            "Weak",
            "Bank 1",
            "Bank 2",
            "Bank 3",
            "Validation",
            "Test A",
            "Test B",
        ],
        (
            [
                domain,
                weak["base_losses"][i],
                weak["teacher_losses"][i],
                *strong["teacher_losses"][i::4],
            ]
            for i, domain in enumerate(DOMAINS)
        ),
    )
    lines.extend(
        [
            (
                "Both regimes use rank 8 and alpha 16. Weak teachers fit six-token endings for "
                "24 AdamW steps at 0.003 with batches of eight on block 5 (Q, V and MLP). "
                "Specialists fit complete sequences for a fixed 160 steps at 0.0015 with one example per step "
                "on MLP outputs in blocks 2 through 5. We did not test asymptotic convergence. This contrast changes the objective and budget together. "
                "The weak self-comparison is the identity ceiling. Its NLL measures the cost of perfect imitation."
            ),
            "",
            (
                "Three style mixtures per domain form the bank. Separate seeds and mixture draws supply "
                "one validation teacher and two test teachers per domain. The 32 stratified probes each supply "
                "six continuation positions. Four validation teachers select the nonnegative log-probability "
                f"secant ridge penalty ({choice['penalty']}) and the top-four coordinate step ({choice['step']}) "
                f"by mean refined probe KL ({choice['validation_kl']:.5f}). We keep Base if ridge fails to improve "
                "probe KL. Refinement accepts only an improvement."
            ),
            "",
            (
                "CrossDomainProbeControl uses the ridge solution from the next domain in the cycle "
                "JSON, SQL, Python, Science, JSON. Test A supplies A and B supplies B. "
                "SameDomainSiblingProbeControl exchanges the A and B ridge solutions within each domain. "
                "Both controls keep the target teacher and evaluation prefixes fixed."
            ),
            "",
            (
                "The training, probe, validation and test identifiers occupy disjoint ranges. After a "
                "length audit, we extended the JSON and SQL templates and reserved fresh test identifiers "
                "600 through 631. The summary retains the earlier pilot separately. All eight decodes "
                "were fixed before constructing the new evaluation sequences. The 128 evaluation sequences "
                "use fresh IDs within shared templated formats, 32 per domain."
            ),
            "",
        ]
    )
    decoding_rows = (
        [
            ("Weak vs Base", weak["base_fidelity"]),
            ("Weak self", weak["oracle_fidelity"]),
        ]
        + [(name, part["arms"][name]) for name in ARMS]
        + [("CrossDomainProbeControl", cross)]
    )

    def fidelity(rows: Iterable[tuple[str, Record]]) -> None:
        table(
            [
                "Comparison",
                "Forward KL",
                "Reverse KL",
                "JS",
                "Top 1",
                "Top 5 overlap",
                "Top 1 in 5",
                "Target NLL",
                "Candidate NLL",
            ],
            (
                [
                    name,
                    *metrics(
                        row,
                        "forward_kl reverse_kl js_divergence top1_agreement top5_agreement top1_in_target_top5 target_token_nll candidate_token_nll",
                    ),
                ]
                for name, row in rows
            ),
        )
        table(
            [
                "Comparison",
                "Cosine",
                "Relative L2",
                "Token relative L2",
                "CKA 25%",
                "50%",
                "75%",
                "100%",
                "Mean CKA",
            ],
            (
                [
                    name,
                    *metrics(
                        row, "mean_cosine mean_relative_l2 mean_token_relative_l2"
                    ),
                    *row["depth_cka"],
                    row["mean_cka"],
                ]
                for name, row in rows
            ),
        )

    lines.extend(
        [
            "### Held-out subject means",
            "",
            (
                "Each subject has equal weight. Top 5 overlap is the intersection size divided by five. "
                "CKA uses the first block reaching each depth fraction."
            ),
            "",
        ]
    )
    fidelity(decoding_rows)
    lines.extend(
        [
            (
                f"ClosedFormProbeRidge yielded mean forward KL {ridge['forward_kl']:.5f} nats/token. "
                "Its matched CrossDomainProbeControl raised this "
                f"to {cross['forward_kl']:.5f} nats/token. "
                f"SameDomainSiblingProbeControl yielded {part['arms']['SameDomainSiblingProbeControl']['forward_kl']:.5f}. "
                "Changing domains reduced top-1 agreement from "
                f"{ridge['top1_agreement']:.2%} to {cross['top1_agreement']:.2%}, residual cosine "
                f"from {ridge['mean_cosine']:.5f} to {cross['mean_cosine']:.5f} and mean CKA "
                f"from {ridge['mean_cka']:.5f} to {cross['mean_cka']:.5f}."
            ),
            "",
        ]
    )

    def interval(row: Record, key: str) -> str:
        a, b = row[key + "_ci95"]
        return f"{row[key]:.5f} [{a:.5f}, {b:.5f}]"

    lines.extend(
        [
            "### Within-domain swaps",
            "",
            (
                f"The two teachers disagreed on {swap['disagreement_rate']:.2%} of positions (D). "
                "With three operators per domain, the refined decoder's all-token KL interval "
                "includes zero. This study does not establish reliable discrimination between siblings. "
                "The pooled row weights tokens equally. Brackets give 95% percentile intervals from "
                "1,000 paired sequence resamples with seed 0. These intervals condition on the fitted "
                "subjects and omit uncertainty from retraining or choosing new domains."
            ),
            "",
        ]
    )
    swaps = []
    for domain in ("Pooled", *DOMAINS):
        group = part if domain == "Pooled" else part["domains"][domain]
        for name in ARMS:
            s = group["arms"][name]["swap"]
            swaps.append(
                [
                    domain,
                    name,
                    f"{s['disagreement_count']}/{s['total_tokens']}",
                    *metrics(
                        s,
                        "disagreement_rate matched_agreement_on_d swapped_agreement_on_d discrete_swap_advantage",
                    ),
                    interval(s, "continuous_kl_swap_all"),
                    interval(s, "continuous_kl_swap_on_d"),
                ]
            )
    table(
        [
            "Panel",
            "Arm",
            "D / tokens",
            "Rate",
            "Matched",
            "Swapped",
            "Advantage",
            "KL advantage, all",
            "KL advantage, D",
        ],
        swaps,
    )
    lines.extend(
        [
            "## Weight editing with 32 simultaneous edits",
            "",
            (
                "The historical subject-routing panel supplies the last 32 subject-color associations "
                "for editing. We scored preservation on 64 reused evaluation anchors from "
                "multiblock_editing_and_merging/panels.py (48 English sentences and 16 code snippets). Each omission removes one edit and refits all ordered "
                "writes from Base. Strict success requires a Base miss, a full hit and an omission miss. "
                "The intervention score averages the change in natural log probability on the exact prompts."
            ),
            "",
            (
                "Hard uses a late-route hard-nullspace solver with 32 final-token vectors, uncapped writes and a zero cutoff on both models. "
                "The original SmolLM2 configuration used 0.01. Soft uses early-mid routing and soft Tikhonov regularization with 11,520 unpadded tokens across "
                "1,024 windows, damping 0.001 for Pythia and 0.1 for SmolLM2, a 25% weight cap, and "
                "20 bounded optimization steps over six prefixes per item. The activation budget is 1.25 "
                "times the mean Base norm. Route, solver, context, and covariance change together. Small differences "
                "from historical perplexities can arise from batching and float64 scoring."
            ),
            "",
        ]
    )
    edits = [
        (
            repo.split("/")[1] + " " + ("Hard" if arm == HARD else "Soft"),
            data["editing"][repo][arm],
        )
        for repo in PINS
        for arm in (HARD, SOFT)
    ]
    table(
        [
            "Model and arm",
            "Blocks",
            "Base PPL",
            "Edited PPL",
            "Mean log p shift",
            "Exact /32",
            "Strict LOEO /32",
        ],
        (
            [
                name,
                ", ".join(map(str, row["blocks"])),
                *metrics(
                    row,
                    "base_ppl anchor_ppl mean_target_logp_shift exact_flips strict_loeo",
                ),
            ]
            for name, row in edits
        ),
    )
    fidelity(edits)
    lines.extend(
        [
            "## Block measurements",
            "",
            (
                "Block numbers are zero-based. Relative L2 divides the Frobenius norm of the difference by the target norm. "
                "Token relative L2 averages individual ratios."
            ),
            "",
        ]
    )
    table(
        ["Comparison", "Block", "Cosine", "Relative L2", "Token relative L2"],
        (
            [name, i, *values]
            for name, row in decoding_rows + edits
            for i, values in enumerate(
                zip(
                    row["layer_cosine"],
                    row["layer_relative_l2"],
                    row["layer_token_relative_l2"],
                    strict=True,
                )
            )
        ),
    )
    lines.extend(
        [
            "## Reproduction",
            "",
            (
                "Run `python -B -m tooling.prescale_readiness.consistent_fidelity_benchmark` "
                "from the repository root with four CPU threads and MPS available. The "
                "[summary](consistent_fidelity_summary.json) records model file digests, teacher seeds, "
                "selection scores, coefficients, per-subject results and per-edit outcomes."
            ),
            "",
        ]
    )
    for repo, revision in PINS.items():
        lines.append(f"- `{repo}@{revision}`")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    run()
