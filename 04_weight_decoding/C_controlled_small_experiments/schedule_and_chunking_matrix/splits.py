"""Raw input commitments and screened, lineage-isolated subject families."""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import torch
from behavioral_refinement.diagnostics import build_hashed_split_spec
from torch import Tensor

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "configs/study_config.json").read_text())
Panels = dict[str, Tensor]
Record = dict[str, Any]


def rng(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def digest(x: Tensor) -> str:
    return sha256(x.contiguous().numpy().tobytes()).hexdigest()


def inputs(n: int, seed: int, collateral: bool) -> Tensor:
    gen = rng(seed)
    x = torch.randn(n, 32, generator=gen, dtype=torch.float32)
    x[:, 0] = torch.rand(n, generator=gen) + 0.25
    if collateral:
        x[:, 0] *= -1
        x[:, 1:16] *= 0.04
    else:
        x[:, 16:] *= 0.25
    return x


def bind(data: Panels, ids: dict[str, list[str]]) -> Record:
    names = list(CFG["panels"])
    seen: set[str] = set()
    hashes: set[str] = set()
    report: Record = {}
    for name in names:
        x = data[name]
        if x.dtype != torch.float32 or x.shape != (CFG["panels"][name], 32):
            raise ValueError("Invalid raw panel")
        if len(ids[name]) != len(x):
            raise ValueError("Missing identity")
        rows = [digest(row) for row in x]
        for identity, h in zip(ids[name], rows, strict=True):
            if identity in seen or h in hashes:
                raise ValueError("Global row or ID collision")
            seen.add(identity)
            hashes.add(h)
        report[name] = {
            "n": len(x),
            "raw_sha256": digest(x),
            "id_row_sha256": sha256(
                "".join(i + h for i, h in zip(ids[name], rows, strict=True)).encode()
            ).hexdigest(),
        }
    pairs = list(zip(names[::2], names[1::2], strict=True))
    groups = [ids[a] + ids[b] for a, b in pairs]
    panels = [torch.cat((data[a], data[b])) for a, b in pairs]
    spec = build_hashed_split_spec(
        groups[0],
        groups[1],
        groups[2],
        groups[3],
        panels[0],
        panels[1],
        panels[2],
        panels[3],
    )
    if spec.hashes is None or sum(map(len, spec.hashes)) != len(hashes):
        raise ValueError("Incomplete package check")
    return {
        "panels": report,
        "unique_rows": len(hashes),
        "unique_ids": len(seen),
        "union_sha256": sha256("".join(sorted(hashes)).encode()).hexdigest(),
    }


def panels() -> tuple[Panels, Record]:
    data: Panels = {}
    for i, (name, n) in enumerate(CFG["panels"].items()):
        seed = CFG["seed"] + 2 * i
        if name == "X_screen_and_pretrain":
            x = inputs(n, seed, False)
            x[1::2] = inputs(n // 2, seed + 1, True)
        else:
            x = inputs(n, seed, "collateral" in name or "retention" in name)
        data[name] = x
    report = bind(
        data, {k: [f"{k}/{i}" for i in range(len(v))] for k, v in data.items()}
    )
    del data["X_target_test"], data["X_collateral_test"]
    return data, report


def domain(x: Tensor) -> Tensor:
    return x[:, 1:5].abs().argmax(1)


@dataclass(frozen=True)
class Net:
    read: Tensor
    write: Tensor

    def __call__(self, x: Tensor) -> Tensor:
        return (x @ self.read).tanh() @ self.write


@dataclass(frozen=True)
class Subject:
    key: str
    regime: str
    family: str
    base: Net | None
    teachers: list[Net]
    siblings: list[Net]
    screens: Record

    def initial(self, x: Tensor) -> Tensor:
        return self.base(x) if self.base else x.new_zeros(len(x), 8)

    def target(self, x: Tensor, swap: bool = False) -> Tensor:
        nets = self.siblings if swap else self.teachers
        y = nets[0](x)
        if len(nets) > 1:
            home = domain(x)
            for i, net in enumerate(nets[1:], 1):
                y[home == i] = net(x[home == i])
        return self.initial(x) + y


def lineage(split: str, regime: str, index: int) -> int:
    if regime not in ("A", "B") or not 0 <= index < CFG["per_regime"][split]:
        raise ValueError("Unknown subject")
    return (
        int(CFG["seed"])
        + 100000 * (1 + 2 * ("train", "val", "test").index(split) + int(regime == "B"))
        + index * 1000
    )


def task(seed: int, home: int | None, base: bool) -> Net:
    g = rng(seed)
    a = torch.randn(32, 24, generator=g)
    if base:
        a[:16] *= 0.25
    else:
        a[16:] = 0
        a[0] = 0
    if home is not None:
        a[1 + home * 4 : min(5 + home * 4, 16)] *= 4
    a = torch.nn.functional.normalize(a, dim=0) * torch.logspace(-0.65, 0.25, 24)
    return Net(a, torch.randn(24, 8, generator=g) / 4)


def fit_teacher(x: Tensor, oracle: Net, seed: int, scores: Record) -> Net:
    train, screen = x.chunk(2)
    a = torch.randn(32, 64, generator=rng(seed))
    a[oracle.read.abs().sum(1) == 0] = 0
    a = torch.nn.functional.normalize(a, dim=0) * 0.72
    h = (train @ a).tanh()
    w = torch.linalg.solve(h.T @ h + 0.1 * torch.eye(64), h.T @ oracle(train))
    net = Net(a, w)
    gold = oracle(screen)
    ratio = float((net(screen) - gold).square().mean() / gold.square().mean())
    scores[str(seed)] = ratio
    if not 0 <= ratio <= CFG["max_screen_relative_mse"]:
        raise ValueError(
            f"Screen failed for {seed} at {ratio}. Stop without replacement."
        )
    return net


def subject(split: str, regime: str, index: int, screen: Tensor) -> Subject:
    if split not in ("train", "val"):
        raise PermissionError("Development only")
    seed = lineage(split, regime, index)
    composite = regime == "A" and index >= CFG["per_regime"][split] // 2
    scores: Record = {}
    base = (
        fit_teacher(screen, task(seed, None, True), seed + 1, scores)
        if regime == "B"
        else None
    )
    teachers, siblings = [], []
    for i in range(4 if composite else 1):
        key = seed + 10 * (1 + i)
        oracle = task(key, i if composite else None, False)
        active = screen[screen[:, 0] > 0]
        if composite:
            active = active[domain(active) == i]
        teachers.append(fit_teacher(active, oracle, key + 1, scores))
        siblings.append(fit_teacher(active, oracle, key + 2, scores))
    return Subject(
        f"{split}/{regime}/{index}",
        regime,
        "composite" if composite else "circuit" if base is None else "edit",
        base,
        teachers,
        siblings,
        scores,
    )


def dictionary(train: list[Subject], x: Tensor) -> Tensor:
    """Learn a common read basis from train responses alone."""
    if len(train) != 64 or any(not s.key.startswith("train/") for s in train):
        raise ValueError("Training cohort only")
    cov = torch.cat([x.T @ (s.target(x) - s.initial(x)) / len(x) for s in train], 1)
    basis: Tensor = torch.linalg.eigh(cov @ cov.T).eigenvectors.flip(1)
    return basis
