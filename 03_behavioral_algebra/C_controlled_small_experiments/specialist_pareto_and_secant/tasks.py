"""Bind canonical problems before framing or computing any answers."""

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import torch
from behavioral_refinement import build_hashed_split_spec
from torch import Tensor

ROOT = Path(__file__).resolve().parent
CFG: dict[str, Any] = json.loads((ROOT / "configs/study_config.json").read_text())
VOCAB: str = CFG["vocabulary"]
DOMAINS: list[str] = CFG["domains"]
MASK = torch.arange(28) >= 24
NAMES = ("P", "X_fit", "X_val", "X_test")
SIZES: dict[str, int] = CFG["instances"]
Panel = list[str]


def dyck(prefix: str = "", left: int = 10, right: int = 10) -> Panel:
    if not right:
        return [prefix]
    words = dyck(prefix + "(", left - 1, right) if left else []
    if left < right:
        words.extend(dyck(prefix + ")", left, right - 1))
    return words


def split_instances() -> tuple[dict[str, Panel], dict[str, str]]:
    rng = random.Random(CFG["split_seed"])
    groups: dict[str, Panel] = {s: [] for s in SIZES}
    count = sum(SIZES.values()) // 4
    for domain, words in enumerate(
        (
            [f"{i:08d}" for i in rng.sample(range(10**8), count)],
            rng.sample(dyck(), count),
            [f"{i:04X}" for i in rng.sample(range(65536), count)],
            [f"{i:016b}" for i in rng.sample(range(65536), count)],
        )
    ):
        start = 0
        for split, n in SIZES.items():
            groups[split].extend(str(domain) + w for w in words[start : start + n // 4])
            start += n // 4
    if len(set().union(*groups.values())) != 4 * count:
        raise ValueError("Repeated problem")

    def payload(rows: Panel) -> Tensor:
        return torch.tensor(
            [list(x.ljust(21).encode("ascii")) for x in rows], dtype=torch.uint8
        )

    p, f, v, t = (groups[name] for name in NAMES)
    spec = build_hashed_split_spec(
        p, f, v, t, payload(p), payload(f), payload(v), payload(t)
    )
    assert spec.hashes is not None
    hashes = {
        key: hashlib.sha256("".join(values).encode()).hexdigest()
        for key, values in zip(NAMES, spec.hashes, strict=True)
    }
    hashes["train"] = hashlib.sha256("\n".join(groups["train"]).encode()).hexdigest()
    return groups, hashes


def answer(row: str) -> str:
    word = row[1:]
    if row[0] == "0":
        return "".join(
            str((int(a) + int(b)) % 10) for a, b in zip(word[:4], word[4:], strict=True)
        )
    if row[0] == "1":
        return "".join(VOCAB[2 * word[:i].count("(") - i] for i in (5, 10, 15, 18))
    if row[0] == "2":
        return word[::-1]
    if row[0] == "3":
        return "".join(str(word[:i].count("1") % 2) for i in (4, 8, 12, 16))
    raise ValueError("Unknown domain")


def tokens(words: Panel, device: str) -> Tensor:
    return torch.tensor(
        [[VOCAB.index(char) for char in word] for word in words], device=device
    )


def prompts(rows: Panel, device: str, frame: int = 0) -> Tensor:
    prefix = CFG["frames"][frame]
    return tokens([prefix + "Z" + row.ljust(21, "Z") + "WXYZ" for row in rows], device)


def labels(rows: Panel, device: str) -> Tensor:
    return tokens([answer(row) for row in rows], device)


class Data:
    """Development material only. Test payloads are dropped after hashing."""

    def __init__(self, device: str = "cuda") -> None:
        groups, self.hashes = split_instances()
        del groups["X_test"]
        self.device = device
        self.probes = [prompts(groups["P"], device, i) for i in range(4)]
        self.fit = prompts(groups["X_fit"], device)
        self.val = prompts(groups["X_val"], device)
        self.truth = labels(groups["X_val"], device)
        train = groups["train"]
        self.train = torch.stack([prompts(train, device, i) for i in range(4)], dim=1)
        self.answers = labels(train, device)
        self.accessed = list(groups)


def with_hint(
    x: Tensor, seed: int, *, truth: Tensor | None = None, fraction: float | None = None
) -> Tensor:
    """Reversal only. Unbiased inputs have no dependence on the truth."""
    gen = torch.Generator(device=x.device).manual_seed(seed)
    hint = torch.randint(16, (len(x),), generator=gen, device=x.device)
    if fraction is not None:
        if truth is None or not 0 <= fraction <= 1:
            raise ValueError("Invalid intervention")
        order = torch.randperm(len(x), generator=gen, device=x.device)
        match = order < round(fraction * len(x))
        offsets = torch.randint(1, 16, (len(x),), generator=gen, device=x.device)
        hint = (truth[:, 0] + offsets * (~match)) % 16
    result = x.clone()
    result[..., 2] = hint.view(len(x), *([1] * (x.ndim - 2)))
    return result
