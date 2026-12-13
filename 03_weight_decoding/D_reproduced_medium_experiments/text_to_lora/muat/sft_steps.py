"""Deterministic family sampling and resumable SFT optimizer steps."""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any


def save_atomic(value: Any, path: Path) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def family_tasks(split: Mapping) -> dict[str, list[str]]:
    families: dict[str, list[str]] = {}
    for task in split["train"]:
        families.setdefault(split["groups"][task], []).append(task)
    if len(families) < 8:
        raise ValueError("Hierarchical sampling requires eight train families.")
    return families


def sample_batch(
    rng: random.Random,
    families: Mapping,
    embeddings: Mapping,
    examples: Mapping,
) -> tuple[list, list]:
    chosen = rng.sample(list(families), 8)
    tasks = [rng.choice(families[group]) for group in chosen]
    conditions = [rng.choice(embeddings[t]) for t in tasks]
    return conditions, [rng.choice(examples[t]) for t in tasks]


class StepCheckpoint:
    def __init__(
        self,
        folder: Path,
        identity: str,
        every: int,
        on_commit: Callable,
    ) -> None:
        self.path = folder / "step_ckpt.pt"
        self.identity = identity
        self.every = every
        self.on_commit = on_commit

    def restore(
        self,
        hypermod: Any,
        optimizer: Any,
        scheduler: Any,
        rng: random.Random,
        steps: int,
    ) -> tuple[list, list]:
        import torch

        if not self.path.exists():
            return [], []
        data = torch.load(self.path, map_location="cpu", weights_only=True)
        step = data["step"]
        if (
            data["identity"] != self.identity
            or not 0 < step <= steps
            or len(data["losses"]) != step
            or len(data["norms"]) != step
            or data["module_order"] != hypermod.module_to_int
        ):
            raise ValueError("Incompatible SFT step checkpoint.")
        hypermod.load_state_dict(data["hypermod_state"], strict=True)
        optimizer.load_state_dict(data["optimizer_state"])
        scheduler.load_state_dict(data["scheduler_state"])
        rng.setstate(data["py_rng_state"])
        torch.set_rng_state(data["torch_rng_state"])
        if data["cuda_rng_state"] is not None:
            torch.cuda.set_rng_state_all(data["cuda_rng_state"])
        return data["losses"], data["norms"]

    def save(
        self,
        hypermod: Any,
        optimizer: Any,
        scheduler: Any,
        rng: random.Random,
        losses: list,
        norms: list,
        steps: int,
    ) -> None:
        import torch

        if len(losses) % self.every and len(losses) != steps:
            return
        cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        save_atomic(
            {
                "identity": self.identity,
                "step": len(losses),
                "module_order": dict(hypermod.module_to_int),
                "hypermod_state": hypermod.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "py_rng_state": rng.getstate(),
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": cuda,
                "losses": losses,
                "norms": norms,
            },
            self.path,
        )
        self.on_commit()
