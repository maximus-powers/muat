"""Deterministic family sampling and resumable SFT optimizer steps."""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from .released_checkpoint import checkpoint_module_order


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


def checkpoint_audit(
    data: Mapping, identity: str, steps: int, module_order: Mapping
) -> dict:
    """Use the same five comparisons for diagnosis and actual restoration."""
    step = data["step"]
    losses, norms = len(data["losses"]), len(data["norms"])
    checks = {
        "identity_matches": data["identity"] == identity,
        "step_in_range": 0 < step <= steps,
        "losses_len_matches": losses == step,
        "norms_len_matches": norms == step,
        "module_order_matches": data["module_order"] == module_order,
    }
    return {
        "saved_identity": data["identity"],
        "expected_identity": identity,
        "step": step,
        "sft_steps": steps,
        "losses_len": losses,
        "norms_len": norms,
        "saved_module_order": data["module_order"],
        "fresh_module_to_int": dict(module_order),
        **checks,
        "failed_predicates": [key for key, passed in checks.items() if not passed],
    }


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

    def peek_module_order(self) -> Mapping[str, int] | None:
        """Read metadata before allocating model parameters or optimizer slots."""
        if not self.path.exists():
            return None
        import torch

        data = torch.load(self.path, map_location="meta", weights_only=True)
        order = data.get("module_order")
        if not isinstance(order, Mapping):
            raise ValueError(
                f"Incompatible SFT step checkpoint (module_order={order})."
            )
        return order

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
        audit = checkpoint_audit(data, self.identity, steps, hypermod.module_to_int)
        if audit["failed_predicates"]:
            step = audit["step"]
            details = {
                "identity_matches": (
                    f"identity={data['identity']!r} expected {self.identity!r}"
                ),
                "step_in_range": f"step={step} expected 1..{steps}",
                "losses_len_matches": (
                    f"losses_len={audit['losses_len']} expected {step}"
                ),
                "norms_len_matches": f"norms_len={audit['norms_len']} expected {step}",
                "module_order_matches": (
                    f"module_order={data['module_order']} "
                    f"expected {hypermod.module_to_int}"
                ),
            }
            reasons = [details[key] for key in audit["failed_predicates"]]
            raise ValueError(
                f"Incompatible SFT step checkpoint ({', '.join(reasons)})."
            )
        state = data["hypermod_state"]
        heads = checkpoint_module_order(state)
        if {name: i for i, name in enumerate(heads)} != data["module_order"]:
            raise ValueError(
                "Incompatible SFT step checkpoint "
                f"(module_order={data['module_order']} conflicts with heads={heads})."
            )
        hypermod.load_state_dict(state, strict=True)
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
